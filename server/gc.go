package main

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"time"
)

type BlobGCResult struct {
	Scanned    int64     `json:"scanned"`
	Referenced int       `json:"referenced"`
	Deleted    int64     `json:"deleted"`
	BytesFreed int64     `json:"bytes_freed"`
	Retained   int64     `json:"retained"`
	StartedAt  time.Time `json:"started_at"`
	FinishedAt time.Time `json:"finished_at"`
}

// Conservatively retain every hash-shaped string, including future fields added
// to snapshots. Graph hashes may over-retain blobs, but can never lose data.
func markHashValues(v reflect.Value, refs map[string]bool) {
	if !v.IsValid() {
		return
	}
	switch v.Kind() {
	case reflect.Interface, reflect.Pointer:
		if !v.IsNil() {
			markHashValues(v.Elem(), refs)
		}
	case reflect.String:
		if h := v.String(); isValidHexHash(h) {
			refs[h] = true
		}
	case reflect.Map:
		it := v.MapRange()
		for it.Next() {
			markHashValues(it.Key(), refs)
			markHashValues(it.Value(), refs)
		}
	case reflect.Slice, reflect.Array:
		for i := 0; i < v.Len(); i++ {
			markHashValues(v.Index(i), refs)
		}
	case reflect.Struct:
		for i := 0; i < v.NumField(); i++ {
			if v.Type().Field(i).PkgPath == "" {
				markHashValues(v.Field(i), refs)
			}
		}
	}
}

// Token decoding is bounded-memory and supports both JSON and NDJSON WALs.
// Any corruption fails closed before the first deletion.
func markHashFile(path string, refs map[string]bool) error {
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	defer f.Close()
	dec := json.NewDecoder(f)
	depth := 0
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			if depth != 0 {
				return fmt.Errorf("GC truncated durable roots %s", path)
			}
			return nil
		}
		if err != nil {
			return fmt.Errorf("GC cannot parse durable roots %s: %w", path, err)
		}
		if d, ok := tok.(json.Delim); ok {
			if d == '{' || d == '[' {
				depth++
			} else {
				depth--
			}
		}
		if h, ok := tok.(string); ok && isValidHexHash(h) {
			refs[h] = true
		}
	}
}

// CollectBlobGarbage marks current AND crash-recovery roots before sweeping.
// Lock order: gcRunMu, snapshotMu, gcMarkMu, State.Mutex, BlobStore.ioMu.
// Validation-to-commit transactions cannot straddle the mark. All subsequently
// introduced hashes are touched by Has/Put, under the same ioMu as unlink.
// A fixed cutoff (not an advancing clock) protects those touches for the sweep.
func (s *State) CollectBlobGarbage(grace time.Duration) (BlobGCResult, error) {
	result := BlobGCResult{StartedAt: time.Now().UTC()}
	if grace <= 0 {
		return result, fmt.Errorf("GC grace must be positive")
	}
	if !s.gcRunMu.TryLock() {
		return result, fmt.Errorf("blob GC already running")
	}
	defer s.gcRunMu.Unlock()
	if s.Blobs == nil || s.Blobs.blobDir == "" {
		return result, fmt.Errorf("GC requires a disk blob store")
	}
	cutoff := result.StartedAt.Add(-grace)
	refs := map[string]bool{}
	err := func() error {
		s.snapshotMu.Lock()
		defer s.snapshotMu.Unlock()
		s.gcMarkMu.Lock()
		defer s.gcMarkMu.Unlock()
		s.Lock()
		defer s.Unlock()
		markHashValues(reflect.ValueOf(s.cloneSnapshotLocked()), refs)
		markHashValues(reflect.ValueOf(s.Hall), refs)
		s.pruneBlobGrantsLocked(s.now())
		markHashValues(reflect.ValueOf(s.tokenBlobGrants), refs)
		for _, path := range []string{s.metaPath(), s.walFlushingPath(), s.walPath(), s.V2Path} {
			if path != "" {
				if err := markHashFile(path, refs); err != nil {
					return err
				}
			}
		}
		return nil
	}()
	if err != nil {
		return result, err
	}
	result.Referenced = len(refs)
	bs := s.Blobs
	// ReadDir in small batches: the store may contain millions of entries.
	for i := 0; i < 256; i++ {
		shard := fmt.Sprintf("%02x", i)
		dir, err := os.Open(filepath.Join(bs.blobDir, shard))
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return result, err
		}
		err = func() error {
			defer dir.Close()
			for {
				entries, err := dir.ReadDir(512)
				if err != nil && err != io.EOF {
					return err
				}
				for _, entry := range entries {
					name := entry.Name()
					if !strings.HasSuffix(name, ".bin") {
						continue
					}
					hash := strings.TrimSuffix(name, ".bin")
					if !isValidHexHash(hash) || hash[:2] != shard || !entry.Type().IsRegular() {
						continue
					}
					result.Scanned++
					if refs[hash] {
						result.Retained++
						continue
					}
					deleted, size, err := bs.removeUnusedBlob(hash, cutoff)
					if err != nil {
						return err
					}
					if deleted {
						result.Deleted++
						result.BytesFreed += size
					} else {
						result.Retained++
					}
				}
				if err == io.EOF {
					return nil
				}
			}
		}()
		if err != nil {
			return result, err
		}
	}
	result.FinishedAt = time.Now().UTC()
	return result, nil
}

func (bs *BlobStore) removeUnusedBlob(hash string, cutoff time.Time) (bool, int64, error) {
	bs.ioMu.Lock()
	defer bs.ioMu.Unlock()
	path := bs.blobPath(hash)
	st, err := os.Lstat(path)
	if os.IsNotExist(err) {
		return false, 0, nil
	}
	if err != nil {
		return false, 0, err
	}
	if !st.Mode().IsRegular() || !st.ModTime().Before(cutoff) {
		return false, 0, nil
	}
	if err := os.Remove(path); err != nil {
		return false, 0, err
	}
	bs.mu.Lock()
	delete(bs.mem, hash)
	for i, h := range bs.memKeys {
		if h == hash {
			bs.memKeys = append(bs.memKeys[:i], bs.memKeys[i+1:]...)
			break
		}
	}
	bs.mu.Unlock()
	return true, st.Size(), nil
}

func (s *State) handleBlobGC(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	grace := s.gcGrace
	if grace <= 0 {
		grace = time.Hour
	}
	_ = http.NewResponseController(w).SetWriteDeadline(time.Time{})
	result, err := s.CollectBlobGarbage(grace)
	if err != nil {
		log.Printf("blob GC failed: %v", err)
		http.Error(w, "blob GC failed (see server logs)", http.StatusServiceUnavailable)
		return
	}
	writeJSON(w, http.StatusOK, result)
}

func (s *State) StartBlobGC(interval time.Duration) {
	if interval <= 0 || s.stopGC != nil || s.Blobs == nil || s.Blobs.blobDir == "" {
		return
	}
	s.stopGC = make(chan struct{})
	s.gcDone = make(chan struct{})
	go func() {
		defer close(s.gcDone)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-s.stopGC:
				return
			case <-ticker.C:
				grace := s.gcGrace
				if grace <= 0 {
					grace = time.Hour
				}
				result, err := s.CollectBlobGarbage(grace)
				if err != nil {
					log.Printf("blob GC failed: %v", err)
				} else {
					log.Printf("blob GC scanned=%d retained=%d deleted=%d bytes_freed=%d", result.Scanned, result.Retained, result.Deleted, result.BytesFreed)
				}
			}
		}
	}()
}
