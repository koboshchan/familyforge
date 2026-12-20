package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const blobMemCacheMax = 512

// BlobStore manages immutable content-addressed binary coordinate blobs and per-n certified CSVs.
// In-memory fallback is automatic when rootDir == "" (used by ephemeral unit tests).
type BlobStore struct {
	rootDir string
	blobDir string
	ioMu    sync.Mutex // serializes access/touch with GC unlink
	mu      sync.RWMutex
	mem     map[string][]byte
	memKeys []string
	csvMem  map[int]string
}

func NewBlobStore(dataDir string) *BlobStore {
	return NewBlobStoreAt(dataDir, "")
}

// NewBlobStoreAt keeps certified CSVs with metadata while allowing blobs on another volume.
func NewBlobStoreAt(dataDir, blobDir string) *BlobStore {
	if blobDir == "" && dataDir != "" {
		blobDir = filepath.Join(dataDir, "blobs")
	}
	bs := &BlobStore{
		rootDir: dataDir,
		blobDir: blobDir,
		mem:     make(map[string][]byte),
		csvMem:  make(map[int]string),
	}
	if blobDir != "" {
		_ = os.MkdirAll(blobDir, 0700)
	}
	if dataDir != "" {
		_ = os.MkdirAll(filepath.Join(dataDir, "certified"), 0700)
	}
	return bs
}

func isValidHexHash(h string) bool {
	if len(h) != 64 {
		return false
	}
	for i := 0; i < len(h); i++ {
		c := h[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

func (bs *BlobStore) blobPath(hash string) string {
	return filepath.Join(bs.blobDir, hash[:2], hash+".bin")
}

func (bs *BlobStore) cachePut(hash string, raw []byte) {
	cp := make([]byte, len(raw))
	copy(cp, raw)
	bs.mu.Lock()
	defer bs.mu.Unlock()
	if _, exists := bs.mem[hash]; !exists {
		if bs.blobDir != "" && len(bs.memKeys) >= blobMemCacheMax {
			evict := bs.memKeys[0]
			bs.memKeys = bs.memKeys[1:]
			delete(bs.mem, evict)
		}
		bs.memKeys = append(bs.memKeys, hash)
	}
	bs.mem[hash] = cp
}

// MaybeGunzip decompresses data if it starts with the gzip magic header (0x1f, 0x8b).
func MaybeGunzip(data []byte) ([]byte, error) {
	if len(data) >= 2 && data[0] == 0x1f && data[1] == 0x8b {
		zr, err := gzip.NewReader(bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("gzip header invalid: %w", err)
		}
		defer zr.Close()
		out, err := io.ReadAll(io.LimitReader(zr, MaxBlobBytes+1))
		if err != nil {
			return nil, fmt.Errorf("gzip decompress failed: %w", err)
		}
		if len(out) > MaxBlobBytes {
			return nil, fmt.Errorf("decompressed blob exceeds %d bytes", MaxBlobBytes)
		}
		return out, nil
	}
	return data, nil
}

func GzipBytes(raw []byte) ([]byte, error) {
	var buf bytes.Buffer
	zw, err := gzip.NewWriterLevel(&buf, gzip.BestSpeed)
	if err != nil {
		return nil, err
	}
	if _, err := zw.Write(raw); err != nil {
		_ = zw.Close()
		return nil, err
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// Put stores canonical (uncompressed) bytes and returns their SHA-256 hex digest.
func (bs *BlobStore) Put(raw []byte) (string, error) {
	bs.ioMu.Lock()
	defer bs.ioMu.Unlock()
	if len(raw) == 0 {
		return "", fmt.Errorf("empty blob")
	}
	if len(raw) > MaxBlobBytes {
		return "", fmt.Errorf("blob too large: %d bytes", len(raw))
	}
	sum := sha256.Sum256(raw)
	hash := hex.EncodeToString(sum[:])

	if bs.blobDir != "" {
		dst := bs.blobPath(hash)
		if _, err := os.Stat(dst); os.IsNotExist(err) {
			if err := os.MkdirAll(filepath.Dir(dst), 0700); err != nil {
				return "", err
			}
			tmp := fmt.Sprintf("%s.%s.tmp", dst, randHex(4))
			if err := os.WriteFile(tmp, raw, 0600); err != nil {
				_ = os.Remove(tmp)
				return "", err
			}
			if err := os.Rename(tmp, dst); err != nil {
				_ = os.Remove(tmp)
				// Another goroutine may have written the exact same content-addressed file.
				if _, statErr := os.Stat(dst); statErr != nil {
					return "", err
				}
			}
		}
	}
	if bs.blobDir != "" {
		if err := bs.touchLocked(hash); err != nil {
			return "", err
		}
	}
	bs.cachePut(hash, raw)
	return hash, nil
}

func (bs *BlobStore) Get(hash string) ([]byte, error) {
	bs.ioMu.Lock()
	defer bs.ioMu.Unlock()
	hash = strings.ToLower(strings.TrimSpace(hash))
	if !isValidHexHash(hash) {
		return nil, fmt.Errorf("invalid blob hash %q", hash)
	}
	if bs.blobDir != "" {
		if err := bs.touchLocked(hash); err != nil {
			return nil, err
		}
	}
	bs.mu.RLock()
	if data, ok := bs.mem[hash]; ok {
		out := make([]byte, len(data))
		copy(out, data)
		bs.mu.RUnlock()
		return out, nil
	}
	bs.mu.RUnlock()

	if bs.blobDir == "" {
		return nil, os.ErrNotExist
	}
	raw, err := os.ReadFile(bs.blobPath(hash))
	if err != nil {
		return nil, err
	}
	bs.cachePut(hash, raw)
	return raw, nil
}

// touchLocked refreshes reuse grace even for deduplicated uploads and cached reads.
// GC uses a fixed mark-time cutoff, so any access after marking protects the file
// for the entire sweep, regardless of how long the sweep takes.
func (bs *BlobStore) touchLocked(hash string) error {
	now := time.Now()
	return os.Chtimes(bs.blobPath(hash), now, now)
}

func (bs *BlobStore) Has(hash string) bool {
	bs.ioMu.Lock()
	defer bs.ioMu.Unlock()
	hash = strings.ToLower(strings.TrimSpace(hash))
	if !isValidHexHash(hash) {
		return false
	}
	if bs.blobDir != "" {
		return bs.touchLocked(hash) == nil
	}
	bs.mu.RLock()
	defer bs.mu.RUnlock()
	_, ok := bs.mem[hash]
	return ok
}

func (bs *BlobStore) PutCoordsB64(n int, b64 string) (string, error) {
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return "", fmt.Errorf("invalid coords_b64: %w", err)
	}
	if len(raw) != n*3*8 {
		return "", fmt.Errorf("coords_b64 byte length %d != %d", len(raw), n*3*8)
	}
	return bs.Put(raw)
}

func (bs *BlobStore) GetCoordsB64(hash string) (string, error) {
	raw, err := bs.Get(hash)
	if err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(raw), nil
}

func (bs *BlobStore) PutCertifiedCSV(n int, csvText string) error {
	if csvText == "" {
		return nil
	}
	bs.mu.Lock()
	bs.csvMem[n] = csvText
	bs.mu.Unlock()
	if bs.rootDir == "" {
		return nil
	}
	dst := filepath.Join(bs.rootDir, "certified", fmt.Sprintf("n%04d.csv", n))
	tmp := dst + "." + randHex(4) + ".tmp"
	if err := os.WriteFile(tmp, []byte(csvText), 0600); err != nil {
		return err
	}
	return os.Rename(tmp, dst)
}

func (bs *BlobStore) GetCertifiedCSV(n int) (string, error) {
	bs.mu.RLock()
	txt, ok := bs.csvMem[n]
	bs.mu.RUnlock()
	if ok && txt != "" {
		return txt, nil
	}
	if bs.rootDir == "" {
		return "", os.ErrNotExist
	}
	dst := filepath.Join(bs.rootDir, "certified", fmt.Sprintf("n%04d.csv", n))
	b, err := os.ReadFile(dst)
	if err != nil {
		return "", err
	}
	s := string(b)
	bs.mu.Lock()
	bs.csvMem[n] = s
	bs.mu.Unlock()
	return s, nil
}
