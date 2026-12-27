package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"database/sql"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	_ "modernc.org/sqlite"
)

const blobMemCacheMax = 512

// BlobStore manages immutable content-addressed binary coordinate blobs and per-n certified CSVs.
// In-memory fallback is automatic when rootDir == "" (used by ephemeral unit tests).
type BlobStore struct {
	rootDir string
	blobDir string
	ioMu    sync.Mutex
	db      *sql.DB
	batchMu sync.Mutex
	writes  []blobWrite
	touches map[string]int64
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
		if err := bs.openDB(); err != nil {
			panic(fmt.Errorf("open blob SQLite: %w", err))
		}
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
	return maybeGunzipLimit(data, MaxBlobBytes)
}

func maybeGunzipLimit(data []byte, limit int) ([]byte, error) {
	if len(data) >= 2 && data[0] == 0x1f && data[1] == 0x8b {
		zr, err := gzip.NewReader(bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("gzip header invalid: %w", err)
		}
		defer zr.Close()
		out, err := io.ReadAll(io.LimitReader(zr, int64(limit)+1))
		if err != nil {
			return nil, fmt.Errorf("gzip decompress failed: %w", err)
		}
		if len(out) > limit {
			return nil, fmt.Errorf("decompressed blob exceeds %d bytes", limit)
		}
		return out, nil
	}
	return data, nil
}

var gzipWriters = sync.Pool{New: func() any {
	zw, _ := gzip.NewWriterLevel(io.Discard, gzip.BestSpeed)
	return zw
}}

func GzipBytes(raw []byte) ([]byte, error) {
	var buf bytes.Buffer
	zw := gzipWriters.Get().(*gzip.Writer)
	zw.Reset(&buf)
	defer func() {
		zw.Reset(io.Discard)
		gzipWriters.Put(zw)
	}()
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
	if len(raw) == 0 {
		return "", fmt.Errorf("empty blob")
	}
	if len(raw) > MaxBlobBytes {
		return "", fmt.Errorf("blob too large: %d bytes", len(raw))
	}
	sum := sha256.Sum256(raw)
	hash := hex.EncodeToString(sum[:])

	if err := bs.putVerified([]blobWrite{{hash: hash, raw: raw}}); err != nil {
		return "", err
	}
	return hash, nil
}

// putVerified takes complete, checksum-verified blobs. Enqueue the entire
// report together so its survivors commit in one SQLite transaction.
func (bs *BlobStore) putVerified(batch []blobWrite) error {
	if bs.db == nil {
		for _, w := range batch {
			bs.cachePut(w.hash, w.raw)
		}
		return nil
	}
	done := make(chan error, 1)
	batch[len(batch)-1].done = done
	bs.batchMu.Lock()
	leader := len(bs.writes) == 0
	bs.writes = append(bs.writes, batch...)
	bs.batchMu.Unlock()
	if leader {
		bs.submit()
	}
	return <-done
}

func (bs *BlobStore) Get(hash string) ([]byte, error) {
	data, err := bs.readBlob(hash)
	return bytes.Clone(data), err
}

// readBlob may return shared cache storage. Callers must never modify it.
func (bs *BlobStore) readBlob(hash string) ([]byte, error) {
	hash = strings.ToLower(strings.TrimSpace(hash))
	if !isValidHexHash(hash) {
		return nil, fmt.Errorf("invalid blob hash")
	}
	bs.ioMu.Lock()
	defer bs.ioMu.Unlock()
	bs.mu.RLock()
	data, ok := bs.mem[hash]
	bs.mu.RUnlock()
	if !ok {
		if bs.db == nil {
			return nil, os.ErrNotExist
		}
		err := bs.db.QueryRow("SELECT data FROM blobs WHERE hash=?", hash).Scan(&data)
		if err == sql.ErrNoRows {
			return nil, os.ErrNotExist
		}
		if err != nil {
			return nil, err
		}
		if fmt.Sprintf("%x", sha256.Sum256(data)) != hash {
			return nil, fmt.Errorf("corrupt blob %s", hash)
		}
		bs.cachePut(hash, data)
	}
	bs.touch(hash)
	return data, nil
}

func (bs *BlobStore) Has(hash string) bool {
	hash = strings.ToLower(strings.TrimSpace(hash))
	if !isValidHexHash(hash) {
		return false
	}
	bs.ioMu.Lock()
	defer bs.ioMu.Unlock()
	bs.mu.RLock()
	_, ok := bs.mem[hash]
	bs.mu.RUnlock()
	if !ok {
		var one int
		if bs.db == nil || bs.db.QueryRow("SELECT 1 FROM blobs WHERE hash=?", hash).Scan(&one) != nil {
			return false
		}
	}
	bs.touch(hash)
	return true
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
