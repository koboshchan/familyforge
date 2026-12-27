package main

import (
	"database/sql"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"time"
)

type blobWrite struct {
	hash string
	raw  []byte
	done chan error
}

func (bs *BlobStore) openDB() error {
	if err := os.MkdirAll(bs.blobDir, 0700); err != nil {
		return err
	}
	file := filepath.Join(bs.blobDir, "blobs.sqlite3")
	if _, err := os.Stat(file); os.IsNotExist(err) {
		if files, _ := filepath.Glob(filepath.Join(bs.blobDir, "??", "*.bin")); len(files) > 0 {
			return fmt.Errorf("migrate legacy blobs before starting")
		}
	}
	db, err := sql.Open("sqlite", file)
	if err != nil {
		return err
	}
	db.SetMaxOpenConns(1)
	var mode string
	if err = db.QueryRow("PRAGMA journal_mode=WAL").Scan(&mode); err != nil || mode != "wal" {
		db.Close()
		return fmt.Errorf("WAL unavailable: %v", err)
	}
	_, err = db.Exec("PRAGMA synchronous=FULL; PRAGMA busy_timeout=5000; CREATE TABLE IF NOT EXISTS blobs(hash TEXT PRIMARY KEY, data BLOB NOT NULL,touched INTEGER NOT NULL)")
	if err == nil {
		// A worker cache or an incomplete import cannot serve server blobs.
		_, err = db.Exec("SELECT hash,data,touched FROM blobs LIMIT 0")
	}
	if err != nil {
		db.Close()
		return err
	}
	bs.db = db
	bs.touches = make(map[string]int64)
	return nil
}

func (bs *BlobStore) Close() {
	if bs == nil || bs.db == nil {
		return
	}
	bs.ioMu.Lock()
	defer bs.ioMu.Unlock()
	if err := bs.flushTouches(); err != nil {
		log.Print(err)
	}
	bs.db.Close()
}

func (bs *BlobStore) submit() {
	// Drain uploads accumulated during the previous transaction without delaying a lone upload.
	bs.ioMu.Lock()
	bs.batchMu.Lock()
	batch := bs.writes
	bs.writes = nil
	bs.batchMu.Unlock()
	err := bs.commitBatch(batch)
	if err == nil {
		for _, w := range batch {
			bs.cachePut(w.hash, w.raw)
			delete(bs.touches, w.hash)
		}
	}
	bs.ioMu.Unlock()
	for _, w := range batch {
		if w.done != nil {
			w.done <- err
		}
	}
}
func (bs *BlobStore) commitBatch(batch []blobWrite) error {
	tx, err := bs.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	st, err := tx.Prepare("INSERT INTO blobs(hash,data,touched) VALUES(?,?,?) ON CONFLICT(hash) DO UPDATE SET touched=excluded.touched")
	if err != nil {
		return err
	}
	defer st.Close()
	now := time.Now().UnixNano()
	for _, w := range batch {
		if _, err = st.Exec(w.hash, w.raw, now); err != nil {
			return err
		}
	}
	return tx.Commit()
}
func (bs *BlobStore) touch(h string) {
	if bs.db == nil {
		return
	}
	bs.touches[h] = time.Now().UnixNano()
	if len(bs.touches) >= 512 {
		if err := bs.flushTouches(); err != nil {
			log.Print(err)
		}
	}
}
func (bs *BlobStore) flushTouches() error {
	if len(bs.touches) == 0 {
		return nil
	}
	tx, err := bs.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	st, err := tx.Prepare("UPDATE blobs SET touched=? WHERE hash=?")
	if err != nil {
		return err
	}
	defer st.Close()
	for h, t := range bs.touches {
		if _, err = st.Exec(t, h); err != nil {
			return err
		}
	}
	if err = tx.Commit(); err == nil {
		clear(bs.touches)
	}
	return err
}

// Scan in rowid order, releasing the lock between pages so leases keep flowing.
// Reuse during marking is protected by the fixed cutoff and pending touches.
func (bs *BlobStore) sweep(refs map[string]bool, cutoff time.Time, result *BlobGCResult) error {
	var last, end int64
	if err := bs.db.QueryRow("SELECT coalesce(max(rowid),0) FROM blobs").Scan(&end); err != nil {
		return err
	}
	for last < end {
		bs.ioMu.Lock()
		err := bs.sweepPage(refs, cutoff, result, &last, end)
		bs.ioMu.Unlock()
		if err != nil {
			return err
		}
	}
	return nil
}
func (bs *BlobStore) sweepPage(refs map[string]bool, cutoff time.Time, result *BlobGCResult, last *int64, end int64) error {
	rows, err := bs.db.Query("SELECT rowid,hash,touched,length(data) FROM blobs WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT 512", *last, end)
	if err != nil {
		return err
	}
	defer rows.Close()
	doomed := map[string]int64{}
	prev := *last
	for rows.Next() {
		var hash string
		var touched, size int64
		if err = rows.Scan(last, &hash, &touched, &size); err != nil {
			return err
		}
		result.Scanned++
		if refs[hash] || touched >= cutoff.UnixNano() || bs.touches[hash] >= cutoff.UnixNano() {
			result.Retained++
			continue
		}
		doomed[hash] = size
	}
	if err = rows.Err(); err != nil {
		return err
	}
	if *last == prev {
		*last = end
	}
	if len(doomed) == 0 {
		return nil
	}
	tx, err := bs.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for h := range doomed {
		if _, err = tx.Exec("DELETE FROM blobs WHERE hash=?", h); err != nil {
			return err
		}
	}
	if err = tx.Commit(); err != nil {
		return err
	}
	bs.mu.Lock()
	defer bs.mu.Unlock()
	for h, size := range doomed {
		delete(bs.mem, h)
		delete(bs.touches, h)
		result.Deleted++
		result.BytesFreed += size
	}
	keep := bs.memKeys[:0]
	for _, h := range bs.memKeys {
		if _, ok := doomed[h]; !ok {
			keep = append(keep, h)
		}
	}
	bs.memKeys = keep
	return nil
}
