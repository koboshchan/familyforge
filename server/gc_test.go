package main

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func gcTestState(t *testing.T) *State {
	t.Helper()
	d := t.TempDir()
	s := NewStateWithDir(map[string]string{"secret": "admin"}, "", "", filepath.Join(d, "v2.json"), d, 900, false)
	t.Cleanup(s.Blobs.Close)
	return s
}
func gcBlob(t *testing.T, s *State, label string, old bool) string {
	t.Helper()
	h, err := s.Blobs.Put([]byte(label))
	if err != nil {
		t.Fatal(err)
	}
	if old {
		then := time.Now().Add(-48 * time.Hour)
		if _, err := s.Blobs.db.Exec("UPDATE blobs SET touched=? WHERE hash=?", then.UnixNano(), h); err != nil {
			t.Fatal(err)
		}
	}
	return h
}
func gcExists(s *State, h string) bool {
	var one int
	return s.Blobs.db.QueryRow("SELECT 1 FROM blobs WHERE hash=?", h).Scan(&one) == nil
}

func TestBlobGCAllRootsAndGrace(t *testing.T) {
	s := gcTestState(t)
	roots := []string{}
	for _, name := range []string{"elite", "win", "job-seed", "job-input", "refine", "basin", "baseline", "grant", "disk", "wal", "v2"} {
		roots = append(roots, gcBlob(t, s, name, true))
	}
	s.V2.Elites[1] = []EliteCandidate{{BlobHash: roots[0]}}
	s.V2.CertifiedWins[1] = EliteCandidate{BlobHash: roots[1]}
	s.V3Jobs["lease"] = &V3Job{Status: "leased", SeedBlobHash: roots[2], InputItems: []CandidateItem{{BlobHash: roots[3]}}}
	s.RefineBuffer[1] = []CandidateItem{{BlobHash: roots[4]}}
	s.Basins[1] = map[string]*BasinRecord{"graph": {BlobHash: roots[5]}}
	s.BaselineBlobs[1] = roots[6]
	s.tokenBlobGrants = map[string]map[string]time.Time{"token": {roots[7]: time.Now().Add(time.Hour)}}
	for path, h := range map[string]string{s.metaPath(): roots[8], s.walPath(): roots[9], s.V2Path: roots[10]} {
		raw, _ := json.Marshal(map[string]string{"future_blob": h})
		if err := os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	fresh := gcBlob(t, s, "fresh", false)
	orphan := gcBlob(t, s, "orphan", true)
	s.tokenBlobGrants["token"][orphan] = s.now().Add(-time.Minute)
	reused := gcBlob(t, s, "reuse", true)
	if _, err := s.Blobs.Put([]byte("reuse")); err != nil {
		t.Fatal(err)
	}
	accessed := gcBlob(t, s, "access", true)
	if !s.Blobs.Has(accessed) {
		t.Fatal("has")
	}
	result, err := s.CollectBlobGarbage(time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	if result.Deleted != 1 || gcExists(s, orphan) {
		t.Fatalf("bad sweep %+v", result)
	}
	for _, h := range append(roots, fresh, reused, accessed) {
		if !gcExists(s, h) {
			t.Fatalf("deleted root %s", h)
		}
	}
	if _, err := s.Blobs.Get(orphan); !os.IsNotExist(err) {
		t.Fatalf("deleted blob survived in cache: %v", err)
	}
}

func TestBlobGCFailClosed(t *testing.T) {
	for _, raw := range []string{`{"blob":"` + strings.Repeat("a", 64) + `"`, `{"broken":`, "not json"} {
		t.Run(raw[:5], func(t *testing.T) {
			s := gcTestState(t)
			h := gcBlob(t, s, "keep on error", true)
			os.WriteFile(s.metaPath(), []byte(raw), 0600)
			if _, err := s.CollectBlobGarbage(time.Hour); err == nil {
				t.Fatal("expected corrupt-root failure")
			}
			if !gcExists(s, h) {
				t.Fatal("deleted before marking completed")
			}
		})
	}
}

func TestBlobGCConcurrentTouches(t *testing.T) {
	s := gcTestState(t)
	h := gcBlob(t, s, "touch-after-mark", true)
	cutoff := time.Now().Add(-time.Hour)
	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				if _, err := s.Blobs.Put([]byte("touch-after-mark")); err != nil {
					t.Error(err)
				}
			}
		}()
	}
	wg.Wait()
	var result BlobGCResult
	err := s.Blobs.sweep(nil, cutoff, &result)
	removed := !gcExists(s, h)
	if err != nil || removed {
		t.Fatalf("reused blob removed %v %v", removed, err)
	}
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 25; i++ {
			s.Blobs.Put([]byte("touch-after-mark"))
			s.Blobs.Has(h)
			s.Blobs.Get(h)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 10; i++ {
			if _, err := s.CollectBlobGarbage(time.Hour); err != nil {
				t.Error(err)
			}
		}
	}()
	wg.Wait()
	if !gcExists(s, h) {
		t.Fatal("concurrent upload lost")
	}
}

func TestBlobGCAdminOnly(t *testing.T) {
	s := gcTestState(t)
	s.gcGrace = time.Hour
	for _, tc := range []struct {
		method, token string
		status        int
	}{{"POST", "", 401}, {"GET", "secret", 405}, {"POST", "secret", 200}} {
		r := httptest.NewRequest(tc.method, "/api/v3/admin/blobs/gc", nil)
		if tc.token != "" {
			r.Header.Set("Authorization", "Bearer "+tc.token)
		}
		w := httptest.NewRecorder()
		s.buildMux().ServeHTTP(w, r)
		if w.Code != tc.status {
			t.Fatalf("%s expected %d got %d %s", tc.method, tc.status, w.Code, w.Body.String())
		}
	}
}
func TestSeparateBlobDirectory(t *testing.T) {
	d := t.TempDir()
	b := t.TempDir()
	bs := NewBlobStoreAt(d, b)
	h, err := bs.Put([]byte("separate volume"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(b, "blobs.sqlite3")); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(d, "blobs.sqlite3")); !os.IsNotExist(err) {
		t.Fatal("unexpected SQLite database on the metadata mount")
	}
	if bs.blobDir != b {
		t.Fatal("wrong volume")
	}
	if err := bs.PutCertifiedCSV(1, "csv"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(d, "certified", "n0001.csv")); err != nil {
		t.Fatal(err)
	}
	bs.Close()
	restarted := NewBlobStoreAt(d, b)
	defer restarted.Close()
	if raw, err := restarted.Get(h); err != nil || string(raw) != "separate volume" {
		t.Fatalf("restart %v", err)
	}
}
func TestSnapshotRotationSerializesAndPreservesFailure(t *testing.T) {
	s := gcTestState(t)
	raw := []byte(`{"seq":1}`)
	if err := os.WriteFile(s.walFlushingPath(), raw, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(s.metaPath(), 0700); err != nil {
		t.Fatal(err)
	}
	if err := s.FlushSnapshot(); err == nil {
		t.Fatal("expected snapshot write failure")
	}
	if got, _ := os.ReadFile(s.walFlushingPath()); string(got) != string(raw) {
		t.Fatal("recovery WAL lost on failed write")
	}
	if err := os.Remove(s.metaPath()); err != nil {
		t.Fatal(err)
	}
	if err := s.FlushSnapshot(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(s.walFlushingPath()); !os.IsNotExist(err) {
		t.Fatal("pending rotation did not recover")
	}
}

func TestBlobGCWorkerCannotCollect(t *testing.T) {
	s := gcTestState(t)
	token := "ffw_test_gc_access"
	s.WorkerTokens["worker"] = &WorkerTokenRecord{ID: "worker", Name: "worker", TokenHash: sha256HexString(token), Role: RoleWorker}
	r := httptest.NewRequest("POST", "/api/v3/admin/blobs/gc", nil)
	r.Header.Set("Authorization", "Bearer "+token)
	w := httptest.NewRecorder()
	s.buildMux().ServeHTTP(w, r)
	if w.Code != 403 {
		t.Fatalf("worker GC allowed: %d %s", w.Code, w.Body.String())
	}
}
func TestBlobGCMarkWaitsForReferenceTransaction(t *testing.T) {
	s := gcTestState(t)
	h := gcBlob(t, s, "validated-old", true)
	s.gcMarkMu.RLock()
	done := make(chan error, 1)
	go func() { _, err := s.CollectBlobGarbage(time.Hour); done <- err }()
	s.Lock()
	s.V2.Elites[1] = []EliteCandidate{{BlobHash: h}}
	s.Unlock()
	s.gcMarkMu.RUnlock()
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if !gcExists(s, h) {
		t.Fatal("mark raced reference commit")
	}
}
func TestBlobGCPeriodicShutdown(t *testing.T) {
	s := gcTestState(t)
	s.gcGrace = time.Hour
	s.StartBlobGC(time.Millisecond)
	s.Close()
}
