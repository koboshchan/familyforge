package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func encodeCoords(n int) string {
	buf := make([]byte, n*3*8)
	for i := 0; i < n*3; i++ {
		binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(float64(i)*0.1))
	}
	return base64.StdEncoding.EncodeToString(buf)
}

func TestLegacyAuthAndMigration(t *testing.T) {
	s := NewState(map[string]string{"a": "one", "b": "two"}, "", "", "", 60)
	for _, tc := range []struct {
		token, body string
		code        int
	}{
		{"bad", "", 401},
		{"a", "other\t5\t3\t3;2;0;0;;", 400},
		{"a", "one\t5\t3\t3;2;0;0;;", 200},
		{"b", "two\t5\t2.9\t3;2;0;0;;", 200},
		{"a", "one\t5\tNaN\tx", 400},
	} {
		r := httptest.NewRequest("POST", "/exchange", strings.NewReader(tc.body))
		r.Header.Set("Authorization", "Bearer "+tc.token)
		w := httptest.NewRecorder()
		s.handle(w, r)
		if w.Code != tc.code {
			t.Fatalf("got %d want %d for body %q", w.Code, tc.code, tc.body)
		}
	}
	if len(s.Hall[5]) != 1 {
		t.Fatal("deduplicated recipe expected")
	}
}

func TestV2LeaseExpiryRequeueAndSharedElites(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)
	s := NewState(
		map[string]string{"tokA": "a100-1", "tokB": "a100-2"},
		"sharedTok",
		filepath.Join(dir, "hall.json"),
		filepath.Join(dir, "v2.json"),
		30,
	)
	t.Cleanup(s.Blobs.Close)
	s.Now = func() time.Time { return now }
	mux := s.buildMux()

	doReq := func(method, path, token, wid string, body any) *httptest.ResponseRecorder {
		var rdr *bytes.Reader
		if body != nil {
			b, _ := json.Marshal(body)
			rdr = bytes.NewReader(b)
		} else {
			rdr = bytes.NewReader(nil)
		}
		req := httptest.NewRequest(method, path, rdr)
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if wid != "" {
			req.Header.Set("X-Worker-ID", wid)
		}
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		return w
	}

	// 1. Unauthorized rejected
	if w := doReq("GET", "/api/v2/stats", "wrong", "", nil); w.Code != 401 {
		t.Fatalf("expected 401, got %d", w.Code)
	}

	// 2. Seed two jobs with different priorities
	w := doReq("POST", "/api/v2/jobs/seed", "tokA", "", SeedRequest{
		Jobs: []SeedJobSpec{
			{N: 10, Family: "interior_grain_junction", BatchSize: 512, Seed: 1, Priority: 50, MainL: 3.70710678},
			{N: 11, Family: "kinked_corrugated_strip", BatchSize: 512, Seed: 2, Priority: 100, MainL: 3.87708359},
		},
	})
	if w.Code != 200 {
		t.Fatalf("seed failed: %d %s", w.Code, w.Body.String())
	}

	// 3. Worker A leases highest-priority job (n=11)
	w = doReq("POST", "/api/v2/lease", "tokA", "", LeaseRequest{Build: minimumWorkerBuild, WorkerID: "a100-1", DeviceType: "a100_40gb", LeaseTTLSec: 30})
	if w.Code != 200 {
		t.Fatalf("lease A failed: %d", w.Code)
	}
	var lA struct {
		Job     *Job   `json:"job"`
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &lA)
	if lA.Job == nil || lA.Job.N != 11 {
		t.Fatalf("expected job n=11, got %+v", lA.Job)
	}

	// 4. Heartbeat extends lease A by 20s
	now = now.Add(20 * time.Second)
	if w := doReq("POST", "/api/v2/heartbeat", "tokA", "", HeartbeatRequest{LeaseID: lA.LeaseID, WorkerID: "a100-1", ExtendSec: 20}); w.Code != 200 {
		t.Fatalf("heartbeat failed: %d", w.Code)
	}

	// 5. Simulate Colab A disconnect: advance clock past expiry (+25s -> expired!)
	now = now.Add(25 * time.Second)

	// 6. Worker B (using shared token!) leases and MUST reclaim expired n=11 job!
	w = doReq("POST", "/api/v2/lease", "sharedTok", "colab-a100-b", LeaseRequest{Build: minimumWorkerBuild, WorkerID: "colab-a100-b", DeviceType: "a100_40gb", LeaseTTLSec: 60})
	if w.Code != 200 {
		t.Fatalf("lease B failed: %d", w.Code)
	}
	var lB struct {
		Job       *Job   `json:"job"`
		LeaseID   string `json:"lease_id"`
		Reclaimed int    `json:"reclaimed"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &lB)
	if lB.Reclaimed != 1 || lB.Job == nil || lB.Job.N != 11 || lB.Job.RequeueCount != 1 {
		t.Fatalf("expected reclaimed n=11 job with requeue_count=1, got %+v (reclaimed=%d)", lB.Job, lB.Reclaimed)
	}

	// 7. Old worker A heartbeat MUST fail with 409 Conflict
	if w := doReq("POST", "/api/v2/heartbeat", "tokA", "", HeartbeatRequest{LeaseID: lA.LeaseID, WorkerID: "a100-1"}); w.Code != 409 {
		t.Fatalf("expected 409 on stale lease heartbeat, got %d", w.Code)
	}

	// 8. Worker B reports an elite + certified win for n=11
	csvSample := "id,x,y,deg\n011_0,s0.0,s0.0,s0.0\n"
	w = doReq("POST", "/api/v2/report", "sharedTok", "colab-a100-b", ReportRequest{
		LeaseID:  lB.LeaseID,
		WorkerID: "colab-a100-b",
		N:        11,
		Family:   "kinked_corrugated_strip",
		Complete: true,
		Candidates: []EliteCandidate{
			{
				L:                3.870000,
				RawL:             3.869999,
				MinGap:           1e-12,
				Family:           "kinked_corrugated_strip",
				Genome:           "kcs;m=1",
				GraphHash:        "hash_n11_a",
				CoordsB64:        encodeCoords(11),
				CertifiedLiteral: "3.8700000000",
				CertifiedPandas:  "3.8700000000",
				BeatsMain:        true,
				DeltaMM:          7.083,
				CSVText:          csvSample,
			},
		},
		Stats: &ReportStats{Attempts: 512, Stage2Count: 32, CPUClosed: 4, FeasibleCount: 10, WallSec: 5.0},
	})
	if w.Code != 200 {
		t.Fatalf("report B failed: %d %s", w.Code, w.Body.String())
	}

	// 9. Worker A leases next job (n=10) and MUST receive neighbor elite from n=11!
	w = doReq("POST", "/api/v2/lease", "tokA", "", LeaseRequest{Build: minimumWorkerBuild, WorkerID: "a100-1", EliteRadius: 2, EliteLimit: 5})
	var lA2 struct {
		Job            *Job             `json:"job"`
		NeighborElites []EliteCandidate `json:"neighbor_elites"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &lA2)
	if lA2.Job == nil || lA2.Job.N != 10 {
		t.Fatalf("expected job n=10, got %+v", lA2.Job)
	}
	if len(lA2.NeighborElites) != 1 || lA2.NeighborElites[0].N != 11 || lA2.NeighborElites[0].GraphHash != "hash_n11_a" {
		t.Fatalf("expected neighbor elite n=11 shared to worker A, got %+v", lA2.NeighborElites)
	}

	// 10. Export final.csv contains certified win
	w = doReq("GET", "/api/v2/export/final.csv", "tokA", "", nil)
	if w.Code != 200 || !strings.Contains(w.Body.String(), "011_0,s0.0,s0.0,s0.0") {
		t.Fatalf("unexpected final.csv export: %d %q", w.Code, w.Body.String())
	}

	// 11. Restart persistence check: reload from disk
	s2 := NewState(map[string]string{"tokA": "a100-1"}, "", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), 30)
	t.Cleanup(s2.Blobs.Close)
	if len(s2.V2.Elites[11]) != 1 || len(s2.V2.CertifiedWins) != 1 {
		t.Fatalf("reloaded state lost elites or certified wins")
	}
}

func TestV2ConcurrentMultiClientLeasing(t *testing.T) {
	s := NewState(map[string]string{}, "shared", "", "", 60)
	mux := s.buildMux()

	specs := make([]SeedJobSpec, 20)
	for i := 0; i < 20; i++ {
		specs[i] = SeedJobSpec{N: 50 + i, Family: "interior_grain_junction", BatchSize: 256, Seed: int64(i), Priority: float64(i)}
	}
	b, _ := json.Marshal(SeedRequest{Jobs: specs})
	req := httptest.NewRequest("POST", "/api/v2/jobs/seed", bytes.NewReader(b))
	req.Header.Set("Authorization", "Bearer shared")
	mux.ServeHTTP(httptest.NewRecorder(), req)

	var wg sync.WaitGroup
	var mu sync.Mutex
	seen := map[string]bool{}
	for wIdx := 0; wIdx < 8; wIdx++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for {
				lb, _ := json.Marshal(LeaseRequest{Build: minimumWorkerBuild, WorkerID: "w"})
				r := httptest.NewRequest("POST", "/api/v2/lease", bytes.NewReader(lb))
				r.Header.Set("Authorization", "Bearer shared")
				rec := httptest.NewRecorder()
				mux.ServeHTTP(rec, r)
				var resp struct {
					Job *Job `json:"job"`
				}
				_ = json.Unmarshal(rec.Body.Bytes(), &resp)
				if resp.Job == nil {
					return
				}
				mu.Lock()
				if seen[resp.Job.ID] {
					t.Errorf("double-leased job %s!", resp.Job.ID)
				}
				seen[resp.Job.ID] = true
				mu.Unlock()
			}
		}(wIdx)
	}
	wg.Wait()
	if len(seen) != 20 {
		t.Fatalf("expected 20 distinct leased jobs, got %d", len(seen))
	}
}
