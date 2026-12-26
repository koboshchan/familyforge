package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func uploadPath(query string, raw []byte, gz bool) string {
	enc := "raw"
	if gz {
		enc = "gzip"
	}
	return fmt.Sprintf("/api/v3/blobs?%s&format=2&encoding=%s&sha256=%x", query, enc, sha256.Sum256(raw))
}

func TestBlobFormat2(t *testing.T) {
	dir := t.TempDir()
	s := NewStateWithDir(nil, "test", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, false)
	t.Cleanup(s.Blobs.Close)
	mux := s.buildMux()
	check := func(path string, body []byte, status int) {
		t.Helper()
		req := httptest.NewRequest("POST", path, bytes.NewReader(body))
		req.Header.Set("Authorization", "Bearer test")
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		if w.Code != status || (status != 200 && !strings.Contains(w.Body.String(), "Update required")) {
			t.Fatalf("got %d %s", w.Code, w.Body.String())
		}
	}
	raw := makeRawBlobF64(12, 1)
	raw[0], raw[1], raw[2] = 0x1f, 0x8b, 0xff
	gz, err := GzipBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	const q = "n=12&dtype=f64"
	check("/api/v3/blobs?"+q, raw, 426)
	check("/api/v3/blobs?"+q, gz, 426)
	check("/api/v3/lease", []byte(`{"version":"v3-native"}`), 200)
	check(uploadPath(q, raw, false), raw, 400)
	check(uploadPath(q, raw, true), raw, 400)
	check(uploadPath(q, gz, true), gz, 400)
	check(uploadPath(q, raw, true), gz, 200)
	got, err := s.Blobs.Get(fmt.Sprintf("%x", sha256.Sum256(raw)))
	if err != nil || !bytes.Equal(raw, got) {
		t.Fatal("escaped upload did not round-trip")
	}
}

func makeRawBlobF64(n int, seed float64) []byte {
	buf := make([]byte, n*3*8)
	for i := 0; i < n*3; i++ {
		binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(seed+float64(i)*0.01))
	}
	return buf
}

func makeRawBlobF32Batch(k, n int) []byte {
	buf := make([]byte, k*n*3*4)
	for i := 0; i < k*n*3; i++ {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(i)*0.005))
	}
	return buf
}

func TestV3StagedPipelineFP64RoutingBasinDedupAndSync(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 16, 20, 0, 0, 0, time.UTC)
	s := NewStateWithDir(map[string]string{}, "sharedTok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, false)
	t.Cleanup(s.Blobs.Close)
	s.Now = func() time.Time { return now }
	mux := s.buildMux()

	doJSON := func(method, path, wid string, body any) *httptest.ResponseRecorder {
		var rdr io.Reader
		if body != nil {
			b, _ := json.Marshal(body)
			rdr = bytes.NewReader(b)
		}
		req := httptest.NewRequest(method, path, rdr)
		req.Header.Set("Authorization", "Bearer sharedTok")
		if wid != "" {
			req.Header.Set("X-Worker-ID", wid)
		}
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		return w
	}

	uploadBlob := func(query string, raw []byte, useGzip bool) string {
		payload := raw
		if useGzip {
			var err error
			payload, err = GzipBytes(raw)
			if err != nil {
				t.Fatalf("gzip failed: %v", err)
			}
		}
		req := httptest.NewRequest("POST", uploadPath(query, raw, useGzip), bytes.NewReader(payload))
		req.Header.Set("Authorization", "Bearer sharedTok")
		if useGzip {
			req.Header.Set("Content-Encoding", "gzip")
		}
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		if w.Code != 200 {
			t.Fatalf("blob upload failed (%d): %s", w.Code, w.Body.String())
		}
		var out struct {
			BlobHash string `json:"blob_hash"`
		}
		_ = json.Unmarshal(w.Body.Bytes(), &out)
		return out.BlobHash
	}

	// 1. Seed target n=101 + one CPU family_search job
	tr := true
	w := doJSON("POST", "/api/v3/targets/seed", "admin", V3SeedRequest{
		Targets: []V3TargetSeedItem{
			{N: 101, MainL: 10.625, Tier: "k2_plus_1_bump", Priority: 120.0, Families: []string{"bui_mcclenagan_trapezoid"}},
		},
		Jobs: []V3JobSeedSpec{
			{Stage: StageFamilySearch, N: 101, Family: "bui_mcclenagan_trapezoid", Seed: 1, BatchSize: 32, Priority: 120.0, MainL: 10.625},
		},
		EnableAutoWave: &tr,
	})
	if w.Code != 200 {
		t.Fatalf("v3 seed failed: %d %s", w.Code, w.Body.String())
	}

	// 2. Mac CPU worker leases family_search, uploads gzipped f32 seed pack, and reports
	w = doJSON("POST", "/api/v3/lease", "mac-m3", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:   "mac-m3",
		DeviceType: "Apple_M3_Max",
		Capabilities: &WorkerCapabilities{
			Roles:        []string{StageCloseCertify, StageFamilySearch},
			Backend:      "cpu",
			SupportsFP64: true,
			CPUCores:     14,
		},
	})
	var lMac struct {
		Job     *V3Job `json:"job"`
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &lMac)
	if lMac.Job == nil || lMac.Job.Stage != StageFamilySearch || lMac.Job.N != 101 {
		t.Fatalf("expected Mac to lease family_search n=101, got %+v", lMac.Job)
	}

	seedPackHash := uploadBlob("n=101&dtype=f32", makeRawBlobF32Batch(32, 101), true)
	w = doJSON("POST", "/api/v3/report", "mac-m3", V3ReportRequest{
		LeaseID:      lMac.LeaseID,
		WorkerID:     "mac-m3",
		N:            101,
		Family:       "bui_mcclenagan_trapezoid",
		Stage:        StageFamilySearch,
		Complete:     true,
		SeedBlobHash: seedPackHash,
		SeedCount:    32,
		SeedBestL:    10.71,
		Stats:        &ReportStats{Attempts: 32, WallSec: 0.4, Throughput: 80},
	})
	if w.Code != 200 {
		t.Fatalf("family_search report failed: %d %s", w.Code, w.Body.String())
	}

	// 3. Register an A100 (high FP64) AND an RTX 4070S (low FP64)
	// First, 4070S leases -> MUST receive the CPU-generated squeeze_broad seed-pack job!
	w = doJSON("POST", "/api/v3/lease", "desktop-4070s", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:   "desktop-4070s",
		DeviceType: "RTX_4070_SUPER",
		Capabilities: &WorkerCapabilities{
			Roles:        []string{StageSqueezeBroad, StageSqueezeRefine},
			Backend:      "cuda",
			VRAMGB:       12.0,
			FP64TFLOPS:   0.55,
			SupportsFP64: true,
		},
	})
	var l4070 struct {
		Job     *V3Job `json:"job"`
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &l4070)
	if l4070.Job == nil || l4070.Job.Stage != StageSqueezeBroad || l4070.Job.SeedBlobHash != seedPackHash {
		t.Fatalf("expected 4070S to lease CPU seed-pack squeeze_broad, got %+v", l4070.Job)
	}

	// Verify gzip download of seed pack works
	dlReq := httptest.NewRequest("GET", "/api/v3/blobs/"+seedPackHash, nil)
	dlReq.Header.Set("Authorization", "Bearer sharedTok")
	dlReq.Header.Set("Accept-Encoding", "gzip")
	dlRec := httptest.NewRecorder()
	mux.ServeHTTP(dlRec, dlReq)
	if dlRec.Code != 200 || dlRec.Header().Get("Content-Encoding") != "gzip" {
		t.Fatalf("expected gzipped blob response, code=%d hdr=%s", dlRec.Code, dlRec.Header().Get("Content-Encoding"))
	}
	rawSeedBack, err := MaybeGunzip(dlRec.Body.Bytes())
	if err != nil || len(rawSeedBack) != 32*101*12 {
		t.Fatalf("gunzip mismatch: len=%d err=%v", len(rawSeedBack), err)
	}

	// 4070S reports 2 Stage-1 survivors (plus 1 duplicate graph_hash) -> RefineBuffer[101] gets 2 items!
	b1 := uploadBlob("n=101&dtype=f64", makeRawBlobF64(101, 1.0), true)
	b2 := uploadBlob("n=101&dtype=f64", makeRawBlobF64(101, 2.0), false)
	w = doJSON("POST", "/api/v3/report", "desktop-4070s", V3ReportRequest{
		LeaseID:  l4070.LeaseID,
		WorkerID: "desktop-4070s",
		N:        101,
		Family:   "bui_mcclenagan_trapezoid",
		Stage:    StageSqueezeBroad,
		Complete: true,
		Candidates: []EliteCandidate{
			{L: 10.640, RawL: 10.640, GraphHash: "basin_101_a", BlobHash: b1, Family: "bui_mcclenagan_trapezoid"},
			{L: 10.655, RawL: 10.655, GraphHash: "basin_101_b", BlobHash: b2, Family: "bui_mcclenagan_trapezoid"},
		},
		Stats: &ReportStats{Attempts: 2048, WallSec: 2.0, Throughput: 1024},
	})
	if w.Code != 200 {
		t.Fatalf("squeeze_broad report failed: %d %s", w.Code, w.Body.String())
	}

	// 4. Advance clock 10s (>= DefaultRefineMaxWaitS) and bring Colab A100 online!
	// A100 leases -> MUST receive aggregated squeeze_refine job with BOTH items!
	now = now.Add(10 * time.Second)
	w = doJSON("POST", "/api/v3/lease", "colab-a100", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:   "colab-a100",
		DeviceType: "NVIDIA_A100_40GB",
		Capabilities: &WorkerCapabilities{
			Roles:        []string{StageSqueezeRefine, StageSqueezeBroad},
			Backend:      "cuda",
			VRAMGB:       40.0,
			FP64TFLOPS:   9.7,
			SupportsFP64: true,
		},
	})
	var lA100 struct {
		Job     *V3Job `json:"job"`
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &lA100)
	if lA100.Job == nil || lA100.Job.Stage != StageSqueezeRefine || len(lA100.Job.InputItems) != 2 {
		t.Fatalf("expected A100 to lease aggregated squeeze_refine (2 items), got %+v", lA100.Job)
	}

	// Test graceful release on SIGINT: A100 releases lease -> items return to RefineBuffer, RequeueCount stays 0!
	w = doJSON("POST", "/api/v3/release", "colab-a100", V3ReleaseRequest{LeaseID: lA100.LeaseID, WorkerID: "colab-a100"})
	if w.Code != 200 {
		t.Fatalf("release failed: %d", w.Code)
	}

	// While A100 is online (high FP64 active!), 4070S asks for work -> MUST NOT steal squeeze_refine from A100; gets auto-wave squeeze_broad instead!
	w = doJSON("POST", "/api/v3/lease", "desktop-4070s", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:   "desktop-4070s",
		DeviceType: "RTX_4070_SUPER",
		Capabilities: &WorkerCapabilities{
			Roles:        []string{StageSqueezeBroad, StageSqueezeRefine},
			Backend:      "cuda",
			VRAMGB:       12.0,
			FP64TFLOPS:   0.55,
			SupportsFP64: true,
		},
	})
	var l4070Second struct {
		Job *V3Job `json:"job"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &l4070Second)
	if l4070Second.Job == nil || l4070Second.Job.Stage != StageSqueezeBroad {
		t.Fatalf("expected 4070S to leave squeeze_refine for online A100 and take squeeze_broad, got %+v", l4070Second.Job)
	}

	// A100 re-leases squeeze_refine and reports Stage-2 FP64 results -> auto-enqueues close_certify!
	w = doJSON("POST", "/api/v3/lease", "colab-a100", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID: "colab-a100",
		Capabilities: &WorkerCapabilities{
			Roles:        []string{StageSqueezeRefine, StageSqueezeBroad},
			Backend:      "cuda",
			VRAMGB:       40.0,
			FP64TFLOPS:   9.7,
			SupportsFP64: true,
		},
	})
	_ = json.Unmarshal(w.Body.Bytes(), &lA100)
	if lA100.Job == nil || lA100.Job.Stage != StageSqueezeRefine {
		t.Fatalf("expected A100 to re-lease squeeze_refine, got %+v", lA100.Job)
	}

	bRef := uploadBlob("n=101&dtype=f64", makeRawBlobF64(101, 3.0), true)
	w = doJSON("POST", "/api/v3/report", "colab-a100", V3ReportRequest{
		LeaseID:  lA100.LeaseID,
		WorkerID: "colab-a100",
		N:        101,
		Family:   "bui_mcclenagan_trapezoid",
		Stage:    StageSqueezeRefine,
		Complete: true,
		Candidates: []EliteCandidate{
			{L: 10.628, RawL: 10.640, MinGap: 1e-12, GraphHash: "basin_101_a", BlobHash: bRef, Family: "bui_mcclenagan_trapezoid"},
		},
		Stats: &ReportStats{Attempts: 2, Stage2Count: 2, FeasibleCount: 2, WallSec: 0.5, BestL: 10.628},
	})
	if w.Code != 200 {
		t.Fatalf("squeeze_refine report failed: %d %s", w.Code, w.Body.String())
	}

	// 5. Start a background long-poll /api/v3/sync listener BEFORE Mac closes & certifies a strict win!
	var syncWG sync.WaitGroup
	var syncEvents []SyncEvent
	startSeq := s.Events.CurrentSeq()
	syncWG.Add(1)
	go func() {
		defer syncWG.Done()
		req := httptest.NewRequest("GET", "/api/v3/sync?since="+itoa(int(startSeq))+"&wait=5", nil)
		req.Header.Set("Authorization", "Bearer sharedTok")
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		var out struct {
			Events []SyncEvent `json:"events"`
		}
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		syncEvents = out.Events
	}()
	time.Sleep(40 * time.Millisecond)

	// Mac CPU leases -> MUST prioritize close_certify over family_search!
	w = doJSON("POST", "/api/v3/lease", "mac-m3", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID: "mac-m3",
		Capabilities: &WorkerCapabilities{
			Roles:        []string{StageCloseCertify, StageFamilySearch},
			Backend:      "cpu",
			SupportsFP64: true,
		},
	})
	var lClose struct {
		Job     *V3Job `json:"job"`
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &lClose)
	if lClose.Job == nil || lClose.Job.Stage != StageCloseCertify || len(lClose.Job.InputItems) != 1 {
		t.Fatalf("expected Mac to lease close_certify, got %+v", lClose.Job)
	}

	bClosed := uploadBlob("n=101&dtype=f64", makeRawBlobF64(101, 4.0), true)
	csvWin := "id,x,y,deg\n101_0,s0.0,s0.0,s0.0\n"
	w = doJSON("POST", "/api/v3/report", "mac-m3", V3ReportRequest{
		LeaseID:  lClose.LeaseID,
		WorkerID: "mac-m3",
		N:        101,
		Family:   "bui_mcclenagan_trapezoid",
		Stage:    StageCloseCertify,
		Complete: true,
		Candidates: []EliteCandidate{
			{
				L:                10.621,
				RawL:             10.628,
				MinGap:           1e-12,
				GraphHash:        "basin_101_a_closed",
				BlobHash:         bClosed,
				Family:           "bui_mcclenagan_trapezoid",
				Closed:           true,
				BeatsMain:        true,
				DeltaMM:          4.0,
				CertifiedLiteral: "10.6210000000",
				CertifiedPandas:  "10.6210000000",
				CSVText:          csvWin,
			},
		},
		Stats: &ReportStats{Attempts: 1, CPUClosed: 1, FeasibleCount: 1, WallSec: 2.1, BestL: 10.621},
	})
	if w.Code != 200 {
		t.Fatalf("close_certify report failed: %d %s", w.Code, w.Body.String())
	}

	syncWG.Wait()
	if len(syncEvents) == 0 {
		t.Fatalf("expected live /api/v3/sync long-poll to wake immediately on certified win!")
	}

	// 6. Basin Dedup Check: reporting basin_101_a again at worse/equal L MUST NOT enqueue another close_certify job!
	w = doJSON("POST", "/api/v3/candidates", "colab-a100", V3StreamCandidatesRequest{
		WorkerID: "colab-a100",
		N:        101,
		Family:   "bui_mcclenagan_trapezoid",
		Stage:    StageSqueezeRefine,
		Candidates: []EliteCandidate{
			{L: 10.628, RawL: 10.640, GraphHash: "basin_101_a", BlobHash: bRef, Family: "bui_mcclenagan_trapezoid"},
		},
	})
	var dupResp struct {
		EnqueuedDownstream int `json:"enqueued_downstream"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &dupResp)
	if dupResp.EnqueuedDownstream != 0 {
		t.Fatalf("expected basin_101_a duplicate to be skipped by basin dedup, got enqueued=%d", dupResp.EnqueuedDownstream)
	}

	// 7. Legacy v2 client querying /api/v2/elites?n=101 MUST receive hydrated coords_b64 from the v3 win!
	v2Req := httptest.NewRequest("GET", "/api/v2/elites?n=101", nil)
	v2Req.Header.Set("Authorization", "Bearer sharedTok")
	v2Rec := httptest.NewRecorder()
	mux.ServeHTTP(v2Rec, v2Req)
	var v2El struct {
		Elites []EliteCandidate `json:"elites"`
	}
	_ = json.Unmarshal(v2Rec.Body.Bytes(), &v2El)
	if len(v2El.Elites) == 0 || v2El.Elites[0].CoordsB64 == "" {
		t.Fatalf("expected v2 elites endpoint to hydrate coords_b64 from v3 blob store")
	}

	// 8. Flush snapshot, reload from disk, and verify WAL + snapshot durability
	if err := s.FlushSnapshot(); err != nil {
		t.Fatalf("FlushSnapshot failed: %v", err)
	}
	sReload := NewStateWithDir(map[string]string{}, "sharedTok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, false)
	t.Cleanup(sReload.Blobs.Close)
	if len(sReload.V2.CertifiedWins) != 1 || sReload.V2.CertifiedWins[101].CSVText == "" {
		t.Fatalf("reloaded v3 state missing certified win or CSVText")
	}
	if br := sReload.Basins[101]["basin_101_a"]; br == nil || br.Status != BasinClosed {
		t.Fatalf("reloaded v3 state lost pre-close basin_101_a closed status: %+v", br)
	}
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}

func TestLiveProductionV2StateCopyMigration(t *testing.T) {
	liveFile := os.Getenv("FAMILYFORGE_TEST_V2_SNAPSHOT")
	if liveFile == "" {
		t.Skip("FAMILYFORGE_TEST_V2_SNAPSHOT not set")
	}
	raw, err := os.ReadFile(liveFile)
	if err != nil {
		t.Skipf("live state file %s not accessible in this environment: %v", liveFile, err)
	}
	dir := t.TempDir()
	v2Copy := filepath.Join(dir, "forge_v2_state.json")
	if err := os.WriteFile(v2Copy, raw, 0600); err != nil {
		t.Fatalf("copy failed: %v", err)
	}

	s := NewStateWithDir(map[string]string{}, "shared", filepath.Join(dir, "hall.json"), v2Copy, dir, 900, true)
	t.Cleanup(s.Blobs.Close)
	if len(s.V2.Jobs) < 3000 {
		t.Fatalf("expected >=3000 migrated v2 jobs, got %d", len(s.V2.Jobs))
	}
	if len(s.V2.Elites) < 50 {
		t.Fatalf("expected >=50 migrated elite n-groups, got %d", len(s.V2.Elites))
	}
	if len(s.Targets) < 200 {
		t.Fatalf("expected >=200 inferred structural targets, got %d", len(s.Targets))
	}

	// Verify state_meta.json is dramatically smaller than 7.17 MB forge_v2_state.json (blobs extracted!)
	metaInfo, err := os.Stat(filepath.Join(dir, "state_meta.json"))
	if err != nil {
		t.Fatalf("state_meta.json not created: %v", err)
	}
	if metaInfo.Size() >= int64(len(raw))/2 {
		t.Fatalf("expected compact state_meta.json (<50%% of raw v2 JSON), got %d vs %d", metaInfo.Size(), len(raw))
	}

	// Verify hydrated v2 elites roundtrip cleanly for an actual migrated group
	for n, pool := range s.V2.Elites {
		if len(pool) > 0 && pool[0].BlobHash != "" {
			hyd := s.hydrateEliteLocked(pool[0])
			if len(hyd.CoordsB64) == 0 {
				t.Fatalf("failed to hydrate coords_b64 for migrated n=%d", n)
			}
			break
		}
	}
}

func TestV3HeartbeatCancelAndConcurrentMixedFleetStress(t *testing.T) {
	dir := t.TempDir()
	s := NewStateWithDir(map[string]string{}, "sharedTok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, true)
	t.Cleanup(s.Blobs.Close)
	s.StartFlusher(50 * time.Millisecond)
	defer s.Close()
	mux := s.buildMux()

	doJSON := func(method, path, wid string, body any) *httptest.ResponseRecorder {
		var rdr io.Reader
		if body != nil {
			b, _ := json.Marshal(body)
			rdr = bytes.NewReader(b)
		}
		req := httptest.NewRequest(method, path, rdr)
		req.Header.Set("Authorization", "Bearer sharedTok")
		if wid != "" {
			req.Header.Set("X-Worker-ID", wid)
		}
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		return w
	}

	// Seed 4 targets
	tr := true
	doJSON("POST", "/api/v3/targets/seed", "admin", V3SeedRequest{
		Targets: []V3TargetSeedItem{
			{N: 10, MainL: 3.7071, Tier: "general", Priority: 100},
			{N: 11, MainL: 3.8770, Tier: "near_integer_wall", Priority: 110},
			{N: 17, MainL: 4.8300, Tier: "k2_plus_1_bump", Priority: 115},
			{N: 18, MainL: 4.9200, Tier: "general", Priority: 105},
		},
		EnableAutoWave: &tr,
	})

	// Test heartbeat cancel when a close_certify basin is closed via mid-job stream by another worker
	raw10 := makeRawBlobF64(10, 0.5)
	reqUp := httptest.NewRequest("POST", uploadPath("n=10&dtype=f64", raw10, false), bytes.NewReader(raw10))
	reqUp.Header.Set("Authorization", "Bearer sharedTok")
	recUp := httptest.NewRecorder()
	mux.ServeHTTP(recUp, reqUp)
	var upOut struct {
		BlobHash string `json:"blob_hash"`
	}
	_ = json.Unmarshal(recUp.Body.Bytes(), &upOut)

	doJSON("POST", "/api/v3/candidates", "a100-x", V3StreamCandidatesRequest{
		WorkerID: "a100-x",
		N:        10,
		Family:   "interior_grain_junction",
		Stage:    StageSqueezeRefine,
		Candidates: []EliteCandidate{
			{L: 3.715, RawL: 3.720, GraphHash: "cancel_test_hash", BlobHash: upOut.BlobHash, Family: "interior_grain_junction"},
		},
	})

	wLease := doJSON("POST", "/api/v3/lease", "cpu-slow", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:     "cpu-slow",
		Capabilities: &WorkerCapabilities{Roles: []string{StageCloseCertify}, Backend: "cpu", SupportsFP64: true},
	})
	var lSlow struct {
		Job     *V3Job `json:"job"`
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(wLease.Body.Bytes(), &lSlow)
	if lSlow.Job == nil || lSlow.Job.Stage != StageCloseCertify {
		t.Fatalf("expected close_certify lease, got %+v", lSlow.Job)
	}

	// Another worker closes cancel_test_hash first!
	doJSON("POST", "/api/v3/candidates", "cpu-fast", V3StreamCandidatesRequest{
		WorkerID: "cpu-fast",
		N:        10,
		Family:   "interior_grain_junction",
		Stage:    StageCloseCertify,
		Candidates: []EliteCandidate{
			{L: 3.710, RawL: 3.715, GraphHash: "cancel_test_hash", BlobHash: upOut.BlobHash, Closed: true},
		},
	})

	wHB := doJSON("POST", "/api/v3/heartbeat", "cpu-slow", HeartbeatRequest{LeaseID: lSlow.LeaseID, WorkerID: "cpu-slow"})
	var hbOut struct {
		Cancel bool `json:"cancel"`
	}
	_ = json.Unmarshal(wHB.Body.Bytes(), &hbOut)
	if !hbOut.Cancel {
		t.Fatalf("expected heartbeat cancel=true after basin was already closed by peer!")
	}

	// Concurrent mixed fleet stress test (CPUs + low-FP64 GPUs + high-FP64 A100 + v2 client + sync pollers)
	var wg sync.WaitGroup
	for g := 0; g < 10; g++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			wid := "stress-w-" + itoa(idx)
			var caps WorkerCapabilities
			switch idx % 3 {
			case 0:
				caps = WorkerCapabilities{Roles: []string{StageCloseCertify, StageFamilySearch}, Backend: "cpu", SupportsFP64: true}
			case 1:
				caps = WorkerCapabilities{Roles: []string{StageSqueezeBroad, StageSqueezeRefine}, Backend: "cuda", VRAMGB: 16, FP64TFLOPS: 0.3, SupportsFP64: true}
			default:
				caps = WorkerCapabilities{Roles: []string{StageSqueezeRefine, StageSqueezeBroad}, Backend: "cuda", VRAMGB: 40, FP64TFLOPS: 9.7, SupportsFP64: true}
			}
			for step := 0; step < 6; step++ {
				rec := doJSON("POST", "/api/v3/lease", wid, V3LeaseRequest{Build: minimumWorkerBuild, WorkerID: wid, Capabilities: &caps, AllowAutoWave: true})
				var lr struct {
					Job     *V3Job `json:"job"`
					LeaseID string `json:"lease_id"`
				}
				_ = json.Unmarshal(rec.Body.Bytes(), &lr)
				if lr.Job == nil {
					continue
				}
				raw := makeRawBlobF64(lr.Job.N, float64(idx*10+step))
				upR := httptest.NewRequest("POST", uploadPath("n="+itoa(lr.Job.N)+"&dtype=f64", raw, false), bytes.NewReader(raw))
				upR.Header.Set("Authorization", "Bearer sharedTok")
				upW := httptest.NewRecorder()
				mux.ServeHTTP(upW, upR)
				var uo struct {
					BlobHash string `json:"blob_hash"`
				}
				_ = json.Unmarshal(upW.Body.Bytes(), &uo)

				doJSON("POST", "/api/v3/report", wid, V3ReportRequest{
					LeaseID:  lr.LeaseID,
					WorkerID: wid,
					N:        lr.Job.N,
					Family:   lr.Job.Family,
					Stage:    lr.Job.Stage,
					Complete: true,
					Candidates: []EliteCandidate{
						{L: lr.Job.MainL + 0.01, RawL: lr.Job.MainL + 0.02, GraphHash: "h_" + itoa(idx) + "_" + itoa(step), BlobHash: uo.BlobHash, Family: lr.Job.Family},
					},
					Stats: &ReportStats{Attempts: 64, WallSec: 0.1, Throughput: 640, BestL: lr.Job.MainL + 0.01},
				})
				_ = doJSON("GET", "/api/v3/stats", wid, nil)
				_ = doJSON("GET", "/api/v3/sync?since=0&wait=0", wid, nil)
			}
		}(g)
	}
	wg.Wait()
}

func TestPublicCurrentScoreUsesOnlyUnmergedCertifiedWins(t *testing.T) {
	s := NewState(nil, "", "", "", 120)
	mux := s.buildMux()
	summary := func() publicBestSummary {
		t.Helper()
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, httptest.NewRequest("GET", "/api/public/stats", nil))
		var stats publicStatsPayload
		if err := json.Unmarshal(w.Body.Bytes(), &stats); err != nil {
			t.Fatal(err)
		}
		return stats.BestCurrent.Summary
	}

	s.BaselineScore = 22.125
	s.BaselineMainL = map[int]float64{4: 2.2, 9: 3.3, 16: 4.4, 25: 5.5, 36: 6.6}
	s.V2.Elites[4] = []EliteCandidate{{L: 2.01}}
	s.V2.Elites[16] = []EliteCandidate{{L: 4.1, Closed: true}}
	s.V2.CertifiedWins[25] = EliteCandidate{L: 5.5}    // merged
	s.V2.CertifiedWins[36] = EliteCandidate{L: 6.6001} // beaten by main
	if got := summary(); got.CurrentScore != s.BaselineScore || got.CertifiedWins != 0 {
		t.Fatalf("without unmerged wins, expected main score, got %+v", got)
	}

	s.V2.CertifiedWins[4] = EliteCandidate{L: 2.16} // better uncertified elite
	s.V2.CertifiedWins[9] = EliteCandidate{L: 3.27} // no elite or active target
	want := s.BaselineScore - 0.04/2 - 0.03/3
	if got := summary(); math.Abs(got.CurrentScore-want) > 1e-12 || got.CertifiedWins != 2 {
		t.Fatalf("expected two certified wins and score %.9f, got %+v", want, got)
	}
}

func TestPublicStatsOnlyNoResultsLeakAndWorkerAuthEnforced(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 18, 15, 0, 0, 0, time.UTC)
	s := NewStateWithDir(map[string]string{}, "secretWorkerTok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, true)
	t.Cleanup(s.Blobs.Close)
	s.StartedAt = now.Add(-3665 * time.Second)
	s.Now = func() time.Time { return now }
	defer s.Close()
	mux := s.buildMux()

	// Seed a sensitive target, lease it, and report an elite + certified win with protected coordinates/hashes/families
	bSeed, _ := json.Marshal(V3SeedRequest{
		Targets: []V3TargetSeedItem{{N: 266, MainL: 16.82302875, Tier: "general", Priority: 100}},
		Jobs:    []V3JobSeedSpec{{Stage: StageCloseCertify, N: 266, Family: "motif_step_surgical", Seed: 7, MainL: 16.82302875}},
	})
	reqSeed := httptest.NewRequest("POST", "/api/v3/targets/seed", bytes.NewReader(bSeed))
	reqSeed.Header.Set("Authorization", "Bearer secretWorkerTok")
	mux.ServeHTTP(httptest.NewRecorder(), reqSeed)

	bLease, _ := json.Marshal(V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:     "desktop-gpu-1",
		DeviceType:   "rtx_4070_super",
		Capabilities: &WorkerCapabilities{Roles: []string{StageCloseCertify}, Backend: "cuda", SupportsFP64: true},
	})
	reqLease := httptest.NewRequest("POST", "/api/v3/lease", bytes.NewReader(bLease))
	reqLease.Header.Set("Authorization", "Bearer secretWorkerTok")
	recLease := httptest.NewRecorder()
	mux.ServeHTTP(recLease, reqLease)

	s.Lock()
	s.V2.Elites[266] = []EliteCandidate{{
		N:         266,
		L:         16.82250000,
		RawL:      16.82250000,
		Closed:    true,
		Family:    "motif_step_surgical",
		WorkerID:  "secret-elite-owner",
		BlobHash:  "deadbeefblobhash266",
		GraphHash: "cafebabebasinhash266",
		CoordsB64: "SECRET_COORDS_BASE64_PAYLOAD",
	}}
	s.V2.CertifiedWins[266] = EliteCandidate{
		N:                266,
		L:                16.82250000,
		Closed:           true,
		Family:           "motif_step_surgical",
		WorkerID:         "secret-elite-owner",
		BlobHash:         "deadbeefblobhash266",
		GraphHash:        "cafebabebasinhash266",
		CertifiedLiteral: "16.822500000000",
		CertifiedPandas:  "16.822500000000",
		CSVText:          "id,x,y,deg\n266_0,s0.5000,s0.5000,s45.0\n",
	}
	s.Unlock()

	// 1. Public "/" and "/api/public/stats" succeed WITHOUT auth
	recRoot := httptest.NewRecorder()
	mux.ServeHTTP(recRoot, httptest.NewRequest("GET", "/", nil))
	if recRoot.Code != 200 || !strings.Contains(recRoot.Body.String(), "/api/public/stats") || !strings.Contains(recRoot.Body.String(), "Best Current Results") {
		t.Fatalf("expected 200 public stats page with Best Current Results on /, got %d", recRoot.Code)
	}
	html := recRoot.Body.String()
	if strings.Count(html, `class="kpi"`) != 5 || !strings.Contains(html, "<h2>Current Score</h2>") || !strings.Contains(html, "bs.current_score") {
		t.Fatal("expected a fifth public stat card for the current score")
	}

	// Seed an old stale worker (>10 min ago) and verify it is hidden from public fleet list
	s.Lock()
	s.V2.Workers["stale-worker-old"] = &WorkerInfo{
		WorkerID:      "stale-worker-old",
		DeviceType:    "old_gpu",
		LastSeen:      now.Add(-15 * time.Minute),
		JobsCompleted: 5,
		TotalLayouts:  500,
	}
	s.Unlock()

	recPub := httptest.NewRecorder()
	mux.ServeHTTP(recPub, httptest.NewRequest("GET", "/api/public/stats", nil))
	if recPub.Code != 200 {
		t.Fatalf("expected 200 on /api/public/stats, got %d", recPub.Code)
	}
	pubBody := recPub.Body.String()
	if strings.Contains(pubBody, `"current_score"`) {
		t.Fatal("current score should be unavailable until a baseline is loaded")
	}
	for _, forbidden := range []string{
		"coords_b64", "SECRET_COORDS_BASE64_PAYLOAD", "id,x,y,deg", "266_0", "s0.5000",
		"blob_hash", "deadbeefblobhash266", "graph_hash", "cafebabebasinhash266",
		"motif_step_surgical", "secret-elite-owner", "secretWorkerTok",
		"active_n", "stale-worker-old", "bandit_top", "operator_stats",
	} {
		if strings.Contains(pubBody, forbidden) {
			t.Fatalf("public stats leaked protected/stale token %q: %s", forbidden, pubBody)
		}
	}
	var parsed publicStatsPayload
	if err := json.Unmarshal(recPub.Body.Bytes(), &parsed); err != nil {
		t.Fatalf("invalid public stats json: %v", err)
	}
	if parsed.UptimeSec != 3665 || parsed.Fleet.OnlineWorkers != 1 || parsed.Jobs.ActiveLeases != 1 {
		t.Fatalf("unexpected public stats values: %+v", parsed)
	}
	if parsed.BestCurrent.Summary.StrictWins != 1 || parsed.BestCurrent.Summary.CertifiedWins != 1 || len(parsed.BestCurrent.Results) != 1 {
		t.Fatalf("expected 1 certified strict win in best_current, got %+v", parsed.BestCurrent)
	}
	if r0 := parsed.BestCurrent.Results[0]; r0.N != 266 || r0.Status != "certified" || r0.GapMM >= -0.5 {
		t.Fatalf("unexpected best_current row: %+v", r0)
	}

	// 2. All worker & data endpoints MUST still enforce Bearer token auth (401 without token)
	for _, ep := range []struct{ method, path string }{
		{"POST", "/api/v3/lease"},
		{"GET", "/api/v3/stats"},
		{"GET", "/api/v3/elites?n=266"},
		{"GET", "/api/v3/sync?since=0&wait=0"},
		{"POST", "/api/v3/targets/seed"},
		{"GET", "/api/v3/baseline/merged.csv"},
		{"POST", "/api/v3/baseline/refresh"},
		{"GET", "/api/v2/export/final.csv"},
	} {
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(ep.method, ep.path, nil))
		if rec.Code != 401 {
			t.Fatalf("expected 401 without token on %s %s, got %d", ep.method, ep.path, rec.Code)
		}
	}
}

func TestCloseCertifyQueuePruningPriorityEvictionAndPublicLayout(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 18, 22, 0, 0, 0, time.UTC)
	s := NewStateWithDir(map[string]string{}, "tok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, true)
	t.Cleanup(s.Blobs.Close)
	s.Now = func() time.Time { return now }
	defer s.Close()
	mux := s.buildMux()

	s.Lock()
	s.Targets[963] = &TargetMeta{N: 963, MainL: 31.500, Tier: "high_n_excess", BasePriority: 120}
	// Seed 2 closed elites at 31.498 so target is past initial baseline allowance and refL = 31.498
	s.V2.Elites[963] = []EliteCandidate{
		{N: 963, L: 31.498, Closed: true, GraphHash: "el1"},
		{N: 963, L: 31.499, Closed: true, GraphHash: "el2"},
	}
	s.BestL[963] = 31.498

	// Insert 20 competitive jobs (within margin) + 5 stale uncompetitive jobs (+0.09 worse than refL)
	for i := 0; i < 20; i++ {
		candL := 31.500 + float64(i)*0.001 // 31.500 .. 31.519 (all within ~0.037 margin)
		gh := "comp_h_" + itoa(i)
		s.upsertBasinLocked(963, gh, BasinClosing, candL, "bh", "motif_step_surgical", "w1", now)
		s.enqueueCloseCertifyLocked(963, 31.500, []CandidateItem{{GraphHash: gh, BlobHash: "bh", L: candL, Family: "motif_step_surgical"}}, now)
	}
	for i := 0; i < 5; i++ {
		candL := 31.590 + float64(i)*0.005 // +0.092 above refL -> stale uncompetitive!
		gh := "stale_h_" + itoa(i)
		s.upsertBasinLocked(963, gh, BasinClosing, candL, "bh", "motif_step_surgical", "w1", now)
		s.enqueueCloseCertifyLocked(963, 31.500, []CandidateItem{{GraphHash: gh, BlobHash: "bh", L: candL, Family: "motif_step_surgical"}}, now)
	}
	// Also populate RefineBuffer with 30 items -> should report 2 pending squeeze_refine batches
	refItems := make([]CandidateItem, 30)
	for i := range refItems {
		refItems[i] = CandidateItem{GraphHash: "rf_" + itoa(i), BlobHash: "bh", L: 31.51}
	}
	s.RefineBuffer[963] = refItems

	pruned := s.pruneStaleCloseQueueLocked()
	pendAfter := s.pendingV3StageCountLocked(StageCloseCertify, false)
	// Verify per-n cap (MaxPendingClosePerN = 12) and stale eviction reset BasinClosing -> BasinRefined
	staleBasin := s.getBasinLocked(963, "stale_h_0")
	s.Unlock()

	if len(pruned) == 0 || pendAfter != MaxPendingClosePerN {
		t.Fatalf("expected pending close_certify pruned to MaxPendingClosePerN=%d, got %d (recs=%d)", MaxPendingClosePerN, pendAfter, len(pruned))
	}
	if staleBasin == nil || staleBasin.Status != BasinRefined {
		t.Fatalf("expected evicted stale basin to reset to BasinRefined, got %+v", staleBasin)
	}

	// Verify /api/public/stats reports RefineBuffer batches under squeeze_refine.pending and HTML has unclipped layout
	recPub := httptest.NewRecorder()
	mux.ServeHTTP(recPub, httptest.NewRequest("GET", "/api/public/stats", nil))
	var pub publicStatsPayload
	if err := json.Unmarshal(recPub.Body.Bytes(), &pub); err != nil {
		t.Fatalf("public stats unmarshal: %v", err)
	}
	if pub.Jobs.Stages[StageSqueezeRefine].Pending != 2 {
		t.Fatalf("expected squeeze_refine pending=2 from 30 RefineBuffer items, got %d", pub.Jobs.Stages[StageSqueezeRefine].Pending)
	}
	if pub.Jobs.Stages[StageCloseCertify].Pending != MaxPendingClosePerN {
		t.Fatalf("expected close_certify pending=%d, got %d", MaxPendingClosePerN, pub.Jobs.Stages[StageCloseCertify].Pending)
	}

	recHTML := httptest.NewRecorder()
	mux.ServeHTTP(recHTML, httptest.NewRequest("GET", "/", nil))
	html := recHTML.Body.String()
	if !strings.Contains(html, "minmax(400px,0.95fr)") || strings.Contains(html, "0.72fr 1.55fr") {
		t.Fatalf("expected unclipped stage-table grid layout in public HTML")
	}
}

func makeSyntheticMergedCSV1000(overrideSide map[int]float64) []byte {
	var b strings.Builder
	b.WriteString("id,n,square_id,x,y,angle\n")
	rowID := 0
	for n := 1; n <= 1000; n++ {
		k := int(math.Ceil(math.Sqrt(float64(n))))
		span := float64(k)
		if ov, ok := overrideSide[n]; ok && ov >= 1.0 {
			span = ov
		}
		// Place square 0 at (-span/2+0.5, -span/2+0.5) and square 1 (if n>=2) at (+span/2-0.5, +span/2-0.5) so bounding box is exact `span`
		for sid := 0; sid < n; sid++ {
			x, y := 0.0, 0.0
			if n >= 2 {
				if sid == 0 {
					x, y = -0.5*span+0.5, -0.5*span+0.5
				} else if sid == 1 {
					x, y = 0.5*span-0.5, 0.5*span-0.5
				}
			}
			b.WriteString(itoa(rowID) + "," + itoa(n) + "," + itoa(sid) + "," +
				strconv.FormatFloat(x, 'f', 9, 64) + "," +
				strconv.FormatFloat(y, 'f', 9, 64) + ",0.0\n")
			rowID++
		}
	}
	return []byte(b.String())
}

func TestAutoBaselineRefreshThroughputWindowInterleaveAndWalCompaction(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 19, 9, 0, 0, 0, time.UTC)
	s := NewStateWithDir(map[string]string{}, "tok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, true)
	t.Cleanup(s.Blobs.Close)
	s.Now = func() time.Time { return now }
	defer s.Close()
	mux := s.buildMux()

	// 1. Upload initial 1000-group baseline v1 where n=405 has L=20.632193 and n=542 has L=23.776309
	csvV1 := makeSyntheticMergedCSV1000(map[int]float64{
		405: 20.632193,
		406: 20.634000,
		542: 23.776309,
		543: 23.778000,
	})
	reqB1 := httptest.NewRequest("POST", "/api/v3/baseline/refresh?sha=4949ff31deadbeef", bytes.NewReader(csvV1))
	reqB1.Header.Set("Authorization", "Bearer tok")
	recB1 := httptest.NewRecorder()
	mux.ServeHTTP(recB1, reqB1)
	if recB1.Code != 200 {
		t.Fatalf("baseline v1 upload failed: %d %s", recB1.Code, recB1.Body.String())
	}

	// Verify gzipped /api/v3/baseline/merged.csv + ETag 304
	dl1 := httptest.NewRequest("GET", "/api/v3/baseline/merged.csv", nil)
	dl1.Header.Set("Authorization", "Bearer tok")
	dl1.Header.Set("Accept-Encoding", "gzip")
	recDL1 := httptest.NewRecorder()
	mux.ServeHTTP(recDL1, dl1)
	if recDL1.Code != 200 || recDL1.Header().Get("Content-Encoding") != "gzip" || recDL1.Header().Get("X-Baseline-SHA") != "4949ff31deadbeef" {
		t.Fatalf("unexpected baseline download response: code=%d enc=%s sha=%s", recDL1.Code, recDL1.Header().Get("Content-Encoding"), recDL1.Header().Get("X-Baseline-SHA"))
	}
	dl304 := httptest.NewRequest("GET", "/api/v3/baseline/merged.csv", nil)
	dl304.Header.Set("Authorization", "Bearer tok")
	dl304.Header.Set("If-None-Match", `"4949ff31deadbeef"`)
	rec304 := httptest.NewRecorder()
	mux.ServeHTTP(rec304, dl304)
	if rec304.Code != http.StatusNotModified {
		t.Fatalf("expected 304 Not Modified, got %d", rec304.Code)
	}

	// Seed 2 certified wins against v1: n=405 (20.631277, merged in v2) and n=542 (23.776305, still ahead in v2)
	s.Lock()
	s.V2.CertifiedWins[405] = EliteCandidate{N: 405, L: 20.631277, Closed: true, CertifiedLiteral: "20.631277", CertifiedPandas: "20.631277", CSVText: "id,x,y,deg\n"}
	s.V2.CertifiedWins[542] = EliteCandidate{N: 542, L: 23.776305, Closed: true, CertifiedLiteral: "23.776305", CertifiedPandas: "23.776305", CSVText: "id,x,y,deg\n"}
	s.V2.Elites[542] = []EliteCandidate{{N: 542, L: 23.776305, Closed: true, GraphHash: "win542"}}
	s.Unlock()

	// 2. Refresh baseline to v2 where n=405 was merged (20.631277), while n=542 is still 23.776309!
	csvV2 := makeSyntheticMergedCSV1000(map[int]float64{
		405: 20.631277,
		406: 20.634000,
		542: 23.776309,
		543: 23.778000,
	})
	reqB2 := httptest.NewRequest("POST", "/api/v3/baseline/refresh?sha=9a3bfbc3cafef00d", bytes.NewReader(csvV2))
	reqB2.Header.Set("Authorization", "Bearer tok")
	recB2 := httptest.NewRecorder()
	mux.ServeHTTP(recB2, reqB2)
	if recB2.Code != 200 {
		t.Fatalf("baseline v2 upload failed: %d %s", recB2.Code, recB2.Body.String())
	}

	// Only n=542 still improves the refreshed baseline. Keep the baseline hash private.
	recPub := httptest.NewRecorder()
	mux.ServeHTTP(recPub, httptest.NewRequest("GET", "/api/public/stats", nil))
	var pub publicStatsPayload
	if err := json.Unmarshal(recPub.Body.Bytes(), &pub); err != nil {
		t.Fatalf("public stats json: %v", err)
	}
	if strings.Contains(recPub.Body.String(), "baseline_sha") || strings.Contains(recPub.Body.String(), "9a3bfbc3") {
		t.Fatal("public stats exposed the baseline hash")
	}
	wantScore := s.BaselineScore + (23.776305-23.776309)/math.Sqrt(542)
	if got := pub.BestCurrent.Summary; got.CertifiedWins != 1 || got.StrictWins != 1 || math.Abs(got.CurrentScore-wantScore) > 1e-12 {
		t.Fatalf("expected only n=542 to improve the refreshed baseline, got %+v", got)
	}

	// 3. Verify FP32-dominant GPU (RTX 4070 SUPER) interleaves 2 squeeze_broad before 1 squeeze_refine,
	// and rolling throughput window is NOT overwritten by a 1-item CPU close_certify report!
	s.Lock()
	refItems := make([]CandidateItem, 30)
	for i := range refItems {
		refItems[i] = CandidateItem{GraphHash: "rf_inter_" + itoa(i), BlobHash: s.BaselineBlobs[405], L: 20.64}
	}
	s.RefineBuffer[405] = refItems
	s.Unlock()

	gpuCaps := &WorkerCapabilities{
		Roles:        []string{StageSqueezeBroad, StageSqueezeRefine},
		Backend:      "cuda",
		VRAMGB:       12.0,
		FP64TFLOPS:   0.55,
		FP32TFLOPS:   35.5,
		SupportsFP64: true,
	}
	stagesGot := make([]string, 0, 3)
	for step := 0; step < 3; step++ {
		bL, _ := json.Marshal(V3LeaseRequest{Build: minimumWorkerBuild, WorkerID: "hybrid-desk", Capabilities: gpuCaps, AllowAutoWave: true})
		rL := httptest.NewRequest("POST", "/api/v3/lease", bytes.NewReader(bL))
		rL.Header.Set("Authorization", "Bearer tok")
		wL := httptest.NewRecorder()
		mux.ServeHTTP(wL, rL)
		var outL struct {
			Job            *V3Job           `json:"job"`
			LeaseID        string           `json:"lease_id"`
			Elites         []EliteCandidate `json:"elites"`
			NeighborElites []EliteCandidate `json:"neighbor_elites"`
		}
		_ = json.Unmarshal(wL.Body.Bytes(), &outL)
		if outL.Job == nil {
			t.Fatalf("step %d: expected GPU job", step)
		}
		if step == 0 && (len(outL.Elites) == 0 || len(outL.NeighborElites) == 0) {
			t.Fatalf("expected server baseline donors injected into elites & neighbor_elites, got %d / %d", len(outL.Elites), len(outL.NeighborElites))
		}
		stagesGot = append(stagesGot, outL.Job.Stage)
		now = now.Add(2 * time.Second)
		att := int64(1536)
		if outL.Job.Stage == StageSqueezeRefine {
			att = int64(len(outL.Job.InputItems))
		}
		bR, _ := json.Marshal(V3ReportRequest{
			LeaseID: outL.LeaseID, WorkerID: "hybrid-desk", N: outL.Job.N, Family: outL.Job.Family, Stage: outL.Job.Stage, Complete: true,
			Stats: &ReportStats{Attempts: att, WallSec: 0.2, Throughput: float64(att) / 0.2},
		})
		rR := httptest.NewRequest("POST", "/api/v3/report", bytes.NewReader(bR))
		rR.Header.Set("Authorization", "Bearer tok")
		mux.ServeHTTP(httptest.NewRecorder(), rR)
	}
	if stagesGot[0] != StageSqueezeBroad || stagesGot[1] != StageSqueezeBroad || stagesGot[2] != StageSqueezeRefine {
		t.Fatalf("expected 2:1 broad:refine interleaving on FP32-dominant GPU, got %v", stagesGot)
	}

	// Now simulate a slow 1-item CPU close_certify report (0.5 layouts/s) on the SAME worker_id -> rolling throughput must stay >500/s!
	now = now.Add(1 * time.Second)
	bCPU, _ := json.Marshal(V3ReportRequest{
		WorkerID: "hybrid-desk", N: 405, Family: "motif_step_surgical", Stage: StageCloseCertify, Complete: true,
		Stats: &ReportStats{Attempts: 1, CPUClosed: 1, WallSec: 2.0, Throughput: 0.5},
	})
	rCPU := httptest.NewRequest("POST", "/api/v3/report", bytes.NewReader(bCPU))
	rCPU.Header.Set("Authorization", "Bearer tok")
	mux.ServeHTTP(httptest.NewRecorder(), rCPU)

	recPub2 := httptest.NewRecorder()
	mux.ServeHTTP(recPub2, httptest.NewRequest("GET", "/api/public/stats", nil))
	var pub2 publicStatsPayload
	_ = json.Unmarshal(recPub2.Body.Bytes(), &pub2)
	if len(pub2.Fleet.Workers) == 0 || pub2.Fleet.Workers[0].ThroughputPerSec < 400.0 {
		t.Fatalf("expected rolling worker throughput >400/s despite 0.5/s CPU close report, got %+v", pub2.Fleet.Workers)
	}

	// 4. Verify WAL rotation compacts wal.ndjson and Basin pruning caps per-n basins to MaxBasinsPerN
	s.Lock()
	for i := 0; i < MaxBasinsPerN+300; i++ {
		s.upsertBasinLocked(405, "raw_b_"+itoa(i), BasinRaw, 21.0+float64(i)*1e-4, "", "motif_step_surgical", "w", now)
	}
	basinsCnt := len(s.Basins[405])
	s.Unlock()
	if basinsCnt > MaxBasinsPerN+128 {
		t.Fatalf("expected incremental basin pruning <= %d, got %d", MaxBasinsPerN+128, basinsCnt)
	}
	if err := s.FlushSnapshot(); err != nil {
		t.Fatalf("FlushSnapshot failed: %v", err)
	}
	if st, err := os.Stat(s.walPath()); err == nil && st.Size() > 0 {
		t.Fatalf("expected rotated wal.ndjson to be removed/empty after FlushSnapshot, got size=%d", st.Size())
	}
}

func TestLLMsTxtAndRevocableWorkerOnlyTokensWithWSRevocation(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	s := NewStateWithDir(map[string]string{}, "adminSecretToken999", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, false)
	t.Cleanup(s.Blobs.Close)
	s.Now = func() time.Time { return now }
	defer s.Close()
	mux := s.buildMux()

	doCall := func(method, path, tok, wid string, body any) *httptest.ResponseRecorder {
		var rdr io.Reader
		if body != nil {
			if raw, ok := body.([]byte); ok {
				rdr = bytes.NewReader(raw)
			} else {
				b, _ := json.Marshal(body)
				rdr = bytes.NewReader(b)
			}
		}
		req := httptest.NewRequest(method, path, rdr)
		if tok != "" {
			req.Header.Set("Authorization", "Bearer "+tok)
		}
		if wid != "" {
			req.Header.Set("X-Worker-ID", wid)
		}
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		return w
	}

	// 1. Verify public GET /llms.txt is served without auth, has onboarding steps, and leaks zero secrets
	wLLMs := doCall("GET", "/llms.txt", "", "", nil)
	if wLLMs.Code != http.StatusOK || !strings.HasPrefix(wLLMs.Header().Get("Content-Type"), "text/plain") {
		t.Fatalf("expected 200 text/plain on /llms.txt, got %d (%s)", wLLMs.Code, wLLMs.Header().Get("Content-Type"))
	}
	llmsBody := wLLMs.Body.String()
	for _, mustHave := range []string{
		"https://github.com/koboshchan/familyforge/releases/latest",
		"familyforge-worker-windows-x64-cuda.zip",
		"familyforge-worker-macos-arm64-metal.tar.gz",
		"familyforge-worker-linux-x86_64-cuda.tar.gz",
		"SHA256SUMS.txt",
		"FAMILYFORGE_TOKEN",
		"https://forge.kjt.lol",
	} {
		if !strings.Contains(llmsBody, mustHave) {
			t.Fatalf("/llms.txt missing expected string %q", mustHave)
		}
	}
	if strings.Contains(llmsBody, "adminSecretToken999") {
		t.Fatalf("/llms.txt leaked admin token!")
	}

	// 2. Seed baseline + two blobs (one for leased n=101, one unleased secret blob for n=500)
	csvBase := makeSyntheticMergedCSV1000(map[int]float64{101: 10.625, 102: 10.700, 500: 22.800})
	if w := doCall("POST", "/api/v3/baseline/refresh?sha=abcdef1234567890", "adminSecretToken999", "admin", csvBase); w.Code != 200 {
		t.Fatalf("baseline refresh failed: %d %s", w.Code, w.Body.String())
	}
	wUnleasedBlob := doCall("POST", uploadPath("n=500&dtype=f64", makeRawBlobF64(500, 9.9), false), "adminSecretToken999", "admin", makeRawBlobF64(500, 9.9))
	var unleasedOut struct {
		BlobHash string `json:"blob_hash"`
	}
	_ = json.Unmarshal(wUnleasedBlob.Body.Bytes(), &unleasedOut)
	if unleasedOut.BlobHash == "" {
		t.Fatalf("expected unleased blob hash")
	}

	// Seed two pending jobs on n=101 (one for Alice, one for admin to test cross-token isolation)
	wSeed := doCall("POST", "/api/v3/targets/seed", "adminSecretToken999", "admin", V3SeedRequest{
		Targets: []V3TargetSeedItem{{N: 101, MainL: 10.625, Tier: "k2_plus_1_bump", Priority: 120}},
		Jobs: []V3JobSeedSpec{
			{Stage: StageSqueezeBroad, N: 101, Family: "motif_step_surgical", Seed: 11, BatchSize: 64, Priority: 130, MainL: 10.625},
			{Stage: StageSqueezeBroad, N: 101, Family: "motif_step_surgical", Seed: 22, BatchSize: 64, Priority: 125, MainL: 10.625},
		},
	})
	if wSeed.Code != 200 {
		t.Fatalf("seed failed: %d %s", wSeed.Code, wSeed.Body.String())
	}

	// 3. Mint named per-person worker token for "Alice Friend"
	wMint := doCall("POST", "/api/v3/admin/tokens", "adminSecretToken999", "admin", MintTokenRequest{Name: "Alice Friend"})
	if wMint.Code != http.StatusCreated {
		t.Fatalf("mint token failed: %d %s", wMint.Code, wMint.Body.String())
	}
	var mintResp struct {
		Token       string                `json:"token"`
		TokenRecord WorkerTokenPublicView `json:"token_record"`
	}
	_ = json.Unmarshal(wMint.Body.Bytes(), &mintResp)
	if !strings.HasPrefix(mintResp.Token, "ffw_") || !mintResp.TokenRecord.Active || mintResp.TokenRecord.Role != RoleWorker {
		t.Fatalf("unexpected minted token response: %+v", mintResp)
	}
	aliceTok := mintResp.Token
	aliceID := mintResp.TokenRecord.ID

	// Listing tokens must show public view ONLY (never raw token or token_hash!)
	wList := doCall("GET", "/api/v3/admin/tokens", "adminSecretToken999", "admin", nil)
	if wList.Code != 200 || strings.Contains(wList.Body.String(), aliceTok) || strings.Contains(wList.Body.String(), "token_hash") {
		t.Fatalf("token list leaked raw token or hash: %s", wList.Body.String())
	}

	// Public stats must NOT leak contributor token names, prefixes, or IDs
	wPub := doCall("GET", "/api/public/stats", "", "", nil)
	if strings.Contains(wPub.Body.String(), "Alice Friend") || strings.Contains(wPub.Body.String(), aliceID) || strings.Contains(wPub.Body.String(), mintResp.TokenRecord.TokenPrefix) {
		t.Fatalf("public stats leaked worker token metadata: %s", wPub.Body.String())
	}

	// 4. Worker token succeeds on /api/v3/worker/session (while admin gets role="admin")
	wSessW := doCall("GET", "/api/v3/worker/session", aliceTok, "alice-pc", nil)
	if wSessW.Code != 200 {
		t.Fatalf("worker session failed: %d %s", wSessW.Code, wSessW.Body.String())
	}
	var sessMap map[string]any
	_ = json.Unmarshal(wSessW.Body.Bytes(), &sessMap)
	if sessMap["role"] != RoleWorker || sessMap["principal_name"] != "Alice Friend" {
		t.Fatalf("unexpected worker session payload: %+v", sessMap)
	}
	wSessA := doCall("GET", "/api/v3/worker/session", "adminSecretToken999", "admin", nil)
	var sessAdmin map[string]any
	_ = json.Unmarshal(wSessA.Body.Bytes(), &sessAdmin)
	if wSessA.Code != 200 || sessAdmin["role"] != RoleAdmin {
		t.Fatalf("expected admin role on worker/session, got %d %+v", wSessA.Code, sessAdmin)
	}

	// 5. Worker token gets 403 Forbidden on ALL admin, detail, bulk CSV, elite, SSE, and unleased blob endpoints!
	for _, ep := range []struct{ method, path string }{
		{"GET", "/api/v3/stats"},
		{"GET", "/api/v2/stats"},
		{"GET", "/api/v3/admin/tokens"},
		{"POST", "/api/v3/admin/tokens"},
		{"POST", "/api/v3/admin/tokens/revoke"},
		{"GET", "/api/v3/baseline/merged.csv"},
		{"POST", "/api/v3/baseline/refresh"},
		{"GET", "/api/v3/elites?n=101"},
		{"GET", "/api/v2/elites?n=101"},
		{"GET", "/api/v3/export/final.csv"},
		{"GET", "/api/v2/export/final.csv"},
		{"POST", "/api/v3/targets/seed"},
		{"POST", "/api/v2/jobs/seed"},
		{"GET", "/api/v3/events"},
		{"GET", "/api/v3/blobs/" + unleasedOut.BlobHash},
		{"HEAD", "/api/v3/blobs/" + unleasedOut.BlobHash},
	} {
		rec := doCall(ep.method, ep.path, aliceTok, "alice-pc", nil)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("expected 403 Forbidden for worker-only token on %s %s, got %d: %s", ep.method, ep.path, rec.Code, rec.Body.String())
		}
	}

	// 6. Worker token leases job 1, downloads granted donor blobs, uploads survivor blob, downloads own blob, and reports!
	wLeaseAlice := doCall("POST", "/api/v3/lease", aliceTok, "alice-pc", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:   "alice-pc",
		DeviceType: "RTX_4070",
		Capabilities: &WorkerCapabilities{
			Roles:        []string{StageSqueezeBroad},
			Backend:      "cuda",
			VRAMGB:       12,
			SupportsFP64: true,
		},
	})
	if wLeaseAlice.Code != 200 {
		t.Fatalf("alice lease failed: %d %s", wLeaseAlice.Code, wLeaseAlice.Body.String())
	}
	var aliceLease struct {
		Job            *V3Job           `json:"job"`
		LeaseID        string           `json:"lease_id"`
		BaselineSHA    string           `json:"baseline_sha"`
		Elites         []EliteCandidate `json:"elites"`
		NeighborElites []EliteCandidate `json:"neighbor_elites"`
	}
	_ = json.Unmarshal(wLeaseAlice.Body.Bytes(), &aliceLease)
	if aliceLease.Job == nil || aliceLease.LeaseID == "" || len(aliceLease.Elites) == 0 || len(aliceLease.NeighborElites) == 0 {
		t.Fatalf("expected job + granted donor elites for Alice, got %+v", aliceLease)
	}
	if aliceLease.BaselineSHA != "abcdef12" {
		t.Fatalf("expected truncated 8-char baseline_sha for worker token, got %q", aliceLease.BaselineSHA)
	}

	// Granted donor blob download MUST succeed (200), while unleased n=500 blob MUST STILL be 403!
	grantedDonorHash := aliceLease.Elites[0].BlobHash
	if wDL := doCall("GET", "/api/v3/blobs/"+grantedDonorHash, aliceTok, "alice-pc", nil); wDL.Code != 200 {
		t.Fatalf("expected 200 downloading lease-granted donor blob, got %d", wDL.Code)
	}
	if wDLBad := doCall("GET", "/api/v3/blobs/"+unleasedOut.BlobHash, aliceTok, "alice-pc", nil); wDLBad.Code != http.StatusForbidden {
		t.Fatalf("expected 403 downloading unleased n=500 blob, got %d", wDLBad.Code)
	}

	// Admin leases job 2 -> verify Alice CANNOT heartbeat, release, stream candidates, or report on Admin's lease!
	wLeaseAdmin := doCall("POST", "/api/v3/lease", "adminSecretToken999", "admin-gpu", V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:     "admin-gpu",
		Capabilities: &WorkerCapabilities{Roles: []string{StageSqueezeBroad}, Backend: "cuda", SupportsFP64: true},
	})
	var adminLease struct {
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(wLeaseAdmin.Body.Bytes(), &adminLease)
	if w := doCall("POST", "/api/v3/heartbeat", aliceTok, "admin-gpu", HeartbeatRequest{LeaseID: adminLease.LeaseID, WorkerID: "admin-gpu"}); w.Code != http.StatusForbidden {
		t.Fatalf("expected 403 when worker token heartbeats another principal's lease, got %d", w.Code)
	}
	if w := doCall("POST", "/api/v3/release", aliceTok, "admin-gpu", V3ReleaseRequest{LeaseID: adminLease.LeaseID, WorkerID: "admin-gpu"}); w.Code != http.StatusForbidden {
		t.Fatalf("expected 403 when worker token releases another principal's lease, got %d", w.Code)
	}
	if w := doCall("POST", "/api/v3/report", aliceTok, "admin-gpu", V3ReportRequest{LeaseID: adminLease.LeaseID, WorkerID: "admin-gpu", N: 101, Complete: true}); w.Code != http.StatusForbidden {
		t.Fatalf("expected 403 when worker token reports another principal's lease, got %d", w.Code)
	}

	// Alice uploads survivor blob & reports her own lease
	wAliceBlob := doCall("POST", uploadPath("n=101&dtype=f64", makeRawBlobF64(101, 3.14), false), aliceTok, "alice-pc", makeRawBlobF64(101, 3.14))
	if wAliceBlob.Code != 200 {
		t.Fatalf("alice blob upload failed: %d", wAliceBlob.Code)
	}
	var aliceUp struct {
		BlobHash string `json:"blob_hash"`
	}
	_ = json.Unmarshal(wAliceBlob.Body.Bytes(), &aliceUp)
	if wRep := doCall("POST", "/api/v3/report", aliceTok, "alice-pc", V3ReportRequest{
		LeaseID:  aliceLease.LeaseID,
		WorkerID: "alice-pc",
		N:        101,
		Family:   "motif_step_surgical",
		Stage:    StageSqueezeBroad,
		Complete: true,
		Candidates: []EliteCandidate{
			{L: 10.630, RawL: 10.630, GraphHash: "alice_b1", BlobHash: aliceUp.BlobHash},
		},
		Stats: &ReportStats{Attempts: 512, WallSec: 0.25, Throughput: 2048},
	}); wRep.Code != 200 {
		t.Fatalf("alice report failed: %d %s", wRep.Code, wRep.Body.String())
	}

	// Verify /api/v3/sync for worker token omits top_elites and redacts blob_hash/worker_id/family
	s.Events.Publish(now, "elite_improved", 101, map[string]any{
		"L":          10.620,
		"graph_hash": "g101",
		"blob_hash":  unleasedOut.BlobHash,
		"worker_id":  "secret-admin-worker",
		"family":     "secret_family",
		"closed":     true,
	})
	wSync := doCall("GET", "/api/v3/sync?since=0&wait=0", aliceTok, "alice-pc", nil)
	if wSync.Code != 200 {
		t.Fatalf("alice sync failed: %d", wSync.Code)
	}
	syncStr := wSync.Body.String()
	for _, mustNot := range []string{"top_elites", unleasedOut.BlobHash, "secret-admin-worker", "secret_family"} {
		if strings.Contains(syncStr, mustNot) {
			t.Fatalf("worker /api/v3/sync leaked %q: %s", mustNot, syncStr)
		}
	}

	// 7. Connect Alice via live persistent WebSocket (/api/v3/ws), lease a job, then REVOKE Alice's token ->
	// verify active WebSocket disconnects immediately, leased job is reclaimed to pending, and token gets 401!
	doCall("POST", "/api/v3/targets/seed", "adminSecretToken999", "admin", V3SeedRequest{
		Jobs: []V3JobSeedSpec{{Stage: StageSqueezeBroad, N: 101, Family: "motif_step_surgical", Seed: 33, BatchSize: 64, Priority: 140, MainL: 10.625}},
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http") + "/api/v3/ws"
	hdr := http.Header{}
	hdr.Set("Authorization", "Bearer "+aliceTok)
	hdr.Set("X-Worker-ID", "alice-ws")
	hdr.Set("X-Worker-Build", "17")
	wsConn, _, err := websocket.DefaultDialer.Dial(wsURL, hdr)
	if err != nil {
		t.Fatalf("worker websocket dial failed: %v", err)
	}
	defer wsConn.Close()

	// Lease job over WebSocket
	leasePayload, _ := json.Marshal(V3LeaseRequest{Build: minimumWorkerBuild,
		WorkerID:     "alice-ws",
		Capabilities: &WorkerCapabilities{Roles: []string{StageSqueezeBroad}, Backend: "cuda", SupportsFP64: true},
	})
	headBytes, _ := json.Marshal(workerRequest{ID: 1, Method: "POST", Path: "/api/v3/lease"})
	frame := append(append(headBytes, '\n'), leasePayload...)
	if err := wsConn.WriteMessage(websocket.BinaryMessage, frame); err != nil {
		t.Fatalf("ws write lease failed: %v", err)
	}
	_, replyBytes, err := wsConn.ReadMessage()
	if err != nil {
		t.Fatalf("ws read lease failed: %v", err)
	}
	_, bodyPart, _ := bytes.Cut(replyBytes, []byte{'\n'})
	var wsLease struct {
		Job     *V3Job `json:"job"`
		LeaseID string `json:"lease_id"`
	}
	_ = json.Unmarshal(bodyPart, &wsLease)
	if wsLease.Job == nil || wsLease.LeaseID == "" {
		t.Fatalf("expected ws lease job, got %s", string(bodyPart))
	}

	// Revoke Alice's token via Admin API!
	wRev := doCall("POST", "/api/v3/admin/tokens/revoke", "adminSecretToken999", "admin", RevokeTokenRequest{ID: aliceID})
	if wRev.Code != 200 {
		t.Fatalf("revoke failed: %d %s", wRev.Code, wRev.Body.String())
	}
	var revResp struct {
		ReleasedLeases    int `json:"released_leases"`
		DisconnectedConns int `json:"disconnected_conns"`
	}
	_ = json.Unmarshal(wRev.Body.Bytes(), &revResp)
	if revResp.ReleasedLeases != 1 || revResp.DisconnectedConns != 1 {
		t.Fatalf("expected 1 released lease and 1 disconnected WS on revoke, got %+v", revResp)
	}

	// Verify active WebSocket connection sees immediate close/error
	_ = wsConn.SetReadDeadline(time.Now().Add(2 * time.Second))
	if _, _, err := wsConn.ReadMessage(); err == nil {
		t.Fatalf("expected revoked WebSocket connection to close immediately")
	}

	// Verify job was returned to pending and revoked token now gets 401 Unauthorized everywhere
	s.Lock()
	requeuedJob := s.V3Jobs[wsLease.Job.ID]
	s.Unlock()
	if requeuedJob == nil || requeuedJob.Status != "pending" || requeuedJob.TokenID != "" {
		t.Fatalf("expected revoked token's job returned to pending, got %+v", requeuedJob)
	}
	if wAfter := doCall("GET", "/api/v3/worker/session", aliceTok, "alice-ws", nil); wAfter.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 Unauthorized after revocation, got %d", wAfter.Code)
	}

	// 8. Verify snapshot + reload preserves WorkerTokens (including revoked state and stats)
	if err := s.FlushSnapshot(); err != nil {
		t.Fatalf("FlushSnapshot failed: %v", err)
	}
	s2 := NewStateWithDir(map[string]string{}, "adminSecretToken999", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, false)
	t.Cleanup(s2.Blobs.Close)
	defer s2.Close()
	recReload := s2.WorkerTokens[aliceID]
	if recReload == nil || recReload.RevokedAt == "" || recReload.JobsCompleted != 1 || recReload.TotalLayouts != 512 {
		t.Fatalf("expected reloaded WorkerTokenRecord with revoked state and stats, got %+v", recReload)
	}
}

func TestV3StreamWinAttributionBanditTieDiscountAndCloseMargin(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 20, 12, 0, 0, 0, time.UTC)
	s := NewStateWithDir(map[string]string{}, "adminTok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, true)
	t.Cleanup(s.Blobs.Close)
	defer s.Close()
	s.Now = func() time.Time { return now }
	mux := s.buildMux()

	doJSON := func(method, path, wid string, body any) *httptest.ResponseRecorder {
		var rdr io.Reader
		if body != nil {
			b, _ := json.Marshal(body)
			rdr = bytes.NewReader(b)
		}
		req := httptest.NewRequest(method, path, rdr)
		req.Header.Set("Authorization", "Bearer adminTok")
		if wid != "" {
			req.Header.Set("X-Worker-ID", wid)
		}
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		return w
	}

	// Seed target n=590 with main_L=24.780
	tr := true
	w := doJSON("POST", "/api/v3/targets/seed", "admin", V3SeedRequest{
		Targets: []V3TargetSeedItem{
			{N: 590, MainL: 24.780, Tier: "within_shell_spike", Priority: 130.0, Families: []string{"soft_triple_konig", "motif_step_surgical"}},
		},
		EnableAutoWave: &tr,
	})
	if w.Code != 200 {
		t.Fatalf("seed failed: %d %s", w.Code, w.Body.String())
	}

	// 1. Verify bandit discounts exact-tie clones vs strict improvements
	s.Lock()
	armTie := s.updateBanditLocked(590, "motif_step_surgical", 24.780, 1.0, 1, 1, 0)
	armWin := s.updateBanditLocked(590, "soft_triple_konig", 24.778, 1.0, 1, 1, 1)
	tieReward := armTie.RewardSum
	winReward := armWin.RewardSum
	// Verify close margin tightens as queue depth grows, while <= +1.5mm always passes
	mLow := s.closeMarginForNLocked(590, 24.780, 4)
	mHigh := s.closeMarginForNLocked(590, 24.780, 60)
	alwaysAdmit := s.isCloseCandidateCompetitiveLocked(590, 24.781, 60)
	s.Unlock()

	if !(winReward > tieReward*5.0) {
		t.Fatalf("expected strict win reward (%.3f) >> exact-tie reward (%.3f)", winReward, tieReward)
	}
	if !(mHigh < mLow*0.5) {
		t.Fatalf("expected saturated close margin (%.5f) << idle margin (%.5f)", mHigh, mLow)
	}
	if !alwaysAdmit {
		t.Fatalf("expected +1mm near-miss to always be admitted regardless of close queue depth")
	}

	// 2. Verify stream_candidates immediately credits OpStats & Bandit when recording a certified win
	rawBlob := makeRawBlobF64(590, 0.5)
	reqUp := httptest.NewRequest("POST", uploadPath("n=590&dtype=f64", rawBlob, false), bytes.NewReader(rawBlob))
	reqUp.Header.Set("Authorization", "Bearer adminTok")
	wUp := httptest.NewRecorder()
	mux.ServeHTTP(wUp, reqUp)
	if wUp.Code != 200 {
		t.Fatalf("blob upload failed: %d", wUp.Code)
	}
	var upOut struct {
		BlobHash string `json:"blob_hash"`
	}
	_ = json.Unmarshal(wUp.Body.Bytes(), &upOut)

	wStream := doJSON("POST", "/api/v3/candidates", "worker-1", V3StreamCandidatesRequest{
		WorkerID: "worker-1",
		N:        590,
		Family:   "soft_triple_konig",
		Stage:    StageCloseCertify,
		Candidates: []EliteCandidate{{
			N:                590,
			L:                24.777,
			RawL:             24.779,
			Family:           "soft_triple_konig",
			GraphHash:        "win_hash_590",
			BlobHash:         upOut.BlobHash,
			Closed:           true,
			BeatsMain:        true,
			DeltaMM:          3.0,
			CertifiedLiteral: "24.77700000000000000000000000000000000000000000000000",
			CertifiedPandas:  "24.77700000000000000000000000000000000000000000000000",
			CSVText:          "id,x,y,deg\n590_0,s0.0,s0.0,s0.0\n",
		}},
	})
	if wStream.Code != 200 {
		t.Fatalf("stream_candidates failed: %d %s", wStream.Code, wStream.Body.String())
	}

	s.Lock()
	opSt := s.V2.OpStats["soft_triple_konig"]
	bArm := s.Bandit["within_shell_spike:soft_triple_konig"]
	s.Unlock()
	if opSt == nil || opSt.CertifiedWins != 1 || opSt.BestDeltaMM < 2.99 {
		t.Fatalf("expected stream_candidates to credit OpStats certified win, got %+v", opSt)
	}
	if bArm == nil || bArm.Wins != 2 { // 1 from manual updateBanditLocked + 1 from stream_candidates
		t.Fatalf("expected stream_candidates to credit Bandit arm wins, got %+v", bArm)
	}
}

func TestRankAnomalyTargetsWithStructurePrioritizesFrustratedDefectPackings(t *testing.T) {
	sides := make(map[int]float64, 1000)
	tiltFrac := make(map[int]float64, 1000)
	angleModes := make(map[int]int, 1000)
	for n := 1; n <= 1000; n++ {
		k := math.Ceil(math.Sqrt(float64(n)))
		km := k - 1
		if int(k)*int(k) == n {
			sides[n] = k
		} else {
			s := float64(n - int(km)*int(km))
			sides[n] = km + 0.15 + 0.80*(s/(2.0*km))
		}
		tiltFrac[n] = 0.01
		angleModes[n] = 1
	}
	// Create two identical 1D-curve anomalies: one rigid low-n crystal (n=151), one frustrated high-n defect packing (n=590)
	sides[151] += 0.008
	sides[590] += 0.008
	tiltFrac[590] = 0.30
	angleModes[590] = 12
	// Also test a smooth-curve high-defect packing (n=873) that has <1.5mm 1D anomaly but rich multi-angle slack
	tiltFrac[873] = 0.38
	angleModes[873] = 10

	rankedAll := RankAnomalyTargetsWithStructure(sides, tiltFrac, angleModes, nil, 1000)
	rankAll := map[int]int{}
	for idx, tm := range rankedAll {
		rankAll[tm.N] = idx + 1
	}
	r590, ok590 := rankAll[590]
	r151, ok151 := rankAll[151]
	if !ok590 || !ok151 || !(r590 < r151) {
		t.Fatalf("expected frustrated high-n target 590 (rank=%d, ok=%v) to outrank rigid crystal 151 (rank=%d, ok=%v)", r590, ok590, r151, ok151)
	}
	ranked240 := RankAnomalyTargetsWithStructure(sides, tiltFrac, angleModes, nil, 240)
	in240 := map[int]bool{}
	for _, tm := range ranked240 {
		in240[tm.N] = true
	}
	if !in240[590] || !in240[873] {
		t.Fatalf("expected both n=590 (in240=%v) and smooth-curve high-defect n=873 (in240=%v) in top 240 targets", in240[590], in240[873])
	}
}
