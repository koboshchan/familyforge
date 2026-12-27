package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

func TestCPUWorkerBundles(t *testing.T) {
	s := pipelineState(t)
	testGPUWorker(s)
	const n = 39
	parent := makeRawBlobF64(n, 1)
	parentHash, err := s.Blobs.Put(parent)
	if err != nil {
		t.Fatal(err)
	}
	s.BaselineBlobs[n], s.BaselineMainL[n] = parentHash, 7
	for _, id := range []string{"first", "second"} {
		s.V3Jobs[id] = &V3Job{ID: id, Stage: StageFamilySearch, Status: "pending", N: n, MainL: 7}
		s.V3JobOrder = append(s.V3JobOrder, id)
	}
	ctx := context.WithValue(context.Background(), sessionKey{}, &workerSession{build: minimumWorkerBuild})
	handshake := httptest.NewRequest("GET", "/api/v3/ws", nil)
	handshake.Header.Set("Authorization", "Bearer offline")
	handshake.Header.Set("X-Worker-ID", "cpu")
	mux := http.NewServeMux()
	mux.HandleFunc("/api/v3/lease", s.handleV3Lease)
	mux.HandleFunc("/api/v3/cpu-report", s.handleV3Report)
	mux.HandleFunc("/api/v3/gpu-report", s.handleV3Report)
	call := func(path string, body []byte, want int) []byte {
		t.Helper()
		out := serveWorkerCall(ctx, mux, handshake, workerRequest{1, "POST", "/api/v3/" + path}, body)
		if out.status != want {
			t.Fatalf("%s status %d, want %d: %.150s", path, out.status, want, out.Bytes())
		}
		return out.Bytes()
	}
	lease := func(want []byte) string {
		t.Helper()
		payload, _ := json.Marshal(V3LeaseRequest{Build: minimumWorkerBuild, WorkerID: "cpu", CPUBundle: true,
			Capabilities: &WorkerCapabilities{Backend: "cpu", Roles: []string{StageFamilySearch}}})
		meta, pack, _ := bytes.Cut(call("lease", payload, 200), []byte{'\n'})
		var resp struct {
			LeaseID string `json:"lease_id"`
			Bundle  bool   `json:"cpu_bundle"`
			Indices []int  `json:"parent_indices"`
		}
		if json.Unmarshal(meta, &resp) != nil || !resp.Bundle || resp.LeaseID == "" || !bytes.Equal(pack, want) ||
			(len(want) != 0 && (len(resp.Indices) != 1 || resp.Indices[0] != 0)) {
			t.Fatalf("bad parent lease: %s (%d bytes)", meta, len(pack))
		}
		return resp.LeaseID
	}
	first := lease(parent)
	lease(nil) // already offered on this socket
	seeds, direct := makeRawBlobF32Batch(64, n), makeRawBlobF64(n, 2)
	seedHash, directHash := fmt.Sprintf("%x", sha256.Sum256(seeds)), fmt.Sprintf("%x", sha256.Sum256(direct))
	req := V3ReportRequest{LeaseID: first, WorkerID: "cpu", Complete: true, N: n, Stage: StageFamilySearch,
		SeedCount: 64, SeedBlobHash: seedHash, Candidates: []EliteCandidate{{L: 7.01, BlobHash: directHash, Closed: true}}}
	body := func() []byte {
		meta, _ := json.Marshal(req)
		return append(append(append(meta, '\n'), seeds...), direct...)
	}
	call("gpu-report", body(), 400)
	req.SeedCount = 65
	call("cpu-report", body(), 400)
	req.SeedCount = 64
	req.WorkerID = "wrong"
	call("cpu-report", body(), 403)
	req.WorkerID = "cpu"
	for _, pos := range []int{len(body()) - 1, len(body()) - len(direct) - 1} {
		bad := body()
		bad[pos] ^= 1
		call("cpu-report", bad, 400)
	}
	if s.Blobs.Has(seedHash) || s.Blobs.Has(directHash) {
		t.Fatal("invalid batch persisted")
	}
	call("cpu-report", body(), 200)
	call("cpu-report", body(), 403)
	s.Lock()
	defer s.Unlock()
	if s.blobUploads["cpu"] != 2 || !s.Blobs.Has(directHash) || !s.Blobs.Has(seedHash) {
		t.Fatal("missing seed pack or direct layout")
	}
	for _, j := range s.V3Jobs {
		if j.Stage == StageSqueezeBroad && j.SeedBlobHash == seedHash && j.SeedCount == 64 {
			return
		}
	}
	t.Fatal("missing GPU handoff")
}

// Run a normal close, a strict win and two family searches through the real
// worker. A zero time budget keeps the input grid deterministic.
func TestNativeCPUTransport(t *testing.T) {
	bin := os.Getenv("FF_TEST_CPU_WORKER")
	if bin == "" {
		t.Skip("set FF_TEST_CPU_WORKER to a versioned native CLI")
	}
	bin, err := filepath.Abs(bin)
	if err != nil {
		t.Fatal(err)
	}
	s := pipelineState(t)
	testGPUWorker(s)
	for _, n := range []int{26, 27} {
		var buf bytes.Buffer
		for i := 0; i < n; i++ {
			binary.Write(&buf, binary.LittleEndian, [3]float64{float64(i%6) - 2.5, float64(i/6) - 2.5, 0})
		}
		hash, err := s.Blobs.Put(buf.Bytes())
		if err != nil {
			t.Fatal(err)
		}
		main := 6.0
		if n == 27 {
			main = 6.01
		}
		s.BaselineMainL[n], s.BaselineBlobs[n] = main, hash
		s.enqueueCloseCertifyLocked(n, main, []CandidateItem{{BlobHash: hash, GraphHash: fmt.Sprint(n), L: 6}}, time.Now())
	}
	for _, id := range []string{"family-a", "family-b"} {
		s.V3Jobs[id] = &V3Job{ID: id, Stage: StageFamilySearch, N: 26, MainL: 6, BatchSize: 8, Family: "motif_step_surgical", Status: "pending"}
		s.V3JobOrder = append(s.V3JobOrder, id)
	}
	srv := httptest.NewServer(s.buildMux())
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "--server-url", srv.URL, "--worker-id", "cpu-test", "--device", "cpu", "--role", "cpu",
		"--cpu-workers", "1", "--cpu-close-budget", "0", "--checkpoint-dir", t.TempDir(), "--max-jobs", "4", "--no-auto-wave", "--no-seed-targets")
	cmd.Dir = t.TempDir()
	cmd.Env = append(os.Environ(), "FAMILYFORGE_TOKEN=offline")
	out, err := cmd.CombinedOutput()
	t.Logf("%s", out)
	if err != nil {
		t.Fatal(err)
	}
	s.Lock()
	defer s.Unlock()
	if s.WorkerTokens["gpu"].JobsCompleted != 4 || s.blobUploads["cpu-test"] != 4 ||
		s.V2.CertifiedWins[27].CSVText == "" || s.V2.CertifiedWins[26].CSVText != "" {
		t.Fatalf("unexpected CPU completions, uploads or wins: %d %v %d", s.WorkerTokens["gpu"].JobsCompleted, s.blobUploads, len(s.V2.CertifiedWins))
	}
}
