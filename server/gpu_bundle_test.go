package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func testGPUWorker(s *State) {
	s.WorkerTokens["gpu"] = &WorkerTokenRecord{ID: "gpu", Name: "gpu", TokenHash: sha256HexString("offline")}
}

func TestWorkerJSONGzipNegotiation(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/api/v3/ws", nil)
	data := strings.Repeat("sample", 1024)
	reply := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, data)
	})
	call := workerRequest{1, "GET", "/api/v3/sync"}
	legacy := serveWorkerCall(context.Background(), reply, req, call, nil)
	req.Header.Set("X-Worker-Gzip", "1")
	modern := serveWorkerCall(context.Background(), reply, req, call, nil)
	decoded, err := MaybeGunzip(modern.Bytes())
	if err != nil || legacy.header.Get("Content-Encoding") != "" || modern.header.Get("Content-Encoding") != "gzip" ||
		!bytes.Equal(decoded, legacy.Bytes()) || modern.Len() >= legacy.Len() {
		t.Fatal("worker gzip negotiation failed")
	}
}

func TestGPUReportBundle(t *testing.T) {
	s := pipelineState(t)
	testGPUWorker(s)
	s.WorkerTokens["other"] = &WorkerTokenRecord{ID: "other", Name: "other", TokenHash: sha256HexString("different")}
	const n = 39
	seed := makeRawBlobF32Batch(16, n)
	seedHash, err := s.Blobs.Put(seed)
	if err != nil {
		t.Fatal(err)
	}
	j := &V3Job{ID: "b", Stage: StageSqueezeBroad, Status: "pending", N: n, MainL: 7, SeedBlobHash: seedHash}
	s.V3Jobs[j.ID] = j
	s.V3JobOrder = []string{j.ID}
	server := httptest.NewServer(s.buildMux())
	defer server.Close()
	connect := func(token string) *websocket.Conn {
		headers := http.Header{}
		headers.Set("Authorization", "Bearer "+token)
		headers.Set("X-Worker-ID", "device")
		headers.Set("X-Worker-Gzip", "1")
		headers.Set("X-Worker-Build", fmt.Sprint(minimumWorkerBuild))
		c, _, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(server.URL, "http")+"/api/v3/ws", headers)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	c := connect("offline")
	defer c.Close()
	other := connect("different")
	defer other.Close()
	var id int64
	call := func(conn *websocket.Conn, path string, body []byte, status int) []byte {
		t.Helper()
		id++
		meta, _ := json.Marshal(workerRequest{id, "POST", path})
		if err := conn.WriteMessage(websocket.BinaryMessage, append(append(meta, '\n'), body...)); err != nil {
			t.Fatal(err)
		}
		conn.SetReadDeadline(time.Now().Add(5 * time.Second))
		_, msg, err := conn.ReadMessage()
		if err != nil {
			t.Fatal(err)
		}
		line, reply, ok := bytes.Cut(msg, []byte{'\n'})
		var h workerReply
		if !ok || json.Unmarshal(line, &h) != nil || h.ID != id || h.Status != status {
			t.Fatalf("%s: %s %.100s", path, line, reply)
		}
		if h.Gzip {
			reply, err = MaybeGunzip(reply)
			if err != nil {
				t.Fatal(err)
			}
		}
		return reply
	}
	lease, _ := json.Marshal(V3LeaseRequest{WorkerID: "device", Build: minimumWorkerBuild, GPUBundle: true, Capabilities: &WorkerCapabilities{Backend: "cuda"}})
	line, got, _ := bytes.Cut(call(c, "/api/v3/lease", lease, 200), []byte{'\n'})
	var granted struct {
		LeaseID string `json:"lease_id"`
		Bundle  bool   `json:"gpu_bundle"`
	}
	if json.Unmarshal(line, &granted) != nil || granted.LeaseID == "" || !granted.Bundle || !bytes.Equal(got, seed) {
		t.Fatal("missing lease inputs")
	}
	req := V3ReportRequest{LeaseID: granted.LeaseID, WorkerID: "device", Complete: true, N: n, Stage: StageSqueezeBroad}
	var data []byte
	for i := 0; i < 3; i++ {
		raw := makeRawBlobF64(n, float64(i+1))
		req.Candidates = append(req.Candidates, EliteCandidate{L: 6.99, GraphHash: fmt.Sprint(i), BlobHash: fmt.Sprintf("%x", sha256.Sum256(raw))})
		data = append(data, raw...)
	}
	meta, _ := json.Marshal(req)
	body := append(append(meta, '\n'), data...)
	const path = "/api/v3/gpu-report"
	call(other, path, body, 403)
	oversize, err := GzipBytes(make([]byte, (1<<20)+1))
	if err != nil {
		t.Fatal(err)
	}
	call(c, path, oversize, 400)
	call(c, path, body[:len(body)-1], 400)
	body[len(body)-1] ^= 1
	call(c, path, body, 400)
	body[len(body)-1] ^= 1
	if s.Blobs.Has(req.Candidates[0].BlobHash) {
		t.Fatal("rejected batch left partial writes")
	}
	gz, err := GzipBytes(body)
	if err != nil {
		t.Fatal(err)
	}
	call(c, path, gz, 200)
	call(c, path, body, 403)
	s.Lock()
	defer s.Unlock()
	if j.Status != "completed" || s.blobUploads["device"] != 3 || len(s.RefineBuffer[n]) != 3 {
		t.Fatal("incorrect report accounting")
	}
	for i, cand := range req.Candidates {
		got, err := s.Blobs.Get(cand.BlobHash)
		if err != nil || !bytes.Equal(got, data[i*n*24:(i+1)*n*24]) {
			t.Fatal("incorrect survivor contents")
		}
	}
	items := []CandidateItem{{BlobHash: req.Candidates[2].BlobHash}, {BlobHash: req.Candidates[0].BlobHash}}
	pack := s.leaseInputs(V3Job{Stage: StageSqueezeRefine, N: n, InputItems: items})
	if !bytes.Equal(pack, append(bytes.Clone(data[2*n*24:]), data[:n*24]...)) {
		t.Fatal("refine order changed")
	}
	items[1].BlobHash = strings.Repeat("a", 64)
	if s.leaseInputs(V3Job{Stage: StageSqueezeRefine, N: n, InputItems: items}) != nil {
		t.Fatal("missing layout left a partial input bundle")
	}
}

// Optional end-to-end test against a real CUDA or Metal worker on loopback.
func TestNativeGPUTransport(t *testing.T) {
	binaryPath := os.Getenv("FF_TEST_GPU_WORKER")
	if binaryPath == "" {
		t.Skip("set FF_TEST_GPU_WORKER to a versioned native GPU worker")
	}
	binaryPath, err := filepath.Abs(binaryPath)
	if err != nil {
		t.Fatal(err)
	}
	s := pipelineState(t)
	testGPUWorker(s)
	const n = 147
	// Distinct layouts keep the compressed replies larger than one socket read.
	rng := rand.New(rand.NewSource(1029))
	layout := func(f32 bool) []byte {
		var buf bytes.Buffer
		for i := 0; i < n; i++ {
			for _, v := range []float64{float64(i%13) - 6, float64(i/13) - 6, 0} {
				v += (rng.Float64() - 0.5) * 0.002
				if f32 {
					binary.Write(&buf, binary.LittleEndian, float32(v))
				} else {
					binary.Write(&buf, binary.LittleEndian, v)
				}
			}
		}
		return buf.Bytes()
	}
	var seeds []byte
	for i := 0; i < 64; i++ {
		seeds = append(seeds, layout(true)...)
	}
	hash, err := s.Blobs.Put(seeds)
	if err != nil {
		t.Fatal(err)
	}
	j := &V3Job{ID: "b", Stage: StageSqueezeBroad, Status: "pending", N: n, MainL: 13, Family: "mixed_all", SeedBlobHash: hash, SeedCount: 64, BatchSize: 128}
	s.V3Jobs[j.ID] = j
	s.V3JobOrder = []string{j.ID}
	for i := 0; i < 24; i++ {
		h, err := s.Blobs.Put(layout(false))
		if err != nil {
			t.Fatal(err)
		}
		s.RefineBuffer[n] = append(s.RefineBuffer[n], CandidateItem{BlobHash: h, L: 13, Family: "mixed_all", Enqueued: time.Now().Unix() - 60})
	}
	s.BaselineMainL[n] = 13
	srv := httptest.NewServer(s.buildMux())
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, binaryPath, "--server-url", srv.URL, "--worker-id", "gpu-test", "--role", "gpu", "--cpu-workers", "0", "--checkpoint-dir", t.TempDir(), "--max-jobs", "2", "--no-auto-wave", "--no-seed-targets")
	cmd.Dir = t.TempDir()
	cmd.Env = append(os.Environ(), "FAMILYFORGE_TOKEN=offline")
	out, err := cmd.CombinedOutput()
	t.Logf("%s", out)
	if err != nil {
		t.Fatal(err)
	}
	s.Lock()
	defer s.Unlock()
	if j.Status != "completed" || s.pipeline.RefineGrants != 1 || s.blobUploads["gpu-test"] < 2 {
		t.Fatalf("expected both stages to finish, got %s, %d, %v", j.Status, s.pipeline.RefineGrants, s.blobUploads)
	}
	for _, job := range s.V3Jobs {
		if job.Stage == StageSqueezeRefine && job.Status != "completed" {
			t.Fatal("incomplete refine job")
		}
	}
}
