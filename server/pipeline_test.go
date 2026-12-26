package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func pipelineState(t *testing.T) *State {
	dir := t.TempDir()
	s := NewStateWithDir(nil, "shared", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 600, false)
	t.Cleanup(s.Blobs.Close)
	t.Cleanup(s.Close)
	return s
}

func enqueueTestClose(s *State, id string) {
	j := &V3Job{ID: id, Stage: StageCloseCertify, N: 700, Status: "pending"}
	s.V3Jobs[id] = j
	s.V3JobOrder = append(s.V3JobOrder, id)
	s.appendWalBatchLocked(walRecord{Op: "v3_job_upsert", V3Job: j})
}

func waitPipeline(t *testing.T, s *State, done func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		s.Lock()
		ok := done()
		s.Unlock()
		if ok {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("pipeline timeout")
}

func TestEphemeralSocketReclaimAndRenew(t *testing.T) {
	s := pipelineState(t)
	now := time.Now().UTC()
	s.Now = func() time.Time { return now }
	enqueueTestClose(s, "a")
	enqueueTestClose(s, "b")
	srv := httptest.NewServer(s.buildMux())
	defer srv.Close()
	dial := func(build string) *websocket.Conn {
		h := http.Header{}
		h.Set("Authorization", "Bearer shared")
		h.Set("X-Worker-ID", "gift-vm-1")
		if build != "" {
			h.Set("X-Worker-Build", build)
		}
		c, _, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(srv.URL, "http")+"/api/v3/ws", h)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	call := func(c *websocket.Conn, path string, payload any) map[string]any {
		t.Helper()
		header, _ := json.Marshal(workerRequest{1, "POST", "/api/v3/" + path})
		data, _ := json.Marshal(payload)
		if err := c.WriteMessage(websocket.BinaryMessage, append(append(header, '\n'), data...)); err != nil {
			t.Fatal(err)
		}
		c.SetReadDeadline(time.Now().Add(3 * time.Second))
		_, data, err := c.ReadMessage()
		line, body, _ := bytes.Cut(data, []byte{'\n'})
		var reply workerReply
		if err != nil || json.Unmarshal(line, &reply) != nil || reply.Status != 200 {
			t.Fatalf("ws %v %s", err, data)
		}
		if reply.Gzip {
			body, _ = MaybeGunzip(body)
		}
		var result map[string]any
		if err := json.Unmarshal(body, &result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	a, b := dial("17"), dial("18")
	defer a.Close()
	defer b.Close()
	req := V3LeaseRequest{Build: minimumWorkerBuild, WorkerID: "gift-vm-1", LeaseTTLSec: 600, Capabilities: &WorkerCapabilities{Backend: "cpu", Roles: []string{StageCloseCertify}, Ephemeral: true}}
	for _, build := range []string{"", "16", "invalid"} {
		old := dial(build)
		resp := call(old, "lease", req)
		if resp["job"] != nil || resp["update_required"] != true || resp["minimum_build"] != float64(minimumWorkerBuild) {
			t.Fatalf("obsolete handshake granted work: %+v", resp)
		}
		old.Close()
	}
	oldReq := req
	oldReq.Build = 16
	if resp := call(a, "lease", oldReq); resp["job"] != nil || resp["update_required"] != true {
		t.Fatalf("obsolete request granted work: %+v", resp)
	}
	x := call(a, "lease", req)
	req.Capabilities.Ephemeral = false
	y := call(b, "lease", req)
	if x["lease_ttl_sec"] != float64(ephemeralTTL) || y["lease_ttl_sec"] != float64(600) {
		t.Fatalf("ttl %v %v", x, y)
	}
	s.Lock()
	now = now.Add(20 * time.Second)
	s.Unlock()
	call(a, "heartbeat", HeartbeatRequest{LeaseID: x["lease_id"].(string), WorkerID: req.WorkerID, ExtendSec: 600})
	s.Lock()
	expiry := s.findLeasedV3JobLocked(x["lease_id"].(string)).ExpiresAt
	s.Unlock()
	if !expiry.Equal(now.Add(ephemeralTTL * time.Second)) {
		t.Fatalf("renewal %v", expiry)
	}
	a.Close()
	waitPipeline(t, s, func() bool { return s.pipeline.DisconnectRequeues == 1 })
	s.Lock()
	isolated := s.findLeasedV3JobLocked(x["lease_id"].(string)) == nil && s.findLeasedV3JobLocked(y["lease_id"].(string)) != nil && workerOnline(s.V2.Workers[req.WorkerID], now)
	s.Unlock()
	if !isolated {
		t.Fatal("session isolation failed")
	}
	b.Close()
	waitPipeline(t, s, func() bool {
		return s.pipeline.DisconnectRequeues == 2 && !workerOnline(s.V2.Workers[req.WorkerID], now)
	})
}

func TestCloseWaitRotationAndIdleWAL(t *testing.T) {
	s := pipelineState(t)
	mux := s.buildMux()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	request := func(id string, wait int) *httptest.ResponseRecorder {
		body, _ := json.Marshal(V3LeaseRequest{Build: minimumWorkerBuild, WorkerID: id, WaitMS: wait, Capabilities: &WorkerCapabilities{Backend: "cpu", Roles: []string{StageCloseCertify}}})
		r := httptest.NewRequest("POST", "/api/v3/lease", bytes.NewReader(body)).WithContext(ctx)
		r.Header.Set("Authorization", "Bearer shared")
		r.Header.Set("X-Worker-ID", id)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, r)
		return w
	}
	seq := s.WalSeq
	for i := 0; i < 20; i++ {
		if w := request("idle", 1); w.Code != 200 {
			t.Fatal(w.Code)
		}
	}
	if s.WalSeq != seq || s.pipeline.Empty != 20 {
		t.Fatalf("empty polls wrote WAL or bad counters %+v", s.pipeline)
	}
	done := make(chan string, 4)
	for i, id := range []string{"wide", "wide", "small", "cancel"} {
		go func(id string) {
			w := request(id, 5000)
			if w.Code != 200 {
				done <- "error"
				return
			}
			done <- id
		}(id)
		waitPipeline(t, s, func() bool { return len(s.waiters) == i+1 })
	}
	for i, want := range []string{"wide", "small", "cancel"} {
		s.Lock()
		enqueueTestClose(s, fmt.Sprint(i))
		s.Unlock()
		select {
		case got := <-done:
			if got != want {
				t.Fatalf("want %s got %s", want, got)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("no wakeup")
		}
	}
	cancel()
	<-done
	s.Lock()
	defer s.Unlock()
	if len(s.waiters)+len(s.reserved) != 0 || s.pipeline.Granted != 3 {
		t.Fatalf("leaked reservation or grant %+v", s.pipeline)
	}
}

func TestFleetCloseBurst(t *testing.T) {
	s := pipelineState(t)
	for i := 0; i < 72; i++ {
		for k := 0; k < 8; k++ {
			s.waiters = append(s.waiters, &closeWaiter{worker: fmt.Sprint(i), hi: 1000, ready: make(chan struct{})})
		}
	}
	for i := 0; i < 72; i++ {
		enqueueTestClose(s, fmt.Sprint(i))
	}
	got := map[string]int{}
	for _, w := range s.reserved {
		got[w.worker]++
	}
	if len(got) != 72 {
		t.Fatalf("first burst reached %d/72 workers", len(got))
	}
}

func TestRefineDeadlineAndProfiles(t *testing.T) {
	s := pipelineState(t)
	now := time.Now()
	mixed := normalizeCapabilities(&WorkerCapabilities{Backend: "cuda", DeviceName: "RTX 5090", FP64TFLOPS: 34, FP32TFLOPS: 67, SupportsFP64: true}, "")
	if mixed.FP64TFLOPS != 67.0/64 {
		t.Fatal(mixed)
	}
	fast := normalizeCapabilities(nil, "H100")
	s.V2.Workers["gpu"] = &WorkerInfo{Capabilities: &fast, LastSeen: now}
	s.RefineBuffer[700] = []CandidateItem{{Enqueued: now.Unix() - 10}}
	take := func(at time.Time) *V3Job {
		j, _ := s.leaseV3JobLocked("mixed", "", mixed, nil, 600, false, at)
		return j
	}
	if j := take(now); j != nil {
		t.Fatal("dedicated GPU lost first refusal")
	}
	for i := 0; i < 32; i++ {
		s.RefineBuffer[701] = append(s.RefineBuffer[701], CandidateItem{Enqueued: now.Unix() - 9})
	}
	if j := take(now.Add(4 * time.Second)); j == nil || j.Stage != StageSqueezeRefine || j.N != 700 {
		t.Fatalf("oldest overdue group lost: %+v", j)
	}
	if s.pipeline.RefineWait.Samples != 1 {
		t.Fatal("missing queue age")
	}
	delete(s.V2.Workers, "gpu")
	if j := take(now); j == nil || j.N != 701 {
		t.Fatal("8s deadline missed")
	}
	s.pipeline.record(&ReportStats{Pipeline: &clientTiming{Solver: 20, Report: -1, Download: 10}})
	if s.pipeline.Solver.TotalMS != 20 || s.pipeline.Report.Samples != 0 || s.pipeline.Download.TotalMS != 10 {
		t.Fatal("bad timings")
	}
}

func TestOverdueRefineUnderBroadBackpressure(t *testing.T) {
	s := pipelineState(t)
	s.PoolGap = 1
	now := time.Now()
	caps := normalizeCapabilities(&WorkerCapabilities{
		SplitPool: true, Backend: "cuda", SupportsFP64: true, FP64TFLOPS: 0.5,
		PreferredBatch: map[string]int{StageSqueezeRefine: 1},
	}, "")
	enqueueTestClose(s, "a")
	enqueueTestClose(s, "b")
	s.RefineBuffer[700] = []CandidateItem{
		{Enqueued: now.Unix(), L: 1},
		{Enqueued: now.Unix() - 8, L: 2},
	}
	j, _ := s.leaseV3JobLocked("gpu", "", caps, nil, 600, true, now)
	if j == nil || j.Stage != StageSqueezeRefine || len(j.InputItems) != 1 || j.InputItems[0].L != 2 {
		t.Fatalf("overdue layout blocked by broad throttle: %+v", j)
	}
	if j, _ := s.leaseV3JobLocked("gpu", "", caps, nil, 600, true, now); j != nil {
		t.Fatal("fresh work bypassed pressure control")
	}
}

func TestExpiredShortLeaseWithoutDisconnect(t *testing.T) {
	s := pipelineState(t)
	now := time.Now()
	s.Now = func() time.Time { return now }
	enqueueTestClose(s, "a")
	body, _ := json.Marshal(V3LeaseRequest{Build: minimumWorkerBuild, WorkerID: "custom", LeaseTTLSec: 900, Capabilities: &WorkerCapabilities{Backend: "cpu", Ephemeral: true}})
	r := httptest.NewRequest("POST", "/api/v3/lease", bytes.NewReader(body))
	r.Header.Set("Authorization", "Bearer shared")
	w := httptest.NewRecorder()
	s.buildMux().ServeHTTP(w, r)
	if w.Code != 200 || !s.V3Jobs["a"].ShortLease || s.pipeline.ShortGrants != 1 {
		t.Fatalf("short lease missing: %s", w.Body)
	}
	if s.reclaimExpiredLocked(now.Add(44*time.Second)) != 0 || s.reclaimExpiredLocked(now.Add(46*time.Second)) != 1 || s.V3Jobs["a"].Status != "pending" {
		t.Fatal("silent client did not expire at negotiated TTL")
	}
}
