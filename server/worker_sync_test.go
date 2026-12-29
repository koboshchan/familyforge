package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestCompactWorkerSync(t *testing.T) {
	s := pipelineState(t)
	testGPUWorker(s)
	s.Events = NewEventBus(128)
	s.BaselineSHA = "12345678private"
	s.BestL[39] = 7
	s.Basins[39] = map[string]*BasinRecord{"closed": {Status: BasinClosed}}
	read := func(worker, query string) (workerDelta, []byte) {
		t.Helper()
		req := httptest.NewRequest("GET", "/api/v3/sync?"+query, nil)
		req.Header.Set("Authorization", "Bearer offline")
		req.Header.Set("X-Worker-ID", worker)
		w := httptest.NewRecorder()
		s.handleV3Sync(w, req)
		raw := w.Body.Bytes()
		var reply workerDelta
		if w.Code != 200 || json.Unmarshal(raw, &reply) != nil || bytes.Contains(raw, []byte("private")) {
			t.Fatalf("sync %d %s", w.Code, raw)
		}
		return reply, raw
	}
	next := func(d workerDelta) string { return fmt.Sprintf("compact=1&epoch=%d&since=%d", d.Epoch, d.Seq) }
	a, _ := read("a", "compact=1")
	b, _ := read("b", "compact=1")
	if !a.Full || a.Epoch == 0 || a.Epoch != b.Epoch || a.Seq != 0 || a.Best[39] != 7 || a.Baseline != "12345678" || len(a.Closed[39]) != 1 {
		t.Fatal(a)
	}
	now := time.Now()
	s.Events.Publish(now, "best_updated", 39, map[string]any{"best_L": 6.9})
	a, _ = read("a", next(a))
	if a.Full || a.Seq != 1 || a.Best[39] != 6.9 {
		t.Fatal(a)
	}
	for i := 0; i < 32; i++ {
		s.Events.Publish(now, "elite_improved", 147, map[string]any{"L": 12.5 + float64(i), "graph_hash": "other", "closed": true, "worker_id": "private", "blob_hash": "private"})
		s.Events.Publish(now, "basin_closed", 147, map[string]any{"graph_hash": "other"})
	}
	s.Events.Publish(now, "win_certified", 147, map[string]any{"graph_hash": "other"})
	_, legacy := read("a", "since=1")
	a, raw := read("a", next(a))
	b, _ = read("b", next(b))
	for _, d := range []workerDelta{a, b} {
		if d.Full || d.Seq != 66 || d.Best[147] != 12.5 || d.Wins != 1 || len(d.Closed[147]) != 1 || d.Closed[147][0] != "other" {
			t.Fatal(d)
		}
	}
	if b.Best[39] != 6.9 || len(raw) >= len(legacy) {
		t.Fatal(string(raw))
	}
	t.Logf("65 events, legacy %d bytes, compact %d bytes", len(legacy), len(raw))
	idle, _ := read("a", next(a))
	if idle.Full || idle.Wins != 0 || idle.Seq != a.Seq || len(idle.Best) != 0 {
		t.Fatal(idle)
	}
	s.BestL[39] = 8
	s.Events.Publish(now, "baseline_updated", 0, nil)
	reset, _ := read("a", next(a))
	if !reset.Full || reset.Best[39] != 8 {
		t.Fatal(reset)
	}
	for i := 0; i < 150; i++ {
		s.Events.Publish(now, "best_updated", 39, map[string]any{"best_L": 8.0})
	}
	gap, _ := read("b", next(b))
	if !gap.Full || gap.Best[39] != 8 {
		t.Fatal(gap)
	}
	restart, _ := read("a", "compact=1&since=1&epoch=1")
	if !restart.Full || restart.Epoch != a.Epoch {
		t.Fatal(restart)
	}
	ahead, _ := read("a", next(workerDelta{Epoch: a.Epoch, Seq: 99999}))
	if !ahead.Full || ahead.Seq != gap.Seq {
		t.Fatal(ahead)
	}
}

func TestLeanCloseLease(t *testing.T) {
	for _, lean := range []bool{false, true} {
		s := pipelineState(t)
		testGPUWorker(s)
		const n = 39
		h, err := s.Blobs.Put(makeRawBlobF64(n, 1))
		if err != nil {
			t.Fatal(err)
		}
		s.BaselineBlobs[n], s.BaselineMainL[n] = h, 7
		s.enqueueCloseCertifyLocked(n, 7, []CandidateItem{{BlobHash: h, GraphHash: "input", L: 7}}, time.Now())
		s.Basins[n] = map[string]*BasinRecord{"unrelated": {Status: BasinClosed}}
		data, _ := json.Marshal(V3LeaseRequest{LeanContext: lean, Build: minimumWorkerBuild, WorkerID: "cpu",
			Capabilities: &WorkerCapabilities{Backend: "cpu", Roles: []string{StageCloseCertify}}})
		r := httptest.NewRequest("POST", "/api/v3/lease", bytes.NewReader(data))
		r.Header.Set("Authorization", "Bearer offline")
		r.Header.Set("X-Worker-ID", "cpu")
		w := httptest.NewRecorder()
		s.handleV3Lease(w, r)
		var d struct {
			Lease  string           `json:"lease_id"`
			Elites []EliteCandidate `json:"elites"`
			Closed []string         `json:"closed_basins"`
		}
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &d) != nil || d.Lease == "" ||
			(len(d.Elites) == 0) != lean || (len(d.Closed) == 0) != lean {
			t.Fatalf("lean=%v %d %s", lean, w.Code, w.Body)
		}
	}
}

func TestDistinctClosuresOnWorkerSocket(t *testing.T) {
	s := pipelineState(t)
	testGPUWorker(s)
	now := time.Now()
	s.Events.Publish(now, "best_updated", 147, map[string]any{"best_L": 13.0})
	for i := 0; i < 64; i++ {
		s.Events.Publish(now, "basin_closed", 147, map[string]any{
			"graph_hash": sha256HexString(fmt.Sprint(i)), "best_L": 13.0 + float64(i)*0.00001,
		})
	}
	req := httptest.NewRequest("GET", "/api/v3/ws", nil)
	req.Header.Set("Authorization", "Bearer offline")
	req.Header.Set("X-Worker-ID", "cpu")
	req.Header.Set("X-Worker-Gzip", "1")
	get := func(extra string) *workerResponse {
		out := serveWorkerCall(context.Background(), http.HandlerFunc(s.handleV3Sync), req, workerRequest{1, "GET", "/api/v3/sync?since=1" + extra}, nil)
		if out.status != 200 {
			t.Fatal(out.status)
		}
		return out
	}
	old := get("")
	compact := get(fmt.Sprintf("&compact=1&epoch=%d", s.Events.epoch))
	raw, err := MaybeGunzip(compact.Bytes())
	var d workerDelta
	if err != nil || json.Unmarshal(raw, &d) != nil || len(d.Closed[147]) != 64 || d.Seq != 65 {
		t.Fatal(err, d)
	}
	t.Logf("64 distinct closures with gzip, legacy %d bytes, compact %d bytes", old.Len(), compact.Len())
	if compact.Len() >= old.Len() {
		t.Fatal("larger compact reply")
	}
}

func TestSyncBroadcast(t *testing.T) {
	bus := NewEventBus(8)
	bus.Publish(time.Now(), "first", 1, nil)
	done := make(chan bool, 8)
	for i := 0; i < cap(done); i++ {
		go func() {
			events, seq, full := bus.WaitSince(1, 0, 3*time.Second, nil)
			done <- !full && seq == 2 && len(events) == 1
		}()
	}
	bus.Publish(time.Now(), "basin_closed", 39, nil)
	timeout := time.After(time.Second)
	for i := 0; i < cap(done); i++ {
		select {
		case ok := <-done:
			if !ok {
				t.Fatal("lost broadcast")
			}
		case <-timeout:
			t.Fatal("timed out waiting for broadcast")
		}
	}
}

func TestWorkerSyncInputClosure(t *testing.T) {
	s := pipelineState(t)
	now := time.Now()
	s.ingestCandidatesLocked(39, "", StageCloseCertify, "cpu", []EliteCandidate{{L: 7, GraphHash: "out"}}, []string{"in", "out"}, now)
	s.Events.Publish(now, "basin_reopened", 39, map[string]any{"graph_hash": "out"})
	events, _, _ := s.Events.Since(0, 0)
	var delta workerDelta
	delta.fold(events)
	if len(delta.Closed[39]) != 1 || delta.Closed[39][0] != "in" || len(delta.Reopened[39]) != 1 || delta.Reopened[39][0] != "out" {
		t.Fatal(delta)
	}
}
