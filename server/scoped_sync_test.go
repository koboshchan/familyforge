package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"sort"
	"strconv"
	"testing"
	"time"
)

func scopedRequest(t *testing.T, s *State, since, epoch int64, watch string) scopedReply {
	t.Helper()
	r := httptest.NewRequest("GET", fmt.Sprintf("/api/v3/sync?compact=1&v=2&epoch=%d&since=%d&watch=%s", epoch, since, watch), nil)
	r.Header.Set("Authorization", "Bearer offline")
	r.Header.Set("X-Worker-ID", "cpu")
	w := httptest.NewRecorder()
	s.handleV3Sync(w, r)
	var d scopedReply
	if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &d) != nil || d.Version != 2 || bytes.Contains(w.Body.Bytes(), []byte("private")) {
		t.Fatal(w.Code, w.Body)
	}
	return d
}

func TestScopedSync(t *testing.T) {
	s := pipelineState(t)
	testGPUWorker(s)
	s.Events = NewEventBus(8)
	now := time.Now()
	s.BaselineSHA = "12345678private"
	s.BestL[147] = 13
	for i := 0; i < 1024; i++ {
		s.upsertBasinLocked(39, strconv.Itoa(i), BasinClosed, 7, "", "", "", now)
	}
	a := scopedRequest(t, s, 0, 0, "39.-1")
	b := scopedRequest(t, s, 0, 0, "39.-1")
	if !a.Full || len(a.Replace[39]) != 1024 || !reflect.DeepEqual(a.Replace, b.Replace) || a.Best[147] != 13 {
		t.Fatal("incomplete/inconsistent initial state")
	}
	s.Events.Publish(now, "basin_closed", 147, map[string]any{"graph_hash": "other"})
	s.Events.Publish(now, "elite_improved", 147, map[string]any{"L": 12.7, "closed": true, "graph_hash": "other", "worker_id": "private"})
	s.Events.Publish(now, "win_certified", 147, map[string]any{"graph_hash": "other"})
	s.Events.Publish(now, "basin_reopened", 39, map[string]any{"graph_hash": "5"})
	c := scopedRequest(t, s, 0, a.Epoch, "39.0")
	if c.Full || c.WinTotal != 1 || c.Seq != 4 || c.Best[147] != 12.7 || len(c.Closed) != 0 || len(c.Reopened[39]) != 1 {
		t.Fatal(c)
	}
	// The global poll advanced while a newly leased size was still in transit.
	late := scopedRequest(t, s, c.Seq, a.Epoch, "147.0")
	if late.WinTotal != 1 || len(late.Closed[147]) != 1 {
		t.Fatal(late)
	}
	s.pruneBasinsForNLocked(39, 1022)
	d := scopedRequest(t, s, c.Seq, a.Epoch, "39.4")
	if len(d.Reopened[39]) != 2 {
		t.Fatal("missing evictions", d)
	}
	for i := 0; i < 16; i++ {
		s.Events.Publish(now, "basin_closed", 147, nil)
	}
	gap := scopedRequest(t, s, 4, a.Epoch, "39.4")
	if !gap.Full || len(gap.Replace[39]) != 1022 || len(gap.Replace[147]) != 0 {
		t.Fatal("gap did not replace the active set")
	}
	partial := scopedRequest(t, s, gap.Seq, a.Epoch, "39.1")
	if partial.Full || len(partial.Replace[39]) != 1022 {
		t.Fatal("unnecessary global refresh")
	}
	s.pruneBasinsForNLocked(39, 800)
	evicted := scopedRequest(t, s, gap.Seq, a.Epoch, fmt.Sprintf("39.%d", gap.Seq))
	if evicted.Full || len(evicted.Replace[39]) != 800 {
		t.Fatal("pruning should replace only the affected size")
	}
	s.Events.Publish(now, "baseline_updated", 0, nil)
	reset := scopedRequest(t, s, gap.Seq, a.Epoch, "147.1")
	if !reset.Full || reset.Generation == 0 || reset.Replace[147] == nil {
		t.Fatal(reset)
	}
	if _, ok := parseWatch("0.1"); ok {
		t.Fatal("bad size accepted")
	}
}

func TestScopedWaitRouting(t *testing.T) {
	bus := NewEventBus(8)
	_, _, sub := bus.scopedRead(0, bus.epoch, "a", watchSet{39: 0}, true)
	if sub == nil {
		t.Fatal("not listening")
	}
	bus.Publish(time.Now(), "basin_closed", 147, nil)
	select {
	case <-sub.ready:
		t.Fatal("unrelated wakeup")
	default:
	}
	bus.Publish(time.Now(), "basin_closed", 39, nil)
	select {
	case <-sub.ready:
	case <-time.After(time.Second):
		t.Fatal("missed wakeup")
	}
	_, _, sub = bus.scopedRead(2, bus.epoch, "a", watchSet{39: 2}, true)
	bus.stamp("a", 147)
	select {
	case <-sub.ready:
	default:
		t.Fatal("interest change did not wake previous poll")
	}
}

// Compare application traffic over the same authenticated gzip-enabled worker
// dispatch. Include the request paths and response bodies for both versions.
func TestSyncTraffic(t *testing.T) {
	for _, sizes := range []int{1, 8, 32} {
		s := pipelineState(t)
		testGPUWorker(s)
		req := httptest.NewRequest("GET", "/api/v3/ws", nil)
		req.Header.Set("Authorization", "Bearer offline")
		req.Header.Set("X-Worker-ID", "a")
		req.Header.Set("X-Worker-Gzip", "1")
		read := func(path string) int {
			r := serveWorkerCall(context.Background(), http.HandlerFunc(s.handleV3Sync), req, workerRequest{1, "GET", path}, nil)
			if r.status != 200 {
				t.Fatal(r.status)
			}
			return len(path) + r.Len()
		}
		prefix := fmt.Sprintf("/api/v3/sync?compact=1&epoch=%d&since=", s.Events.epoch)
		for _, clients := range []int{2, 8, 32} {
			before, after := 0, 0
			for round := 0; round < 4; round++ {
				cursor := strconv.FormatInt(s.Events.CurrentSeq(), 10)
				for i := 0; i < 256; i++ {
					s.Events.Publish(time.Now(), "basin_closed", 39+i%sizes, map[string]any{"graph_hash": sha256HexString(fmt.Sprint(i, round))[:20]})
				}
				for k := 0; k < clients; k++ {
					before += read(prefix + cursor)
					after += read(prefix + cursor + "&v=2&watch=" + strconv.Itoa(39+k%sizes) + "." + cursor)
				}
			}
			t.Logf("%d sizes, %d clients: %d -> %d bytes", sizes, clients, before, after)
			if sizes > 1 && after*2 > before || sizes == 1 && after*100 > before*105 {
				t.Errorf("unexpected sync overhead")
			}
		}
	}
}

// Measure publication-to-wakeup locally, independent of client clock skew.
// A burst is delivered immediately when an urgent change follows it.
func TestScopedBatchWindows(t *testing.T) {
	for _, ms := range []int{0, 5, 10, 20} {
		bus := NewEventBus(256)
		bus.batchWindow = time.Duration(ms) * time.Millisecond
		var samples []time.Duration
		for i := 0; i < 20; i++ {
			since := bus.CurrentSeq()
			_, _, sub := bus.scopedRead(since, bus.epoch, "a", watchSet{39: since}, true)
			start := time.Now()
			for j := 0; j < 8; j++ {
				bus.Publish(start, "basin_closed", 39, nil)
			}
			select {
			case <-sub.ready:
			case <-time.After(2 * time.Second):
				t.Fatal("batch did not flush")
			}
			samples = append(samples, time.Since(start))
		}
		sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
		t.Logf("window %d ms, p95 wakeup %s", ms, samples[18])
	}
	bus := NewEventBus(16)
	bus.batchWindow = time.Second
	_, _, sub := bus.scopedRead(0, bus.epoch, "a", watchSet{39: 0}, true)
	bus.Publish(time.Now(), "basin_closed", 39, nil)
	bus.Publish(time.Now(), "basin_reopened", 39, nil)
	select {
	case <-sub.ready:
	default:
		t.Fatal("reopening waited for the batch timer")
	}
}
