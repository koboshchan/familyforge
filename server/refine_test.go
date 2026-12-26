package main

import (
	"encoding/json"
	"net/http/httptest"
	"testing"
	"time"
)

func TestRefineAggregationAndVisibility(t *testing.T) {
	s := pipelineState(t)
	now := time.Now()
	s.Now = func() time.Time { return now }
	caps := normalizeCapabilities(&WorkerCapabilities{
		Backend: "cuda", SupportsFP64: true, MaxN: 800, SplitPool: true,
		PreferredBatch: map[string]int{StageSqueezeRefine: 64},
	}, "")
	w := &WorkerInfo{Build: minimumWorkerBuild, Capabilities: &caps, LastSeen: now, GpuBroadStreak: 2, allowAutoWave: true}
	s.V2.Workers["g"] = w
	s.Targets[700] = &TargetMeta{N: 700, MainL: 27}
	group := func(count int) []CandidateItem {
		items := make([]CandidateItem, count)
		for i := range items {
			items[i] = CandidateItem{Enqueued: now.Unix(), L: float64(i + 1)}
		}
		return items
	}
	s.RefineBuffer[700] = group(24)
	s.RefineBuffer[900] = group(48) // outside this device's range
	check := func(age, ready, waiting int) {
		t.Helper()
		r, q, oldest := s.refineReadinessLocked(now.Add(time.Duration(age) * time.Second))
		if r != ready || q != waiting || oldest != float64(age) {
			t.Fatalf("age %d: ready=%d waiting=%d oldest=%v", age, r, q, oldest)
		}
	}
	check(0, 0, 2)
	check(2, 1, 1)
	if j, _ := s.leaseV3JobLocked("g", "", caps, nil, 600, true, now); j == nil || j.Stage != StageSqueezeBroad {
		t.Fatalf("premature batch: %+v", j)
	}
	s.RefineBuffer[700] = group(48)
	check(0, 1, 1)
	w.GpuBroadStreak = 0
	check(0, 0, 2)
	check(8, 1, 1)
	w.GpuBroadStreak = 2
	w.Build--
	check(8, 0, 2)
	w.Build++
	w.LastSeen = now.Add(-time.Hour)
	check(8, 0, 2)
	w.LastSeen = now

	for path, section := range map[string]string{"/api/public/stats": "jobs", "/api/v3/stats": "queues"} {
		r := httptest.NewRequest("GET", path, nil)
		r.Header.Set("Authorization", "Bearer shared")
		rec := httptest.NewRecorder()
		s.buildMux().ServeHTTP(rec, r)
		var body map[string]json.RawMessage
		var stats map[string]any
		if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &body) != nil ||
			json.Unmarshal(body[section], &stats) != nil || stats["refine_ready_groups"] != float64(1) ||
			stats["refine_waiting_groups"] != float64(1) || stats["refine_buffer_items"] != float64(96) {
			t.Fatalf("%s: %d %s", path, rec.Code, rec.Body)
		}
	}
	j, _ := s.leaseV3JobLocked("g", "", caps, nil, 600, true, now)
	if j == nil || j.N != 700 || len(j.InputItems) != 48 || len(s.RefineBuffer[900]) != 48 {
		t.Fatalf("wrong group: %+v", j)
	}
}

func TestRefineFillAndTails(t *testing.T) {
	caps := normalizeCapabilities(&WorkerCapabilities{
		Backend: "cuda", SupportsFP64: true, SplitPool: true,
		PreferredBatch: map[string]int{StageSqueezeRefine: 64},
	}, "")
	p := newRefinePolicy(caps, 2, 65, false, false, true)
	if p.take(65, false) != 33 || p.take(65, true) != 64 || p.take(128, false) != 64 {
		t.Fatal("unbalanced fresh tail or delayed overdue group")
	}
	if !newRefinePolicy(caps, 0, 1, false, false, false).ready(700, 1, 0) ||
		!newRefinePolicy(caps, 0, BackpressureMaxRefine, false, false, true).ready(700, 1, 0) {
		t.Fatal("refine blocked when broad unavailable")
	}
	s := pipelineState(t)
	for _, n := range []int{700, 701} {
		s.Targets[n] = &TargetMeta{N: n, MainL: 27}
	}
	s.Targets[700].BasePriority = 1
	for _, test := range []struct{ count, want int }{{36, 701}, {48, 700}} {
		s.RefineBuffer[701] = make([]CandidateItem, test.count)
		tm, _ := s.selectWaveLocked(StageSqueezeBroad, caps, nil, nil)
		if tm == nil || tm.N != test.want {
			t.Fatalf("partial size %d picked %+v", test.count, tm)
		}
	}
}
