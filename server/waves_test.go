package main

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"testing"
	"time"
)

// Measure just the locked grant path. Background target selection, HTTP,
// worker bookkeeping and WAL I/O are deliberately outside this comparison.
func BenchmarkBroadGrant(b *testing.B) {
	for _, mode := range []string{"on-demand", "prepared"} {
		b.Run(mode, func(b *testing.B) {
			now := time.Now()
			c := normalizeCapabilities(&WorkerCapabilities{Backend: "cuda", Roles: []string{StageSqueezeBroad}}, "")
			s := &State{V3Jobs: make(map[string]*V3Job), Targets: make(map[int]*TargetMeta)}
			for n := 1; n <= 1000; n++ {
				s.Targets[n] = &TargetMeta{N: n, MainL: 32}
			}
			key := waveFor(StageSqueezeBroad, "gpu")
			d := &waveDemand{}
			s.waves.demand = map[waveKey]*waveDemand{key: d}
			tm, fam := s.selectWaveLocked(key.stage, c, nil, nil)
			template := s.makeWaveLocked(key.stage, tm, fam, now)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if mode == "prepared" {
					job := *template
					d.jobs = []*V3Job{&job}
				}
				j, _ := s.leaseV3JobLocked(key.worker, "", c, nil, 600, true, now)
				if j == nil {
					b.Fatal("empty grant")
				}
				delete(s.V3Jobs, j.ID)
				s.V3JobOrder = s.V3JobOrder[:0]
			}
		})
	}
}

func TestWaveReserveHTTP(t *testing.T) {
	s := pipelineState(t)
	now := time.Now()
	s.Now = func() time.Time { return now }
	s.Targets[400] = &TargetMeta{N: 400, MainL: 21}
	s.Targets[701] = &TargetMeta{N: 701, MainL: 27}
	s.startWaveReserve()
	mux := s.buildMux()
	lease := func(id, stage string, n int) V3Job {
		t.Helper()
		c := WorkerCapabilities{Backend: "cuda", Roles: []string{stage}, MinN: n, MaxN: n}
		if stage == StageFamilySearch {
			c.Backend = "cpu"
		}
		data, _ := json.Marshal(V3LeaseRequest{
			WorkerID: id, Build: minimumWorkerBuild, AllowAutoWave: true, Capabilities: &c,
			Families: []string{"dual_axis_konig"},
		})
		r := httptest.NewRequest("POST", "/api/v3/lease", bytes.NewReader(data))
		r.Header.Set("Authorization", "Bearer shared")
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, r)
		var out struct{ Job V3Job }
		if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &out) != nil || out.Job.Stage != stage ||
			out.Job.N != n || out.Job.Family != "dual_axis_konig" {
			t.Fatalf("%s: %d %s", id, rec.Code, rec.Body)
		}
		return out.Job
	}
	lease("a", StageSqueezeBroad, 400)
	lease("b", StageSqueezeBroad, 701)
	lease("cpu", StageFamilySearch, 701)
	waitPipeline(t, s, func() bool {
		return s.waves.count(StageSqueezeBroad) == 6 && s.waves.count(StageFamilySearch) == 3
	})
	r := httptest.NewRequest("GET", "/api/public/stats", nil)
	w := httptest.NewRecorder()
	mux.ServeHTTP(w, r)
	var out struct{ Jobs publicJobStats }
	if json.Unmarshal(w.Body.Bytes(), &out) != nil || out.Jobs.PendingQueue != 9 ||
		out.Jobs.Stages[StageSqueezeBroad].Prepared != 6 || out.Jobs.Stages[StageSqueezeBroad].Pending != 6 {
		t.Fatalf("incorrect reserve counts: %s", w.Body)
	}
	s.Lock()
	seed := s.waves.demand[waveFor(StageSqueezeBroad, "a")].jobs[0].Seed
	if len(s.V3Jobs) != 3 || s.Targets[400].WaveCursor != 1 || s.Targets[701].WaveCursor != 2 {
		s.Unlock()
		t.Fatal("unleased work affected durable jobs or target fairness")
	}
	s.Unlock()
	if j := lease("a", StageSqueezeBroad, 400); j.Seed != seed {
		t.Fatal("missed prepared job")
	}
	lease("cpu", StageFamilySearch, 701)
	waitPipeline(t, s, func() bool {
		return s.waves.count(StageSqueezeBroad) == 6 && s.waves.count(StageFamilySearch) == 2
	})
	s.Lock()
	defer s.Unlock()
	if s.pipeline.PreparedGrants != 2 || s.pipeline.OnDemandGrants != 3 {
		t.Fatal("unexpected hit counts")
	}
	s.V2.Workers["b"].LastSeen = now.Add(-time.Hour)
	s.refillOneLocked(now)
	if s.waves.count(StageSqueezeBroad) != 3 || s.waves.count(StageFamilySearch) != 0 {
		t.Fatal("offline GPU still counted")
	}
}

func TestWaveBurstAndBackpressure(t *testing.T) {
	s := pipelineState(t)
	now := time.Now()
	caps := normalizeCapabilities(&WorkerCapabilities{Backend: "cuda", Roles: []string{StageSqueezeBroad}}, "")
	s.Targets[401] = &TargetMeta{N: 401, MainL: 21}
	s.V2.Workers["a"] = &WorkerInfo{Capabilities: &caps, LastSeen: now, Build: minimumWorkerBuild}
	// Drive refill manually to hold the producer during the burst.
	s.waves = waveReserve{demand: make(map[waveKey]*waveDemand), wake: make(chan struct{}, 1)}
	s.waves.observe("a", caps, nil, true, now)
	for i := 0; i < broadAhead; i++ {
		if !s.refillOneLocked(now) {
			t.Fatal("underfilled reserve")
		}
	}
	if s.refillOneLocked(now) {
		t.Fatal("unbounded reserve")
	}
	take := func(enabled bool) *V3Job {
		j, recs := s.leaseV3JobLocked("a", "token", caps, nil, 600, enabled, now)
		if j != nil {
			last := recs[len(recs)-1]
			if last.V3Job == nil || last.V3Job.Status != "leased" || last.V3Job.ID != j.ID || j.TokenID != "token" {
				t.Fatal("invalid durable grant")
			}
		}
		return j
	}
	if take(false) != nil {
		t.Fatal("auto-wave opt-out ignored")
	}
	s.RefineBuffer[401] = make([]CandidateItem, BackpressureMaxRefine)
	if take(true) != nil {
		t.Fatal("bypassed pressure limit")
	}
	delete(s.RefineBuffer, 401)
	s.V3Jobs["explicit"] = &V3Job{ID: "explicit", N: 401, Stage: StageSqueezeBroad, Status: "pending", SeedBlobHash: "pack"}
	s.V3JobOrder = append(s.V3JobOrder, "explicit")
	if j := take(true); j == nil || j.ID != "explicit" {
		t.Fatal("prepared work displaced pending seeds")
	}
	seen := map[int64]bool{}
	for i := 0; i < broadAhead+2; i++ {
		j := take(true)
		if j == nil || seen[j.Seed] || j.Seed == 0 {
			t.Fatal("duplicate or empty lease during burst")
		}
		seen[j.Seed] = true
	}
	if s.pipeline.PreparedGrants != broadAhead || s.pipeline.OnDemandGrants != 2 {
		t.Fatal("missing burst fallback")
	}
	s.refillOneLocked(now)
	s.Targets = map[int]*TargetMeta{601: {N: 601, MainL: 25}}
	if j := take(true); j == nil || j.N != 601 {
		t.Fatal("removed target escaped reserve")
	}
	s.refillOneLocked(now)
	s.waves.invalidate()
	if s.waves.count(StageSqueezeBroad) != 0 {
		t.Fatal("stale work after refresh")
	}
}
