package main

import (
	"fmt"
	"maps"
	"time"
)

// Only these two stages have independent inputs. Close jobs already enter
// V3Jobs at ingestion, and refine groups stay in RefineBuffer so late
// arrivals can join the same N until a compatible GPU takes the group.
const broadAhead = 3

type waveKey struct{ stage, worker string }

func waveFor(stage, worker string) waveKey {
	if stage == StageFamilySearch {
		worker = "" // one shared seed supply for the fleet
	}
	return waveKey{stage, worker}
}

type waveDemand struct {
	worker   string
	last     time.Time
	caps     WorkerCapabilities
	families map[string]bool
	jobs     []*V3Job
}

type waveReserve struct {
	demand           map[waveKey]*waveDemand
	wake, stop, done chan struct{}
}

func (s *State) startWaveReserve() {
	if s.waves.wake != nil {
		return
	}
	s.waves = waveReserve{
		demand: make(map[waveKey]*waveDemand),
		wake:   make(chan struct{}, 1), stop: make(chan struct{}), done: make(chan struct{}),
	}
	go func() {
		defer close(s.waves.done)
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-s.waves.stop:
				return
			case <-tick.C:
			case <-s.waves.wake:
			}
			// One target scan per lock acquisition. Yield between jobs so
			// reports and leases can proceed during a cold fill.
			s.Lock()
			if s.refillOneLocked(s.now()) {
				s.waves.signal()
			}
			s.Unlock()
		}
	}()
}

func (r *waveReserve) signal() {
	select {
	case r.wake <- struct{}{}:
	default:
	}
}

func (r *waveReserve) invalidate() {
	for _, d := range r.demand {
		d.jobs = nil
	}
	r.signal()
}

func (r *waveReserve) observe(worker string, c WorkerCapabilities, families map[string]bool, enabled bool, now time.Time) {
	if r.wake == nil {
		return
	}
	for _, stage := range []string{StageSqueezeBroad, StageFamilySearch} {
		if !hasRole(c.Roles, stage) {
			continue
		}
		key := waveFor(stage, worker)
		d := r.demand[key]
		if !enabled {
			if d != nil && d.worker == worker {
				delete(r.demand, key)
			}
			continue
		}
		if d == nil || d.caps.MinN != c.MinN || d.caps.MaxN != c.MaxN || !maps.Equal(d.families, families) {
			d = &waveDemand{families: families}
			r.demand[key] = d
			r.signal()
		}
		d.worker, d.last, d.caps = worker, now, c
	}
}

func (r *waveReserve) count(stage string) int {
	count := 0
	for key, d := range r.demand {
		if key.stage == stage {
			count += len(d.jobs)
		}
	}
	return count
}

func (s *State) refillOneLocked(now time.Time) bool {
	gpus := 0
	queued := make(map[int]int)
	for key, d := range s.waves.demand {
		w := s.V2.Workers[d.worker]
		if w == nil || !workerOnline(w, now) || now.Sub(d.last) > OnlineWindowSec*time.Second || w.Build < minimumWorkerBuild {
			delete(s.waves.demand, key)
			continue
		}
		if key.stage == StageSqueezeBroad {
			gpus++
		}
		for _, j := range d.jobs {
			queued[j.N]++
		}
	}
	if len(s.Targets) == 0 || s.totalRefineItemsLocked() >= BackpressureMaxRefine {
		return false
	}
	for key, d := range s.waves.demand {
		goal := broadAhead
		if key.stage == StageFamilySearch {
			goal = min(32, max(2, 2*gpus))
			goal -= s.pendingV3StageCountLocked(StageSqueezeBroad, true) + s.leasedV3StageCountLocked(StageFamilySearch, "")
			goal = max(0, goal)
		}
		if len(d.jobs) >= goal {
			d.jobs = d.jobs[:goal]
			continue
		}
		tm, fam := s.selectWaveLocked(key.stage, d.caps, d.families, queued)
		if tm == nil {
			continue
		}
		d.jobs = append(d.jobs, s.makeWaveLocked(key.stage, tm, fam, now))
		return true
	}
	return false
}

func (s *State) makeWaveLocked(stage string, tm *TargetMeta, fam string, now time.Time) *V3Job {
	prefix, batch := "sb", 0
	if stage == StageFamilySearch {
		prefix, batch = "fs", 64
	}
	s.NextAutoSeed++
	return &V3Job{
		ID:    fmt.Sprintf("v3_auto_%s_n%04d_%s_s%d", prefix, tm.N, fam, s.NextAutoSeed),
		Stage: stage, N: tm.N, Family: fam, Seed: s.NextAutoSeed, BatchSize: batch,
		Priority: tm.BasePriority, MainL: tm.MainL, CreatedAt: now, Status: "pending",
	}
}

// Consume only after explicit work, eligibility, quotas and backpressure.
// A cold start or burst beyond the reserve still gets synchronous synthesis.
// No speculative job holds a lease, pins blobs or needs crash recovery.
func (s *State) takeWaveLocked(stage, worker string, caps WorkerCapabilities, families map[string]bool, now time.Time) (*V3Job, []walRecord) {
	var j *V3Job
	if d := s.waves.demand[waveFor(stage, worker)]; d != nil {
		s.waves.signal()
		for len(d.jobs) > 0 {
			candidate := d.jobs[0]
			d.jobs = d.jobs[1:]
			if s.Targets[candidate.N] == nil || candidate.N < caps.MinN || candidate.N > caps.MaxN ||
				(len(families) > 0 && !families[candidate.Family]) ||
				(candidate.Family == "cross_elite_graft" && !s.canCrossEliteGraftLocked(candidate.N)) {
				continue
			}
			j = candidate
			s.pipeline.PreparedGrants++
			break
		}
	}
	if j == nil {
		tm, fam := s.selectWaveLocked(stage, caps, families, nil)
		if tm == nil {
			return nil, nil
		}
		j = s.makeWaveLocked(stage, tm, fam, now)
		s.pipeline.OnDemandGrants++
	}
	tm := s.Targets[j.N]
	tm.WaveCursor++
	j.MainL = tm.MainL
	s.V3Jobs[j.ID] = j
	s.V3JobOrder = append(s.V3JobOrder, j.ID)
	cp, seed := *tm, s.NextAutoSeed
	return j, []walRecord{{Op: "target_set", Target: &cp}, {Op: "counters_set", SeedCur: &seed}}
}
