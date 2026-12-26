package main

import "time"

// Keep accumulating survivors for a short window on mixed CUDA devices.
// A producer emits at most six per report. The usual floor still applies
// after two seconds, and the existing age deadline overrides every gate.
func refineGoal(c WorkerCapabilities) int {
	if c.Backend == "cuda" && c.PreferredBatch[StageSqueezeRefine] >= 64 {
		return 2 * DefaultRefineMinBatch
	}
	return DefaultRefineMinBatch
}

func refineFillBonus(c WorkerCapabilities, count int) float64 {
	goal := refineGoal(c)
	if count <= 0 || count >= goal || (!c.SplitPool && goal == DefaultRefineMinBatch) {
		return 0
	}
	return 8 * float64(count) / float64(goal)
}

func (s *State) poolGapLocked(broad, close int) int {
	return broad + s.pendingRefineBatchesLocked() - close - s.pendingV3StageCountLocked(StageFamilySearch, false)
}

type refinePolicy struct {
	minN, maxN, maxBatch, floor, goal int
	deadline                          float64
	allowed                           bool
}

func canRefine(c WorkerCapabilities) bool {
	return hasRole(c.Roles, StageSqueezeRefine) && c.SupportsFP64 && c.Backend != "mps"
}

func newRefinePolicy(c WorkerCapabilities, streak, total int, dedicated, paused, broadAvailable bool) refinePolicy {
	maxBatch := c.PreferredBatch[StageSqueezeRefine]
	if maxBatch <= 0 {
		maxBatch = DefaultRefineMaxBatch
		if c.Backend == "cpu" {
			maxBatch = 12
		} else if c.VRAMGB > 0 && c.VRAMGB < 20 {
			maxBatch = 64
		}
	}
	mixed := hasRole(c.Roles, StageSqueezeBroad)
	fast := c.FP64TFLOPS >= HighFP64ThresholdTFLOP
	deferToDedicated := mixed && !fast && dedicated && total <= 1024
	deadline := DefaultRefineMaxWaitS
	if deferToDedicated {
		deadline += 4
	}
	floor, goal := 1, 1
	if mixed && broadAvailable && total < BackpressureMaxRefine {
		floor = min(DefaultRefineMinBatch, maxBatch)
		goal = floor
		if !fast && total < 512 {
			goal = min(refineGoal(c), maxBatch)
		}
	}
	return refinePolicy{
		minN: c.MinN, maxN: c.MaxN, maxBatch: maxBatch, floor: floor, goal: goal, deadline: deadline,
		allowed: !paused && !deferToDedicated && (fast || !mixed || total >= 512 || streak >= 2 || !broadAvailable),
	}
}

func refineAge(items []CandidateItem, now time.Time) float64 {
	var oldest int64
	for i := range items {
		if ts := items[i].Enqueued; ts > 0 && (oldest == 0 || ts < oldest) {
			oldest = ts
		}
	}
	if oldest == 0 {
		return 0
	}
	return float64(max(0, now.Unix()-oldest))
}

func (p refinePolicy) ready(n, count int, age float64) bool {
	if count == 0 || n < p.minN || n > p.maxN {
		return false
	}
	return age >= p.deadline || (p.allowed && count >= p.floor && (age >= 2 || count >= p.goal))
}

// Avoid stranding a tiny final batch, e.g. 65 layouts on a 64-wide device.
// An overdue group always drains at maximum capacity, oldest first.
func (p refinePolicy) take(count int, overdue bool) int {
	if !overdue && count > p.maxBatch && count-p.maxBatch < p.floor {
		return (count + 1) / 2
	}
	return min(count, p.maxBatch)
}

// Count same-N groups eligible on at least one online GPU, independent of
// whether a device has a free slot. Never simulate a lease or advance a streak.
func (s *State) refineReadinessLocked(now time.Time) (ready, waiting int, oldest float64) {
	total := s.totalRefineItemsLocked()
	if total == 0 {
		return
	}
	dedicated, _, _ := s.fleetCapabilitiesLocked(now)
	broad := s.pendingV3StageCountLocked(StageSqueezeBroad, false)
	close := s.pendingV3StageCountLocked(StageCloseCertify, false)
	pause := s.PoolGap > 0 && close > 0 && s.poolGapLocked(broad, close) <= -s.PoolGap
	var policies []refinePolicy
	for _, w := range s.V2.Workers {
		if w == nil || w.Build < minimumWorkerBuild || w.Capabilities == nil || !workerOnline(w, now) {
			continue
		}
		c := normalizeCapabilities(w.Capabilities, w.DeviceType)
		if c.Backend != "cpu" && canRefine(c) {
			policies = append(policies, newRefinePolicy(c, w.GpuBroadStreak, total, dedicated,
				pause && c.SplitPool, broad > 0 || ((w.allowAutoWave || s.AutoWave) && len(s.Targets) > 0)))
		}
	}
	for n, items := range s.RefineBuffer {
		if len(items) == 0 {
			continue
		}
		age := refineAge(items, now)
		oldest = max(oldest, age)
		waiting++
		for _, p := range policies {
			if p.ready(n, len(items), age) {
				ready++
				waiting--
				break
			}
		}
	}
	return
}
