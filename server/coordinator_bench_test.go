package main

import (
	"strconv"
	"testing"
	"time"
)

// A worker polling for just the newest event after the buffer has filled.
func BenchmarkEventSinceLatest(b *testing.B) {
	bus := NewEventBus(EventRingSize)
	now := time.Now()
	for i := 0; i < EventRingSize; i++ {
		bus.Publish(now, "elite_improved", 147, nil)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if events, _, _ := bus.Since(EventRingSize-1, 0); len(events) != 1 {
			b.Fatal("missing event")
		}
	}
}

// One batch of inserts that triggers a single-target prune in a populated registry.
func BenchmarkBasinPrune(b *testing.B) {
	s := &State{Basins: make(map[int]map[string]*BasinRecord)}
	now := time.Now()
	for n := 1; n <= 256; n++ {
		for i := 0; i < MaxBasinsPerN; i++ {
			s.upsertBasinLocked(n, strconv.Itoa(i), BasinClosed, 12, "", "", "", now)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j := 0; j < 129; j++ {
			s.upsertBasinLocked(147, "new"+strconv.Itoa(j), BasinRaw, 13, "", "", "", now)
		}
	}
}

// Idle split-pool CPU worker with the completed history retained by snapshots.
func BenchmarkIdleCPULease(b *testing.B) {
	s := &State{V3Jobs: make(map[string]*V3Job), PoolGap: DefaultPoolGap}
	for i := 0; i < 2000; i++ {
		id := strconv.Itoa(i)
		s.V3Jobs[id] = &V3Job{ID: id, Stage: StageCloseCertify, Status: "completed", N: 147}
		s.V3JobOrder = append(s.V3JobOrder, id)
	}
	c := normalizeCapabilities(&WorkerCapabilities{Backend: "cpu", SplitPool: true, CPUCores: 8}, "")
	now := time.Now()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		s.reclaimExpiredLocked(now)
		if j, _ := s.leaseV3JobLocked("cpu", "", c, nil, 600, false, now); j != nil {
			b.Fatal("unexpected grant")
		}
	}
}
