package main

import (
	"slices"
	"strconv"
	"testing"
	"time"
)

func TestEventSinceWindow(t *testing.T) {
	bus := NewEventBus(4)
	now := time.Now()
	for _, n := range []int{1, 2, 3, 0, 2} {
		bus.Publish(now, "update", n, nil)
	}
	// Buffer contains sequences 2 through 5. Global events match any target.
	for _, tc := range []struct {
		since int64
		n     int
		want  []int64
		full  bool
	}{
		{0, 0, []int64{2, 3, 4, 5}, true},
		{1, 2, []int64{2, 4, 5}, false},
		{3, 3, []int64{4}, false},
		{4, 3, []int64{}, false},
		{4, 0, []int64{5}, false},
		{5, 0, nil, false},
	} {
		events, seq, full := bus.Since(tc.since, tc.n)
		var got []int64
		for _, ev := range events {
			got = append(got, ev.Seq)
		}
		if seq != 5 || full != tc.full || !slices.Equal(got, tc.want) || (events == nil) != (tc.want == nil) {
			t.Fatalf("Since(%d, %d) = %v, %d, %v", tc.since, tc.n, events, seq, full)
		}
	}
	bus.ResetSeq(12)
	bus.Publish(now, "update", 2, nil)
	if events, _, full := bus.Since(7, 0); full || len(events) != 1 || events[0].Seq != 13 {
		t.Fatalf("wrong events after sequence gap: %v", events)
	}
	if events, _, full := bus.Since(1, 0); !full || len(events) != 4 || events[0].Seq != 3 {
		t.Fatalf("expected full resync: %v", events)
	}
}

func TestBasinPruneCounts(t *testing.T) {
	s := &State{Basins: make(map[int]map[string]*BasinRecord)}
	now := time.Now()
	s.upsertBasinLocked(39, "other", BasinClosed, 7, "", "", "", now)
	for i := 0; i < MaxBasinsPerN+129; i++ {
		status := BasinClosed
		if i < 20 {
			status = BasinRaw
		}
		if i == MaxBasinsPerN+128 {
			status = BasinCertified
		}
		s.upsertBasinLocked(147, strconv.Itoa(i), status, float64(i+1), "", "", "", now)
	}
	if s.Dedup.TotalBasins != MaxBasinsPerN+1 || s.Dedup.ClosedBasins != MaxBasinsPerN+1 {
		t.Fatalf("after incremental prune: %+v", s.Dedup)
	}
	s.pruneAllBasinsLocked(1)
	if s.Dedup.TotalBasins != 2 || s.Dedup.ClosedBasins != 2 || s.getBasinLocked(147, strconv.Itoa(MaxBasinsPerN+128)) == nil {
		t.Fatalf("after snapshot prune: %+v", s.Dedup)
	}
}

func TestClosedBasinReopenedByImprovement(t *testing.T) {
	s := pipelineState(t)
	hash, err := s.Blobs.Put(makeRawBlobF64(39, 1))
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	for _, stage := range []string{StageSqueezeBroad, StageSqueezeRefine} {
		s.upsertBasinLocked(39, stage, BasinCertified, 7, hash, "", "", now)
		candidates := []EliteCandidate{{GraphHash: stage, BlobHash: hash, L: 6.9}}
		start := s.Events.CurrentSeq()
		s.ingestCandidatesLocked(39, "", stage, "gpu", candidates, nil, now)
		events, _, _ := s.Events.Since(start, 0)
		var delta workerDelta
		delta.fold(events)
		if len(delta.Reopened[39]) != 1 || delta.Reopened[39][0] != stage {
			t.Fatalf("missing reopen for %s: %+v", stage, delta)
		}
		if s.Dedup.ClosedBasins != 0 {
			t.Fatalf("%s: expected reopened basin, got %+v", stage, s.Dedup)
		}
	}
}

func TestQueueCountsSeparateWorkerAndFleet(t *testing.T) {
	s := &State{V3Jobs: map[string]*V3Job{
		"seed":        {Stage: StageSqueezeBroad, Status: "pending", SeedBlobHash: "hash"},
		"broad":       {Stage: StageSqueezeBroad, Status: "pending"},
		"close":       {Stage: StageCloseCertify, Status: "pending"},
		"family":      {Stage: StageFamilySearch, Status: "pending"},
		"myClose":     {Stage: StageCloseCertify, Status: "leased", WorkerID: "a"},
		"myFamily":    {Stage: StageFamilySearch, Status: "leased", WorkerID: "a"},
		"otherFamily": {Stage: StageFamilySearch, Status: "leased", WorkerID: "b"},
		"otherClose":  {Stage: StageCloseCertify, Status: "leased", WorkerID: "b"},
		"done":        {Stage: StageFamilySearch, Status: "completed", WorkerID: "a"},
	}}
	want := queueCounts{pendingBroad: 2, pendingSeeds: 1, pendingClose: 1, pendingFamily: 1, leasedFamily: 2, workerFamily: 1, workerClose: 1}
	if got := s.queueCountsLocked("a"); got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}
