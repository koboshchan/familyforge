package main

import (
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestSplitPool(t *testing.T) {
	dir := t.TempDir()
	s := NewStateWithDir(nil, "test", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, true)
	t.Cleanup(s.Blobs.Close)
	s.Targets[700] = &TargetMeta{N: 700, MainL: 27}
	cpu := WorkerCapabilities{SplitPool: true, Backend: "cpu", CPUCores: 14, Roles: []string{StageCloseCertify, StageFamilySearch}, MinN: 1, MaxN: 1000}
	gpu := WorkerCapabilities{SplitPool: true, Backend: "cuda", Roles: []string{StageSqueezeBroad}, MinN: 1, MaxN: 1000}
	take := func(c WorkerCapabilities, want string) *V3Job {
		t.Helper()
		j, _ := s.leaseV3JobLocked("hybrid", "test", c, nil, 120, true, time.Now())
		if (j == nil && want != "") || (j != nil && j.Stage != want) {
			t.Fatalf("want stage %q, got %+v", want, j)
		}
		return j
	}
	var first *V3Job
	for i := 0; i < 14; i++ {
		j := take(cpu, StageFamilySearch)
		if i == 0 {
			first = j
		}
	}
	take(cpu, "")
	take(gpu, StageSqueezeBroad)
	take(gpu, StageSqueezeBroad)
	first.Status = "completed"
	take(cpu, StageFamilySearch)
	cpu.CPUCores = 15
	s.PoolGap = 1
	broad := take(gpu, StageSqueezeBroad)
	broad.Status = "pending"
	take(cpu, "")
	take(gpu, StageSqueezeBroad)
	take(cpu, StageFamilySearch)
	s.V3Jobs["close"] = &V3Job{ID: "close", N: 700, Stage: StageCloseCertify, Status: "pending"}
	take(gpu, "")
	s.PoolGap = 2
	take(gpu, StageSqueezeBroad)
	s.PoolGap = 1
	s.V3JobOrder = append(s.V3JobOrder, "close")
	cpu.CPUCores = 16
	take(cpu, StageCloseCertify)
	take(cpu, "") // 15 family leases plus the close fill the same CPU pool.
	take(gpu, StageSqueezeBroad)
	cpu.CPUCores = 17
	cpu.SplitPool = false
	take(cpu, "") // The old family cap still applies without opt-in.
	cpu.SplitPool = true
	take(cpu, StageFamilySearch)
}

func TestSplitPoolBacklogGap(t *testing.T) {
	dir := t.TempDir()
	s := NewStateWithDir(nil, "test", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, true)
	t.Cleanup(s.Blobs.Close)
	s.Targets[700] = &TargetMeta{N: 700, MainL: 27}
	cpu := WorkerCapabilities{SplitPool: true, Backend: "cpu", CPUCores: 14, Roles: []string{StageFamilySearch}, MinN: 1, MaxN: 1000}
	gpu := WorkerCapabilities{SplitPool: true, Backend: "cuda", Roles: []string{StageSqueezeBroad}, MinN: 1, MaxN: 1000}
	for i := 0; i < 1100; i++ {
		stage := StageSqueezeBroad
		if i < 100 {
			stage = StageCloseCertify
		}
		id := strconv.Itoa(i)
		s.V3Jobs[id] = &V3Job{ID: id, N: 700, Stage: stage, Status: "pending"}
		s.V3JobOrder = append(s.V3JobOrder, id)
	}
	s.PoolGap = 900
	take := func(c WorkerCapabilities) *V3Job {
		j, _ := s.leaseV3JobLocked("hybrid", "test", c, nil, 120, true, time.Now())
		return j
	}
	if take(cpu) != nil {
		t.Fatal("seed production continued at configured gap")
	}
	if j := take(gpu); j == nil || j.Stage != StageSqueezeBroad {
		t.Fatal("GPU could not drain backlog")
	}
	if j := take(cpu); j == nil || j.Stage != StageFamilySearch {
		t.Fatal("CPU did not resume below threshold")
	}
}

func TestSplitPoolPartialBatch(t *testing.T) {
	s := NewState(nil, "", "", "", 120)
	for _, n := range []int{100, 101} {
		s.Targets[n] = &TargetMeta{N: n, MainL: 10}
	}
	s.Targets[100].BasePriority = 1
	caps := WorkerCapabilities{SplitPool: true, Backend: "cuda", MinN: 1, MaxN: 1000}
	for _, test := range []struct{ items, want int }{{18, 101}, {DefaultRefineMinBatch, 100}} {
		s.RefineBuffer[101] = make([]CandidateItem, test.items)
		tm, _, _ := s.pickAutoTargetAndFamilyLocked(StageSqueezeBroad, caps, nil)
		if tm == nil || tm.N != test.want {
			t.Fatalf("items=%d got %+v", test.items, tm)
		}
	}
}
