package main

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"
)

var DefaultMotifFamilies = []string{
	"soft_triple_konig",
	"dual_axis_konig",
	"motif_shell_peel",
	"motif_step_surgical",
	"motif_param_evolve",
}

var DefaultLiteratureFamilies = []string{
	"soft_triple_konig",
	"dual_axis_konig",
	"motif_shell_peel",
	"motif_step_surgical",
	"motif_param_evolve",
	"interior_grain_junction",
	"kinked_corrugated_strip",
	"bui_mcclenagan_trapezoid",
	"mixed_angle_main_graft",
	"mitered_twin_band_junction",
}

func basinRank(status string) int {
	switch status {
	case BasinRaw:
		return 1
	case BasinRefining:
		return 2
	case BasinRefined:
		return 3
	case BasinClosing:
		return 4
	case BasinClosed:
		return 5
	case BasinCertified:
		return 6
	default:
		return 0
	}
}

func (s *State) mainLForLocked(n int) float64 {
	if l, ok := s.BaselineMainL[n]; ok && l > 0 {
		return l
	}
	if tm, ok := s.Targets[n]; ok && tm != nil && tm.MainL > 0 {
		return tm.MainL
	}
	for _, j := range s.V2.Jobs {
		if j != nil && j.N == n && j.MainL > 0 {
			return j.MainL
		}
	}
	return 0
}

func (s *State) stage1RefineCutoffLocked(n int, mainL float64) float64 {
	refL := mainL
	if bl, ok := s.BestL[n]; ok && bl > 0 && (refL <= 0 || bl < refL) {
		refL = bl
	}
	if refL <= 0 {
		return math.Inf(1)
	}
	return refL + 0.028 + 0.0010*math.Sqrt(float64(n))
}

func (s *State) bestClosedLForLocked(n int) float64 {
	best := math.Inf(1)
	for _, c := range s.V2.Elites[n] {
		if c.Closed && c.L > 0 && c.L < best {
			best = c.L
		}
	}
	return best
}

func (s *State) closedEliteCountLocked(n int) int {
	cnt := 0
	for _, c := range s.V2.Elites[n] {
		if c.Closed {
			cnt++
		}
	}
	return cnt
}

func (s *State) totalRefineItemsLocked() int {
	tot := 0
	for _, list := range s.RefineBuffer {
		tot += len(list)
	}
	return tot
}

func (s *State) pendingRefineBatchesLocked() int {
	batches := 0
	for _, list := range s.RefineBuffer {
		if len(list) > 0 {
			batches += (len(list) + DefaultRefineMinBatch - 1) / DefaultRefineMinBatch
		}
	}
	return batches
}

func closeJobBestItemL(j *V3Job) float64 {
	best := math.Inf(1)
	for _, it := range j.InputItems {
		if it.L > 0 && it.L < best {
			best = it.L
		}
	}
	return best
}

func (s *State) closeMarginForNLocked(n int, mainL float64, pendingClose int) float64 {
	sqN := math.Sqrt(float64(n))
	margin := 0.010 + 0.00045*sqN
	if pendingClose < 8 {
		margin += 0.012
	} else if pendingClose >= 48 {
		margin = 0.0028 + 0.00016*sqN
	} else if pendingClose >= 20 {
		margin = 0.0055 + 0.00028*sqN
	}
	kWall := math.Ceil(sqN)
	if mainL > 0 && math.Abs(mainL-kWall) < 1e-7 && s.closedEliteCountLocked(n) >= 2 {
		margin = math.Min(margin, 0.0035)
	}
	return margin
}

func (s *State) isCloseCandidateCompetitiveLocked(n int, candL float64, pendingClose int) bool {
	if candL <= 0 || math.IsNaN(candL) || math.IsInf(candL, 0) {
		return false
	}
	mainL := s.mainLForLocked(n)
	refL := mainL
	if bc := s.bestClosedLForLocked(n); !math.IsInf(bc, 0) && !math.IsNaN(bc) && bc < refL {
		refL = bc
	}
	if refL <= 0 {
		return true
	}
	// Always admit strict improvements or ultra-tight near-misses (<= +1.5mm) regardless of queue depth!
	if candL <= refL+0.0015 {
		return true
	}
	if s.closedEliteCountLocked(n) < 2 && (mainL <= 0 || candL <= mainL+0.06) {
		return true
	}
	return candL <= refL+s.closeMarginForNLocked(n, mainL, pendingClose)
}

func (s *State) evictPendingCloseJobLocked(j *V3Job) []walRecord {
	if j == nil {
		return nil
	}
	delete(s.V3Jobs, j.ID)
	recs := []walRecord{{Op: "v3_job_delete", ID: j.ID}}
	for _, it := range j.InputItems {
		if br := s.getBasinLocked(j.N, it.GraphHash); br != nil && br.Status == BasinClosing {
			br.Status = BasinRefined
			cpB := *br
			recs = append(recs, walRecord{Op: "basin_upsert", N: j.N, Basin: &cpB})
		}
	}
	return recs
}

// pruneStaleCloseQueueLocked drops superseded/overtaken pending close_certify jobs
// and enforces per-n (MaxPendingClosePerN) and global (BackpressureMaxClose) priority caps
// so fresh competitive candidates always evict stale low-priority tail jobs instead of wedging the queue.
func (s *State) pruneStaleCloseQueueLocked() []walRecord {
	var recs []walRecord
	byN := map[int][]*V3Job{}
	var all []*V3Job

	for _, j := range s.V3Jobs {
		if j == nil || j.Status != "pending" || j.Stage != StageCloseCertify {
			continue
		}
		if len(j.InputItems) > 0 {
			sup, _ := s.checkJobSupersededLocked(j)
			bestItL := closeJobBestItemL(j)
			if sup || !s.isCloseCandidateCompetitiveLocked(j.N, bestItL, 16) {
				if sup {
					s.Dedup.SkippedCloseDups++
				}
				recs = append(recs, s.evictPendingCloseJobLocked(j)...)
				continue
			}
		}
		byN[j.N] = append(byN[j.N], j)
	}

	for _, list := range byN {
		sort.Slice(list, func(i, k int) bool {
			if list[i].Priority != list[k].Priority {
				return list[i].Priority > list[k].Priority
			}
			return list[i].CreatedAt.Before(list[k].CreatedAt)
		})
		for idx, j := range list {
			if idx >= MaxPendingClosePerN {
				recs = append(recs, s.evictPendingCloseJobLocked(j)...)
			} else {
				all = append(all, j)
			}
		}
	}

	if len(all) > BackpressureMaxClose {
		sort.Slice(all, func(i, k int) bool {
			if all[i].Priority != all[k].Priority {
				return all[i].Priority > all[k].Priority
			}
			return all[i].CreatedAt.Before(all[k].CreatedAt)
		})
		for _, j := range all[BackpressureMaxClose:] {
			recs = append(recs, s.evictPendingCloseJobLocked(j)...)
		}
	}
	return recs
}

func (s *State) pendingV3StageCountLocked(stage string, onlyWithSeedBlob bool) int {
	cnt := 0
	for _, j := range s.V3Jobs {
		if j == nil || j.Status != "pending" || j.Stage != stage {
			continue
		}
		if onlyWithSeedBlob && j.SeedBlobHash == "" {
			continue
		}
		cnt++
	}
	return cnt
}

func (s *State) leasedV3StageCountLocked(stage, workerID string) int {
	cnt := 0
	for _, j := range s.V3Jobs {
		if j == nil || j.Status != "leased" || j.Stage != stage {
			continue
		}
		if workerID != "" && j.WorkerID != workerID {
			continue
		}
		cnt++
	}
	return cnt
}

func stageDisplayRank(st string) int {
	switch st {
	case StageSqueezeBroad:
		return 4
	case StageSqueezeRefine:
		return 3
	case StageCloseCertify:
		return 2
	case StageFamilySearch:
		return 1
	default:
		return 0
	}
}

func (s *State) activeWorkerStageLocked(workerID string) (string, int) {
	if workerID == "" {
		return "", 0
	}
	bestStage := ""
	bestN := 0
	bestRank := 0
	for _, j := range s.V3Jobs {
		if j == nil || j.Status != "leased" || j.WorkerID != workerID {
			continue
		}
		rk := stageDisplayRank(j.Stage)
		if rk > bestRank {
			bestRank = rk
			bestStage = j.Stage
			bestN = j.N
		}
	}
	if bestStage != "" {
		return bestStage, bestN
	}
	for _, j2 := range s.V2.Jobs {
		if j2 != nil && j2.Status == "leased" && j2.WorkerID == workerID {
			return "legacy_v2", j2.N
		}
	}
	return "", 0
}

func recordWorkerLayoutsLocked(wi *WorkerInfo, attempts int64, jobThroughput float64, now time.Time) {
	if wi == nil {
		return
	}
	if wi.TotalLayouts == 0 && len(wi.LayoutWindow) == 0 && attempts > 0 && jobThroughput > 0 {
		// Seed synthetic start anchor on very first report so single-report rate is immediately meaningful
		durMs := int64(math.Max(50.0, (float64(attempts)/jobThroughput)*1000.0))
		wi.LayoutWindow = append(wi.LayoutWindow, LayoutSample{
			At:           now.Add(-time.Duration(durMs) * time.Millisecond),
			TotalLayouts: 0,
		})
	} else if len(wi.LayoutWindow) == 0 {
		wi.LayoutWindow = append(wi.LayoutWindow, LayoutSample{
			At:           now,
			TotalLayouts: wi.TotalLayouts,
		})
	}
	wi.TotalLayouts += attempts
	wi.LayoutWindow = append(wi.LayoutWindow, LayoutSample{
		At:           now,
		TotalLayouts: wi.TotalLayouts,
	})

	cutoff := now.Add(-time.Duration(ThroughputWindowSec * float64(time.Second)))
	keepIdx := 0
	for keepIdx+1 < len(wi.LayoutWindow) && wi.LayoutWindow[keepIdx+1].At.Before(cutoff) {
		keepIdx++
	}
	if keepIdx > 0 {
		wi.LayoutWindow = append([]LayoutSample(nil), wi.LayoutWindow[keepIdx:]...)
	}

	if len(wi.LayoutWindow) >= 2 {
		first := wi.LayoutWindow[0]
		last := wi.LayoutWindow[len(wi.LayoutWindow)-1]
		dt := last.At.Sub(first.At).Seconds()
		if dt >= 0.25 && last.TotalLayouts >= first.TotalLayouts {
			wi.LastThroughput = float64(last.TotalLayouts-first.TotalLayouts) / math.Max(1.0, dt)
			return
		}
	}
	if jobThroughput > 0 && wi.LastThroughput <= 0 {
		wi.LastThroughput = jobThroughput
	}
}

func workerEffectiveThroughputLocked(wi *WorkerInfo, now time.Time) float64 {
	if wi == nil {
		return 0
	}
	if len(wi.LayoutWindow) >= 2 {
		cutoff := now.Add(-time.Duration(ThroughputWindowSec * float64(time.Second)))
		idx := 0
		for idx+1 < len(wi.LayoutWindow) && wi.LayoutWindow[idx+1].At.Before(cutoff) {
			idx++
		}
		first := wi.LayoutWindow[idx]
		last := wi.LayoutWindow[len(wi.LayoutWindow)-1]
		if now.Sub(last.At).Seconds() > ThroughputWindowSec*1.5 {
			return 0
		}
		dt := now.Sub(first.At).Seconds()
		if dt >= 0.5 && last.TotalLayouts >= first.TotalLayouts {
			return float64(last.TotalLayouts-first.TotalLayouts) / math.Max(1.0, dt)
		}
	}
	if !wi.LastSeen.IsZero() && now.Sub(wi.LastSeen).Seconds() > 60.0 {
		return 0
	}
	return wi.LastThroughput
}

func (s *State) fleetCapabilitiesLocked(now time.Time) (hasHighFP64 bool, activeGPUs int, activeCPUs int) {
	for _, wi := range s.V2.Workers {
		if wi == nil || !workerOnline(wi, now) {
			continue
		}
		if wi.Capabilities != nil {
			hasGPU := wi.Capabilities.Backend == "cuda" || wi.Capabilities.Backend == "metal" || wi.Capabilities.Backend == "mps"
			if hasGPU {
				activeGPUs++
			}
			if wi.Capabilities.SupportsFP64 && wi.Capabilities.FP64TFLOPS >= HighFP64ThresholdTFLOP && hasRole(wi.Capabilities.Roles, StageSqueezeRefine) {
				hasHighFP64 = hasHighFP64 || normalizeCapabilities(wi.Capabilities, wi.DeviceType).FP64TFLOPS >= HighFP64ThresholdTFLOP
			}
			for _, r := range wi.Capabilities.Roles {
				if r == StageCloseCertify || r == StageFamilySearch {
					activeCPUs++
					break
				}
			}
		} else if strings.Contains(strings.ToUpper(wi.DeviceType), "A100") ||
			strings.Contains(strings.ToUpper(wi.DeviceType), "H100") ||
			strings.Contains(strings.ToUpper(wi.DeviceType), "L4") ||
			strings.Contains(strings.ToUpper(wi.DeviceType), "T4") {
			activeGPUs++
			if strings.Contains(strings.ToUpper(wi.DeviceType), "A100") || strings.Contains(strings.ToUpper(wi.DeviceType), "H100") {
				hasHighFP64 = true
			}
		}
	}
	return
}

func normalizeCapabilities(caps *WorkerCapabilities, deviceType string) WorkerCapabilities {
	var out WorkerCapabilities
	if caps != nil {
		out = *caps
	}
	if out.Backend == "" {
		dt := strings.ToUpper(deviceType)
		if strings.Contains(dt, "A100") || strings.Contains(dt, "H100") || strings.Contains(dt, "L4") || strings.Contains(dt, "T4") || strings.Contains(dt, "RTX") || strings.Contains(dt, "CUDA") {
			out.Backend = "cuda"
			out.SupportsFP64 = true
			if strings.Contains(dt, "A100") {
				out.FP64TFLOPS = 9.7
				out.VRAMGB = 40.0
			} else if strings.Contains(dt, "H100") {
				out.FP64TFLOPS = 34.0
				out.VRAMGB = 80.0
			} else if strings.Contains(dt, "L4") {
				out.FP64TFLOPS = 0.38
				out.VRAMGB = 24.0
			} else if strings.Contains(dt, "T4") {
				out.FP64TFLOPS = 0.25
				out.VRAMGB = 16.0
			} else {
				out.FP64TFLOPS = 0.55
				out.VRAMGB = 12.0
			}
		} else if strings.Contains(dt, "MPS") {
			out.Backend = "mps"
			out.SupportsFP64 = false
		} else {
			out.Backend = "cpu"
			out.SupportsFP64 = true
		}
	}
	// Old CUDA clients mapped every SM 9+ card (including GeForce) to H100.
	if out.Backend == "cuda" && out.FP64TFLOPS == 34 && strings.Contains(strings.ToUpper(out.DeviceName+" "+deviceType), "RTX") {
		out.FP64TFLOPS = out.FP32TFLOPS / 64
	}
	if out.Backend == "mps" {
		out.SupportsFP64 = false
		out.FP64TFLOPS = 0
	}
	if len(out.Roles) == 0 {
		switch out.Backend {
		case "cuda", "metal":
			if out.FP64TFLOPS >= HighFP64ThresholdTFLOP {
				out.Roles = []string{StageSqueezeRefine, StageSqueezeBroad}
			} else {
				out.Roles = []string{StageSqueezeBroad, StageSqueezeRefine}
			}
		case "mps":
			out.Roles = []string{StageSqueezeBroad}
		default:
			out.Roles = []string{StageCloseCertify, StageFamilySearch}
		}
	}
	if out.MinN <= 0 {
		out.MinN = 1
	}
	if out.MaxN <= 0 || out.MaxN > 1000 {
		out.MaxN = 1000
	}
	return out
}

func hasRole(roles []string, target string) bool {
	for _, r := range roles {
		if r == target {
			return true
		}
	}
	return false
}

func (s *State) reclaimExpiredLocked(now time.Time) int {
	reclaimed := 0
	var recs []walRecord

	for _, j := range s.V2.Jobs {
		if j != nil && j.Status == "leased" && !j.ExpiresAt.IsZero() && now.After(j.ExpiresAt) {
			// Skip if currently bridged by a still-active v3 lease; otherwise reclaim both
			j.LastExpiredWorker = j.WorkerID
			j.Status = "pending"
			j.LeaseID = ""
			j.WorkerID = ""
			j.ExpiresAt = time.Time{}
			j.RequeueCount++
			s.V2.TotalRequeues++
			reclaimed++
			cp := *j
			recs = append(recs, walRecord{Op: "v2_job_upsert", V2Job: &cp})
		}
	}

	for id, j := range s.V3Jobs {
		if j != nil && j.Status == "leased" && !j.ExpiresAt.IsZero() && now.After(j.ExpiresAt) {
			s.V2.TotalRequeues++
			reclaimed++
			if j.Stage == StageSqueezeRefine && len(j.InputItems) > 0 {
				// Return aggregated items back to RefineBuffer[n] for clean re-batching
				s.returnItemsToRefineBufferLocked(j.N, j.InputItems)
				delete(s.V3Jobs, id)
				recs = append(recs,
					walRecord{Op: "v3_job_delete", ID: id},
					walRecord{Op: "refine_buf_set", N: j.N, Refine: append([]CandidateItem(nil), s.RefineBuffer[j.N]...)},
				)
				continue
			}
			if j.ParentV2ID != "" {
				// Parent V2Job was already reset above (shared expiry); drop transient v3 wrapper
				delete(s.V3Jobs, id)
				recs = append(recs, walRecord{Op: "v3_job_delete", ID: id})
				continue
			}
			j.LastExpiredWorker = j.WorkerID
			j.Status = "pending"
			j.LeaseID = ""
			j.WorkerID = ""
			j.TokenID = ""
			j.session = nil
			j.ShortLease = false
			j.ExpiresAt = time.Time{}
			j.RequeueCount++
			cp := *j
			recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cp})
		}
	}

	if reclaimed > 0 {
		rq := s.V2.TotalRequeues
		recs = append(recs, walRecord{Op: "counters_set", Requeue: &rq})
	}
	if pruneRecs := s.pruneStaleCloseQueueLocked(); len(pruneRecs) > 0 {
		recs = append(recs, pruneRecs...)
	}
	if len(recs) > 0 {
		s.appendWalBatchLocked(recs...)
	}
	return reclaimed
}

func (s *State) releaseLeaseLocked(leaseID, workerID string, now time.Time) bool {
	if leaseID == "" {
		return false
	}
	if j3 := s.findLeasedV3JobLocked(leaseID); j3 != nil {
		if workerID != "" && j3.WorkerID != "" && j3.WorkerID != workerID {
			return false
		}
		var recs []walRecord
		if j3.ParentV2ID != "" {
			if j2 := s.V2.Jobs[j3.ParentV2ID]; j2 != nil && j2.Status == "leased" {
				j2.Status = "pending"
				j2.LeaseID = ""
				j2.WorkerID = ""
				j2.ExpiresAt = time.Time{}
				cp2 := *j2
				recs = append(recs, walRecord{Op: "v2_job_upsert", V2Job: &cp2})
			}
			delete(s.V3Jobs, j3.ID)
			recs = append(recs, walRecord{Op: "v3_job_delete", ID: j3.ID})
		} else if j3.Stage == StageSqueezeRefine && len(j3.InputItems) > 0 {
			s.returnItemsToRefineBufferLocked(j3.N, j3.InputItems)
			delete(s.V3Jobs, j3.ID)
			recs = append(recs,
				walRecord{Op: "v3_job_delete", ID: j3.ID},
				walRecord{Op: "refine_buf_set", N: j3.N, Refine: append([]CandidateItem(nil), s.RefineBuffer[j3.N]...)},
			)
		} else {
			if j3.Stage == StageCloseCertify {
				for _, it := range j3.InputItems {
					if br := s.getBasinLocked(j3.N, it.GraphHash); br != nil && br.Status == BasinClosing {
						br.Status = BasinRefined
						cpB := *br
						recs = append(recs, walRecord{Op: "basin_upsert", N: j3.N, Basin: &cpB})
					}
				}
			}
			j3.Status = "pending"
			j3.session = nil
			j3.ShortLease = false
			j3.LeaseID = ""
			j3.WorkerID = ""
			j3.TokenID = ""
			j3.ExpiresAt = time.Time{}
			cp3 := *j3
			recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cp3})
		}
		if wi, ok := s.V2.Workers[workerID]; ok && wi != nil {
			wi.ActiveStage, wi.ActiveN = s.activeWorkerStageLocked(workerID)
			wi.LastSeen = now
			cpW := *wi
			recs = append(recs, walRecord{Op: "worker_set", Worker: &cpW})
		}
		s.appendWalBatchLocked(recs...)
		return true
	}

	for _, j2 := range s.V2.Jobs {
		if j2 != nil && j2.LeaseID == leaseID && j2.Status == "leased" {
			if workerID != "" && j2.WorkerID != "" && j2.WorkerID != workerID {
				return false
			}
			j2.Status = "pending"
			j2.LeaseID = ""
			j2.WorkerID = ""
			j2.ExpiresAt = time.Time{}
			cp2 := *j2
			s.appendWalLocked(walRecord{Op: "v2_job_upsert", V2Job: &cp2})
			return true
		}
	}
	return false
}

func (s *State) findLeasedV3JobLocked(leaseID string) *V3Job {
	if leaseID == "" {
		return nil
	}
	for _, j := range s.V3Jobs {
		if j != nil && j.LeaseID == leaseID && j.Status == "leased" {
			return j
		}
	}
	return nil
}

func (s *State) returnItemsToRefineBufferLocked(n int, items []CandidateItem) {
	buf := s.RefineBuffer[n]
	existing := make(map[string]int, len(buf))
	for i, it := range buf {
		existing[it.GraphHash] = i
	}
	for _, it := range items {
		if br := s.getBasinLocked(n, it.GraphHash); br != nil && (br.Status == BasinClosed || br.Status == BasinCertified) {
			continue
		}
		if idx, has := existing[it.GraphHash]; has {
			if it.L < buf[idx].L {
				buf[idx] = it
			}
		} else {
			existing[it.GraphHash] = len(buf)
			buf = append(buf, it)
		}
	}
	sort.Slice(buf, func(i, j int) bool { return buf[i].L < buf[j].L })
	if len(buf) > 512 {
		buf = buf[:512]
	}
	s.RefineBuffer[n] = buf
}

func (s *State) getBasinLocked(n int, hash string) *BasinRecord {
	if hash == "" {
		return nil
	}
	if m := s.Basins[n]; m != nil {
		return m[hash]
	}
	return nil
}

func (s *State) upsertBasinLocked(n int, hash, status string, L float64, blobHash, family, workerID string, now time.Time) (*BasinRecord, bool) {
	family = normalizeFamilyName(family)
	if hash == "" {
		hash = fmt.Sprintf("%s_%.9f", family, L)
	}
	if s.Basins[n] == nil {
		s.Basins[n] = map[string]*BasinRecord{}
	}
	br, exists := s.Basins[n][hash]
	isNew := !exists
	if !exists {
		br = &BasinRecord{
			GraphHash: hash,
			Status:    status,
			BestL:     L,
			BlobHash:  blobHash,
			Family:    family,
			WorkerID:  workerID,
			Hits:      1,
			UpdatedAt: now,
		}
		s.Basins[n][hash] = br
		s.Dedup.TotalBasins++
		if status == BasinClosed || status == BasinCertified {
			s.Dedup.ClosedBasins++
		}
		if len(s.Basins[n]) > MaxBasinsPerN+128 {
			if dropped := s.pruneBasinsForNLocked(n, MaxBasinsPerN); dropped > 0 {
				s.recomputeDedupCountsLocked()
			}
		}
		return br, true
	}

	br.Hits++
	br.UpdatedAt = now
	wasClosed := br.Status == BasinClosed || br.Status == BasinCertified
	if basinRank(status) > basinRank(br.Status) {
		br.Status = status
	}
	if L > 0 && (br.BestL <= 0 || L < br.BestL) {
		br.BestL = L
		if blobHash != "" {
			br.BlobHash = blobHash
		}
	} else if br.BlobHash == "" && blobHash != "" {
		br.BlobHash = blobHash
	}
	nowClosed := br.Status == BasinClosed || br.Status == BasinCertified
	if !wasClosed && nowClosed {
		s.Dedup.ClosedBasins++
	}
	return br, isNew
}

func (s *State) enqueueCloseCertifyLocked(n int, mainL float64, items []CandidateItem, now time.Time) []*V3Job {
	if len(items) == 0 {
		return nil
	}
	var created []*V3Job
	// Chunk 1-2 items per close_certify job so 16-32 CPU cores execute in parallel with fast turnaround
	chunkSize := 2
	if n >= 500 {
		chunkSize = 1
	}
	for i := 0; i < len(items); i += chunkSize {
		end := i + chunkSize
		if end > len(items) {
			end = len(items)
		}
		slice := append([]CandidateItem(nil), items[i:end]...)
		bestItemL := slice[0].L
		for _, it := range slice[1:] {
			if it.L < bestItemL {
				bestItemL = it.L
			}
		}
		prio := 220.0
		if mainL > 0 {
			// Strongly prioritize strict improvements and sub-2mm near-misses ahead of distant tail basins
			gap := bestItemL - mainL
			if gap < 0 {
				prio += 200.0 + math.Min(150.0, (-gap)*5000.0)
			} else if gap <= 0.002 {
				prio += 80.0 + (0.002-gap)*30000.0
			} else {
				prio += math.Max(-40.0, math.Min(60.0, (-gap)*800.0))
			}
		}
		id := fmt.Sprintf("v3_close_n%04d_%s", n, randHex(5))
		j := &V3Job{
			ID:         id,
			Stage:      StageCloseCertify,
			N:          n,
			Family:     slice[0].Family,
			Priority:   math.Round(prio*1000) / 1000,
			MainL:      mainL,
			InputItems: slice,
			CreatedAt:  now,
			Status:     "pending",
		}
		s.V3Jobs[id] = j
		s.V3JobOrder = append(s.V3JobOrder, id)
		created = append(created, j)
	}
	return created
}

// ingestCandidatesLocked merges reported candidates into Elites, CertifiedWins, Basins, and downstream queues.
func (s *State) ingestCandidatesLocked(
	n int,
	defaultFamily string,
	stage string,
	workerID string,
	candidates []EliteCandidate,
	inputHashes []string,
	now time.Time,
) (acceptedElites int, newWins int, downstreamJobs int, uniqueNewBasins int, walRecs []walRecord) {
	defaultFamily = normalizeFamilyName(defaultFamily)
	mainL := s.mainLForLocked(n)
	prevBestL, hadBest := s.BestL[n]
	pool := s.V2.Elites[n]
	elitesDirty := false

	// If this was a close_certify job, mark all input pre-close hashes as closed so they never re-queue.
	if stage == StageCloseCertify {
		for _, ih := range inputHashes {
			if ih == "" {
				continue
			}
			br, _ := s.upsertBasinLocked(n, ih, BasinClosed, 0, "", defaultFamily, workerID, now)
			cpB := *br
			walRecs = append(walRecs, walRecord{Op: "basin_upsert", N: n, Basin: &cpB})
		}
	}

	var toClose []CandidateItem
	refineDirty := false
	admittedStage1 := 0

	for idx := range candidates {
		c := candidates[idx]
		c.N = n
		c.WorkerID = workerID
		c.Family = normalizeFamilyName(c.Family)
		if c.Family == "" {
			c.Family = defaultFamily
		}
		if c.Stage == "" {
			c.Stage = stage
		}
		if c.GraphHash == "" {
			c.GraphHash = fmt.Sprintf("%s_%.9f", c.Family, c.L)
		}
		if c.CoordsB64 != "" && c.BlobHash == "" {
			if h, err := s.Blobs.PutCoordsB64(n, c.CoordsB64); err == nil {
				c.BlobHash = h
			}
		}
		if c.BlobHash != "" && !s.Blobs.Has(c.BlobHash) {
			continue
		}
		c.CoordsB64 = ""
		c.UpdatedAt = now.Format(time.RFC3339)

		isCertified := c.BeatsMain && c.CertifiedLiteral != "" && c.CertifiedPandas != "" && c.CSVText != ""
		isClosed := stage == StageCloseCertify || c.Closed || isCertified || (stage == "legacy_v2" && math.Abs(c.L-c.RawL) > 1e-11)
		c.Closed = isClosed

		bStatus := BasinRaw
		switch {
		case isCertified:
			bStatus = BasinCertified
		case isClosed:
			bStatus = BasinClosed
		case stage == StageSqueezeRefine || stage == "legacy_v2":
			bStatus = BasinRefined
		case stage == StageSqueezeBroad:
			bStatus = BasinRaw
		}

		prevBasin := s.getBasinLocked(n, c.GraphHash)
		var prevBasinStatus string
		var prevBasinL float64
		if prevBasin != nil {
			prevBasinStatus = prevBasin.Status
			prevBasinL = prevBasin.BestL
		}

		br, isNew := s.upsertBasinLocked(n, c.GraphHash, bStatus, c.L, c.BlobHash, c.Family, workerID, now)
		if isNew {
			uniqueNewBasins++
		}
		cpB := *br
		walRecs = append(walRecs, walRecord{Op: "basin_upsert", N: n, Basin: &cpB})

		// Stage 1 (squeeze_broad) outputs feed RefineBuffer rather than polluting top float64 Elites
		if stage == StageSqueezeBroad && !isClosed {
			if admittedStage1 >= 6 {
				continue
			}
			alreadyHandled := prevBasinStatus != "" &&
				(basinRank(prevBasinStatus) >= basinRank(BasinRefining)) &&
				(prevBasinL > 0 && c.L >= prevBasinL-1e-4)
			if alreadyHandled {
				s.Dedup.SkippedRefineDups++
				continue
			}
			cutoff := s.stage1RefineCutoffLocked(n, mainL)
			if c.BlobHash != "" && (c.L <= cutoff || (mainL <= 0 && len(s.V2.Elites[n]) < 3)) {
				admittedStage1++
				br.Status = BasinRefining
				cpB2 := *br
				walRecs = append(walRecs, walRecord{Op: "basin_upsert", N: n, Basin: &cpB2})
				s.returnItemsToRefineBufferLocked(n, []CandidateItem{{
					BlobHash:  c.BlobHash,
					GraphHash: c.GraphHash,
					Family:    c.Family,
					Genome:    c.Genome,
					L:         c.L,
					RawL:      c.RawL,
					MinGap:    c.MinGap,
					Enqueued:  now.Unix(),
				}})
				refineDirty = true
				downstreamJobs++
			}
			continue
		}

		// Merge Stage 2 / Closed / Legacy v2 candidates into shared per-n Elite Pool
		csvKeep := c.CSVText
		cStored := stripEliteForStorage(c)

		replaced := false
		duplicateWorse := false
		for pIdx := range pool {
			if pool[pIdx].GraphHash == cStored.GraphHash {
				if cStored.L < pool[pIdx].L-1e-12 || (cStored.Closed && !pool[pIdx].Closed && cStored.L <= pool[pIdx].L+1e-9) {
					pool[pIdx] = cStored
					replaced = true
					elitesDirty = true
				} else {
					duplicateWorse = true
				}
				break
			}
		}
		if !replaced && !duplicateWorse {
			pool = append(pool, cStored)
			acceptedElites++
			elitesDirty = true
		} else if replaced {
			acceptedElites++
		}

		// Track dual-certified strict wins
		if isCertified {
			cur, has := s.V2.CertifiedWins[n]
			if !has || c.L < cur.L-1e-12 {
				_ = s.Blobs.PutCertifiedCSV(n, csvKeep)
				winMem := cStored
				winMem.CSVText = csvKeep
				s.V2.CertifiedWins[n] = winMem
				winDisk := cStored
				walRecs = append(walRecs, walRecord{Op: "win_set", N: n, Win: &winDisk})
				newWins++
				s.Events.Publish(now, "win_certified", n, map[string]any{
					"n":          n,
					"L_literal":  c.CertifiedLiteral,
					"L_pandas":   c.CertifiedPandas,
					"delta_mm":   c.DeltaMM,
					"family":     c.Family,
					"worker_id":  workerID,
					"blob_hash":  c.BlobHash,
					"graph_hash": c.GraphHash,
				})
			}
		}

		// Enqueue unclosed competitive Stage 2 / legacy_v2 survivors into CPU close_certify
		// (priority-evicting stale low-priority tail jobs when the queue is full instead of dropping fresh winners!)
		if !isClosed && c.BlobHash != "" {
			alreadyClosingOrClosed := prevBasinStatus == BasinClosing || prevBasinStatus == BasinClosed || prevBasinStatus == BasinCertified
			if alreadyClosingOrClosed && (prevBasinL > 0 && c.L >= prevBasinL-1e-6) {
				s.Dedup.SkippedCloseDups++
			} else {
				pendClose := s.pendingV3StageCountLocked(StageCloseCertify, false)
				if s.isCloseCandidateCompetitiveLocked(n, c.L, pendClose) {
					br.Status = BasinClosing
					cpB3 := *br
					walRecs = append(walRecs, walRecord{Op: "basin_upsert", N: n, Basin: &cpB3})
					toClose = append(toClose, CandidateItem{
						BlobHash:  c.BlobHash,
						GraphHash: c.GraphHash,
						Family:    c.Family,
						Genome:    c.Genome,
						L:         c.L,
						RawL:      c.RawL,
						MinGap:    c.MinGap,
						Enqueued:  now.Unix(),
					})
				}
			}
		}

		if isClosed {
			s.Events.Publish(now, "basin_closed", n, map[string]any{
				"n":          n,
				"graph_hash": c.GraphHash,
				"best_L":     c.L,
				"blob_hash":  c.BlobHash,
				"family":     c.Family,
			})
		}
	}

	if refineDirty {
		walRecs = append(walRecs, walRecord{
			Op:     "refine_buf_set",
			N:      n,
			Refine: append([]CandidateItem(nil), s.RefineBuffer[n]...),
		})
	}

	if len(toClose) > 0 {
		sort.Slice(toClose, func(i, j int) bool { return toClose[i].L < toClose[j].L })
		if len(toClose) > 4 {
			toClose = toClose[:4]
		}
		jobs := s.enqueueCloseCertifyLocked(n, mainL, toClose, now)
		for _, cj := range jobs {
			cpJ := *cj
			walRecs = append(walRecs, walRecord{Op: "v3_job_upsert", V3Job: &cpJ})
			downstreamJobs++
		}
	}

	if len(toClose) > 0 || stage == StageCloseCertify {
		if pruneRecs := s.pruneStaleCloseQueueLocked(); len(pruneRecs) > 0 {
			walRecs = append(walRecs, pruneRecs...)
		}
	}

	if elitesDirty {
		sort.Slice(pool, func(i, j int) bool { return pool[i].L < pool[j].L })
		if len(pool) > MaxElitesPerN {
			pool = pool[:MaxElitesPerN]
		}
		s.V2.Elites[n] = pool
		if len(pool) > 0 {
			if !hadBest || pool[0].L < prevBestL {
				s.BestL[n] = pool[0].L
			}
		}
		walRecs = append(walRecs, walRecord{
			Op:     "elites_set",
			N:      n,
			Elites: stripPoolForStorage(pool),
			BestL:  s.BestL[n],
		})

		if len(pool) > 0 && acceptedElites > 0 {
			top := pool[0]
			s.Events.Publish(now, "elite_improved", n, map[string]any{
				"n":          n,
				"L":          top.L,
				"family":     top.Family,
				"graph_hash": top.GraphHash,
				"blob_hash":  top.BlobHash,
				"closed":     top.Closed,
				"worker_id":  top.WorkerID,
			})
			if !hadBest || top.L < prevBestL-1e-12 {
				s.Events.Publish(now, "best_updated", n, map[string]any{
					"n":       n,
					"best_L":  top.L,
					"main_L":  mainL,
					"gap_mm":  (top.L - mainL) * 1000.0,
					"closed":  top.Closed,
					"family":  top.Family,
					"blob_id": top.BlobHash,
				})
			}
		}
	}

	dd := s.Dedup
	walRecs = append(walRecs, walRecord{Op: "counters_set", Dedup: &dd})
	return
}

func (s *State) updateBanditLocked(n int, family string, bestL float64, wallSec float64, feasible int64, uniqueBasins int, newWins int) *BanditArm {
	family = normalizeFamilyName(family)
	if family == "" {
		family = "unknown"
	}
	tier := "general"
	mainL := s.mainLForLocked(n)
	if tm := s.Targets[n]; tm != nil && tm.Tier != "" {
		tier = tm.Tier
		if tm.MainL > 0 {
			mainL = tm.MainL
		}
	} else if mainL > 0 {
		tier = inferTier(n, mainL)
	}

	key := tier + ":" + family
	arm, ok := s.Bandit[key]
	if !ok {
		arm = &BanditArm{
			Key:           key,
			Tier:          tier,
			Family:        family,
			BestGapToMain: 999.0,
		}
		s.Bandit[key] = arm
	}
	arm.Pulls++
	arm.WallSec += wallSec
	arm.FeasibleCount += feasible
	arm.UniqueBasins += uniqueBasins
	arm.Wins += newWins

	reward := 0.12 * math.Min(1.0, float64(uniqueBasins)/4.0)
	if newWins > 0 {
		reward += 2.5 * float64(newWins)
	}
	if mainL > 0 && bestL > 0 && !math.IsInf(bestL, 0) && !math.IsNaN(bestL) {
		gap := bestL - mainL
		if gap < arm.BestGapToMain {
			arm.BestGapToMain = gap
		}
		if gap < -1e-7 {
			// Strong reward for real strict improvements over main!
			reward += 1.8 + math.Min(1.8, (-gap*1000.0)/2.0)
		} else if gap <= 1e-7 {
			// Discount trivial exact ties with main[n] so copying main cannot hijack 90%+ of fleet UCB pulls
			reward += 0.15
		} else {
			// Reward genuine near-misses (< 5mm), decaying quickly for distant basins
			reward += 0.52 * math.Exp(-gap/0.010)
		}
		// Penalize trivial integer-wall ties/collapses (L >= k - 1e-7) so UCB only rewards sub-integer breakthroughs!
		k := math.Ceil(math.Sqrt(float64(n)))
		if bestL >= k-1e-7 && math.Abs(bestL-k) < 0.03 {
			reward *= 0.18
		}
	} else if feasible > 0 {
		reward += 0.25
	}
	arm.RewardSum += reward
	return arm
}

func (s *State) pickAutoTargetAndFamilyLocked(stage string, caps WorkerCapabilities, famAllow map[string]bool) (*TargetMeta, string, int64) {
	if len(s.Targets) == 0 {
		return nil, "", 0
	}
	totalBanditPulls := 1
	tierPulls := map[string]int{}
	for _, arm := range s.Bandit {
		if arm != nil {
			totalBanditPulls += arm.Pulls
			tierPulls[arm.Tier] += arm.Pulls
		}
	}
	logTotal := math.Log(float64(totalBanditPulls) + 1.0)

	var bestTM *TargetMeta
	bestFam := ""
	bestScore := math.Inf(-1)

	for _, tm := range s.Targets {
		if tm == nil || tm.N < caps.MinN || tm.N > caps.MaxN {
			continue
		}
		nScore := tm.BasePriority - 2.6*math.Log1p(float64(tm.CompletedJobs)) - 1.0*float64(tm.WaveCursor)
		// Prefer completing partial same-n GPU batches before spreading six
		// more layouts over another target. Keep the fairness penalty intact.
		if stage == StageSqueezeBroad && caps.SplitPool {
			if count := len(s.RefineBuffer[tm.N]); count > 0 && count < DefaultRefineMinBatch {
				nScore += 8 * float64(count) / float64(DefaultRefineMinBatch)
			}
		}
		// Intensify near-miss targets & neighbors of recent wins; cool off exact-tie dead targets!
		if bl, ok := s.BestL[tm.N]; ok && tm.MainL > 0 {
			gap := bl - tm.MainL
			if gap > 1e-7 && gap <= 0.010 {
				nScore += 15.0 * (1.0 - gap/0.010)
			} else if gap < -1e-7 {
				// Already beating main: keep slight polish urgency for deeper wins
				nScore += 5.0
			} else if math.Abs(gap) <= 1e-7 && tm.CompletedJobs >= 8 {
				// Repeatedly tying main with no breakthrough: shift compute to fresher/higher-n targets
				nScore -= 6.0
			}
		}
		// Neighbor win cascade boost (empirical wins cluster around n±1, n±2!)
		for _, dn := range []int{-2, -1, 1, 2} {
			if _, hasWin := s.V2.CertifiedWins[tm.N+dn]; hasWin {
				nScore += 10.0
				break
			}
		}
		// Hardware VRAM affinity (only bias low-VRAM <6GB cards toward smaller n; 11-12GB cards handle n<=1000 at full speed)
		if stage == StageSqueezeBroad && (caps.Backend == "cuda" || caps.Backend == "metal") {
			if caps.VRAMGB >= 20.0 && tm.N >= 250 {
				nScore += 4.0
			} else if caps.VRAMGB > 0 && caps.VRAMGB < 6.0 && tm.N <= 450 {
				nScore += 6.0
			}
		}

		var candFams []string
		if len(tm.Families) > 0 {
			for _, tf := range tm.Families {
				addUniqueStr(&candFams, normalizeFamilyName(tf))
			}
			for _, mf := range DefaultMotifFamilies {
				addUniqueStr(&candFams, mf)
			}
		} else {
			candFams = append(candFams, DefaultMotifFamilies...)
		}
		if len(famAllow) > 0 {
			for f := range famAllow {
				if f != "cross_elite_graft" || s.canCrossEliteGraftLocked(tm.N) {
					addUniqueStr(&candFams, f)
				}
			}
		}
		if s.canCrossEliteGraftLocked(tm.N) {
			addUniqueStr(&candFams, "cross_elite_graft")
		}

		tPulls := tierPulls[tm.Tier]
		for _, fam := range candFams {
			if len(famAllow) > 0 && !famAllow[fam] {
				continue
			}
			key := tm.Tier + ":" + fam
			arm := s.Bandit[key]
			ucb := 0.55 // optimistic prior for unexplored (tier, family)
			famPulls := 0
			if arm != nil && arm.Pulls > 0 {
				famPulls = arm.Pulls
				mean := arm.RewardSum / float64(arm.Pulls)
				ucb = mean + 0.55*math.Sqrt(logTotal/float64(arm.Pulls+1))
			} else {
				ucb += 0.55 * math.Sqrt(logTotal)
			}
			// Floor diversity bonus: prevent any active topology-changing operator from being locked out (<8% tier share)
			if tPulls >= 20 && float64(famPulls) < 0.08*float64(tPulls) {
				ucb += 0.35
			}
			recBonus := 0.0
			for _, rf := range tm.Families {
				if rf == fam {
					recBonus = 4.0
					break
				}
			}
			if fam == "cross_elite_graft" {
				recBonus = 4.5
			} else if stage == StageFamilySearch && (fam == "soft_triple_konig" || fam == "dual_axis_konig") {
				recBonus += 3.5
			}
			score := nScore + ucb*12.0 + recBonus
			if score > bestScore || (score == bestScore && (bestTM == nil || tm.N < bestTM.N)) {
				bestScore = score
				bestTM = tm
				bestFam = fam
			}
		}
	}

	if bestTM == nil {
		return nil, "", 0
	}
	s.NextAutoSeed++
	bestTM.WaveCursor++
	return bestTM, bestFam, s.NextAutoSeed
}

func (s *State) canCrossEliteGraftLocked(n int) bool {
	if len(s.V2.Elites[n]) >= 2 {
		return true
	}
	if len(s.V2.Elites[n]) >= 1 && s.BaselineBlobs[n] != "" {
		return true
	}
	total := len(s.V2.Elites[n])
	if total == 0 && s.BaselineBlobs[n] != "" {
		total = 1
	}
	for dn := -2; dn <= 2; dn++ {
		if dn == 0 {
			continue
		}
		if len(s.V2.Elites[n+dn]) > 0 || s.BaselineBlobs[n+dn] != "" {
			total++
			if total >= 2 {
				return true
			}
		}
	}
	return false
}

// leaseV3JobLocked assigns the highest-value hardware-matched staged job to a v3 worker.
func (s *State) leaseV3JobLocked(
	workerID string,
	tokenID string,
	caps WorkerCapabilities,
	famAllow map[string]bool,
	ttlSec int,
	allowAutoWave bool,
	now time.Time,
) (*V3Job, []walRecord) {
	var recs []walRecord
	hasHighFP64, activeGPUs, _ := s.fleetCapabilitiesLocked(now)

	// Compare runnable batches, not layouts. Keep close work eligible even
	// when seed production is throttled. Never block both consumers.
	split := caps.SplitPool && s.PoolGap > 0
	gap := 0
	pauseBroad := false
	if split {
		gap = s.pendingV3StageCountLocked(StageSqueezeBroad, false) + s.pendingRefineBatchesLocked() -
			s.pendingV3StageCountLocked(StageCloseCertify, false) - s.pendingV3StageCountLocked(StageFamilySearch, false)
		if caps.Backend == "cpu" {
			if caps.CPUCores < 1 || s.leasedV3StageCountLocked(StageFamilySearch, workerID)+
				s.leasedV3StageCountLocked(StageCloseCertify, workerID) >= caps.CPUCores {
				return nil, nil
			}
		} else if gap <= -s.PoolGap && s.pendingV3StageCountLocked(StageCloseCertify, false) > 0 {
			pauseBroad = true
		}
	}

	inNRange := func(n int) bool {
		return n >= caps.MinN && n <= caps.MaxN
	}

	leaseExistingV3 := func(j *V3Job) *V3Job {
		j.session = nil
		j.ShortLease = false
		j.Status = "leased"
		j.LeaseID = "ls3_" + randHex(8)
		j.WorkerID = workerID
		j.TokenID = tokenID
		j.LeasedAt = now
		j.ExpiresAt = now.Add(time.Duration(ttlSec) * time.Second)
		cp := *j
		recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cp})
		return j
	}

	// 1. StageCloseCertify (highest priority: turn refined basins into certified wins, with gentle aging so valid jobs never starve)
	if hasRole(caps.Roles, StageCloseCertify) {
		// The lease handler already pruned stale work in reclaimExpiredLocked
		// under this same lock, including after a long poll wakes up.
		var picked *V3Job
		pickedScore := math.Inf(-1)
		for _, id := range s.V3JobOrder {
			j := s.V3Jobs[id]
			if j == nil || j.Status != "pending" || j.Stage != StageCloseCertify || !inNRange(j.N) || s.reserved[id] != nil {
				continue
			}
			ageBoost := 0.0
			if !j.CreatedAt.IsZero() && now.After(j.CreatedAt) {
				ageBoost = math.Min(45.0, now.Sub(j.CreatedAt).Seconds()*0.15)
			}
			sc := j.Priority + ageBoost
			if picked == nil || sc > pickedScore {
				picked = j
				pickedScore = sc
			}
		}
		if picked != nil {
			return leaseExistingV3(picked), recs
		}
	}

	// 2. StageSqueezeRefine (aggregate Stage 1 survivors into full FP64 batches; on FP32-dominant GPUs,
	// interleave at least 2 high-throughput Stage-1 broad batches per Stage-2 refine batch unless buffer is deep)
	if hasRole(caps.Roles, StageSqueezeRefine) && caps.SupportsFP64 && caps.Backend != "mps" {
		totalRef := s.totalRefineItemsLocked()
		isHighFP64 := caps.FP64TFLOPS >= HighFP64ThresholdTFLOP
		alsoDoesBroad := hasRole(caps.Roles, StageSqueezeBroad)
		wi := s.V2.Workers[workerID]
		broadStreak := 0
		if wi != nil {
			broadStreak = wi.GpuBroadStreak
		}
		interleaveAllow := isHighFP64 || !alsoDoesBroad || totalRef >= 512 || broadStreak >= 2 ||
			(s.pendingV3StageCountLocked(StageSqueezeBroad, false) == 0 && !allowAutoWave && !s.AutoWave)
		canRouteFP64 := isHighFP64 || !hasHighFP64 || totalRef > 1024 || !alsoDoesBroad
		if totalRef > 0 {
			maxB := DefaultRefineMaxBatch
			if b, ok := caps.PreferredBatch[StageSqueezeRefine]; ok && b > 0 {
				maxB = b
			} else if caps.Backend == "cpu" {
				maxB = 12
			} else if caps.VRAMGB > 0 && caps.VRAMGB < 20 {
				maxB = 64
			}
			minB := DefaultRefineMinBatch
			if minB > maxB {
				minB = maxB
			}

			bestN := 0
			bestRefineScore := math.Inf(-1)
			var oldestOverdue float64
			for n, items := range s.RefineBuffer {
				if len(items) == 0 || !inNRange(n) {
					continue
				}
				oldest := items[0].Enqueued
				for _, it := range items[1:] {
					if it.Enqueued > 0 && (oldest == 0 || it.Enqueued < oldest) {
						oldest = it.Enqueued
					}
				}
				ageSec := 0.0
				if oldest > 0 {
					ageSec = float64(now.Unix() - oldest)
				}
				// An overdue group can use any compatible device, even when a
				// dedicated accelerator is online or the broad streak is short.
				limit := DefaultRefineMaxWaitS
				// Give a dedicated FP64 accelerator first refusal.
				if !canRouteFP64 {
					limit += 4
				}
				overdue := ageSec >= limit
				if !overdue && (pauseBroad || !canRouteFP64 || !interleaveAllow || (len(items) < minB && alsoDoesBroad)) {
					continue
				}
				mainL := s.mainLForLocked(n)
				score := float64(len(items))*0.5 + ageSec*0.8
				if mainL > 0 {
					score += (mainL - items[0].L) * 200.0
				}
				if overdue && ageSec > oldestOverdue {
					oldestOverdue = ageSec
					bestRefineScore = math.Inf(-1)
				}
				if ageSec >= oldestOverdue && score > bestRefineScore {
					bestRefineScore = score
					bestN = n
				}
			}

			if bestN > 0 {
				if wi != nil {
					wi.GpuBroadStreak = 0
				}
				buf := s.RefineBuffer[bestN]
				take := maxB
				if take > len(buf) {
					take = len(buf)
				}
				// The buffer is ranked by quality. Serve overdue layouts by
				// arrival time even when the group exceeds one device batch.
				if oldestOverdue > 0 && len(buf) > take {
					sort.SliceStable(buf, func(i, j int) bool {
						return buf[i].Enqueued > 0 && (buf[j].Enqueued == 0 || buf[i].Enqueued < buf[j].Enqueued)
					})
				}
				batchItems := append([]CandidateItem(nil), buf[:take]...)
				for _, it := range batchItems {
					if it.Enqueued > 0 {
						s.pipeline.RefineWait.add(now.Sub(time.Unix(it.Enqueued, 0)))
					}
				}
				rem := append([]CandidateItem(nil), buf[take:]...)
				if oldestOverdue > 0 && len(rem) > 0 {
					sort.SliceStable(rem, func(i, j int) bool { return rem[i].L < rem[j].L })
				}
				if len(rem) == 0 {
					delete(s.RefineBuffer, bestN)
				} else {
					s.RefineBuffer[bestN] = rem
				}
				mainL := s.mainLForLocked(bestN)
				j := &V3Job{
					ID:         fmt.Sprintf("v3_ref_n%04d_%s", bestN, randHex(5)),
					Stage:      StageSqueezeRefine,
					N:          bestN,
					Family:     batchItems[0].Family,
					BatchSize:  len(batchItems),
					Priority:   180.0,
					MainL:      mainL,
					InputItems: batchItems,
					CreatedAt:  now,
					Status:     "leased",
					LeaseID:    "ls3_" + randHex(8),
					WorkerID:   workerID,
					TokenID:    tokenID,
					LeasedAt:   now,
					ExpiresAt:  now.Add(time.Duration(ttlSec) * time.Second),
				}
				s.V3Jobs[j.ID] = j
				s.V3JobOrder = append(s.V3JobOrder, j.ID)
				cpJ := *j
				recs = append(recs,
					walRecord{Op: "refine_buf_set", N: bestN, Refine: rem},
					walRecord{Op: "v3_job_upsert", V3Job: &cpJ},
				)
				return j, recs
			}
		}
	}

	// 3. StageSqueezeBroad (CPU seed-pack batches first, then shared v2/v3 exploration backlog, then UCB auto-wave)
	if !pauseBroad && hasRole(caps.Roles, StageSqueezeBroad) && s.totalRefineItemsLocked() < BackpressureMaxRefine {
		wi := s.V2.Workers[workerID]
		vramAffinity := func(n int) float64 {
			if caps.Backend != "cuda" && caps.Backend != "metal" {
				return 0
			}
			if caps.VRAMGB >= 20.0 && n >= 250 {
				return 4.0
			}
			if caps.VRAMGB > 0 && caps.VRAMGB < 6.0 && n <= 450 {
				return 6.0
			}
			return 0
		}

		var pickedV3 *V3Job
		bestScore := math.Inf(-1)
		for _, id := range s.V3JobOrder {
			j := s.V3Jobs[id]
			if j == nil || j.Status != "pending" || j.Stage != StageSqueezeBroad || !inNRange(j.N) {
				continue
			}
			if len(famAllow) > 0 && !famAllow[j.Family] && j.SeedBlobHash == "" {
				continue
			}
			sc := j.Priority + vramAffinity(j.N)
			if j.SeedBlobHash != "" {
				sc += 25.0 // Always prioritize CPU family_search seed packs!
			}
			if sc > bestScore {
				bestScore = sc
				pickedV3 = j
			}
		}
		if pickedV3 != nil {
			if wi != nil {
				wi.GpuBroadStreak++
			}
			return leaseExistingV3(pickedV3), recs
		}

		// Bridge pending v2 exploration backlog ONLY when worker didn't specify motif-only families
		// AND no motif targets are configured yet (or worker explicitly allowed v2 families).
		allowV2Backlog := len(s.Targets) == 0
		if len(famAllow) > 0 {
			for _, lf := range []string{"interior_grain_junction", "kinked_corrugated_strip", "bui_mcclenagan_trapezoid", "mixed_angle_main_graft", "mitered_twin_band_junction"} {
				if famAllow[lf] {
					allowV2Backlog = true
					break
				}
			}
		}
		var pickedV2 *Job
		bestV2Score := math.Inf(-1)
		if allowV2Backlog {
			for _, id := range s.V2.JobOrder {
				j2 := s.V2.Jobs[id]
				if j2 == nil || j2.Status != "pending" || !inNRange(j2.N) {
					continue
				}
				if len(famAllow) > 0 && !famAllow[j2.Family] {
					continue
				}
				sc := j2.Priority + vramAffinity(j2.N)
				if sc > bestV2Score {
					bestV2Score = sc
					pickedV2 = j2
				}
			}
		}
		if pickedV2 != nil {
			leaseID := "ls3_" + randHex(8)
			exp := now.Add(time.Duration(ttlSec) * time.Second)
			pickedV2.Status = "leased"
			pickedV2.LeaseID = leaseID
			pickedV2.WorkerID = workerID
			pickedV2.LeasedAt = now
			pickedV2.ExpiresAt = exp

			// Note: BatchSize 0 lets the v3 GPU worker auto-size (e.g. 4096-8192 on A100) while
			// preserving pickedV2.BatchSize untouched on the v2 struct if ever requeued to a v2 client.
			j3 := &V3Job{
				ID:         "v3_br_" + pickedV2.ID,
				Stage:      StageSqueezeBroad,
				N:          pickedV2.N,
				Family:     pickedV2.Family,
				Seed:       pickedV2.Seed,
				BatchSize:  0,
				Priority:   pickedV2.Priority,
				MainL:      pickedV2.MainL,
				ParentV2ID: pickedV2.ID,
				CreatedAt:  now,
				Status:     "leased",
				LeaseID:    leaseID,
				WorkerID:   workerID,
				TokenID:    tokenID,
				LeasedAt:   now,
				ExpiresAt:  exp,
			}
			s.V3Jobs[j3.ID] = j3
			s.V3JobOrder = append(s.V3JobOrder, j3.ID)
			if wi != nil {
				wi.GpuBroadStreak++
			}
			cp2 := *pickedV2
			cp3 := *j3
			recs = append(recs,
				walRecord{Op: "v2_job_upsert", V2Job: &cp2},
				walRecord{Op: "v3_job_upsert", V3Job: &cp3},
			)
			return j3, recs
		}

		// Auto-wave UCB replenishment when backlog drains
		if allowAutoWave || s.AutoWave {
			if tm, fam, seed := s.pickAutoTargetAndFamilyLocked(StageSqueezeBroad, caps, famAllow); tm != nil {
				j := &V3Job{
					ID:        fmt.Sprintf("v3_auto_sb_n%04d_%s_s%d", tm.N, fam, seed),
					Stage:     StageSqueezeBroad,
					N:         tm.N,
					Family:    fam,
					Seed:      seed,
					BatchSize: 0,
					Priority:  tm.BasePriority,
					MainL:     tm.MainL,
					CreatedAt: now,
					Status:    "leased",
					LeaseID:   "ls3_" + randHex(8),
					WorkerID:  workerID,
					TokenID:   tokenID,
					LeasedAt:  now,
					ExpiresAt: now.Add(time.Duration(ttlSec) * time.Second),
				}
				s.V3Jobs[j.ID] = j
				s.V3JobOrder = append(s.V3JobOrder, j.ID)
				if wi != nil {
					wi.GpuBroadStreak++
				}
				cpT := *tm
				cpJ := *j
				sc := s.NextAutoSeed
				recs = append(recs,
					walRecord{Op: "target_set", Target: &cpT},
					walRecord{Op: "counters_set", SeedCur: &sc},
					walRecord{Op: "v3_job_upsert", V3Job: &cpJ},
				)
				return j, recs
			}
		}
	}

	// 4. StageFamilySearch (CPU structural search & cross-elite grafting, gated by pending + in-flight backpressure)
	if hasRole(caps.Roles, StageFamilySearch) {
		pendingClose := s.pendingV3StageCountLocked(StageCloseCertify, false)
		pendingSeedPacks := s.pendingV3StageCountLocked(StageSqueezeBroad, true)
		leasedFSAll := s.leasedV3StageCountLocked(StageFamilySearch, "")
		leasedFSWorker := s.leasedV3StageCountLocked(StageFamilySearch, workerID)
		maxSeedQueue := 6
		if activeGPUs*4 > maxSeedQueue {
			maxSeedQueue = activeGPUs * 4
		}
		dedicatedFS := !hasRole(caps.Roles, StageCloseCertify)
		maxWorkerFS := 4
		if dedicatedFS || (s.V2.Workers[workerID] != nil && s.V2.Workers[workerID].Capabilities != nil && s.V2.Workers[workerID].Capabilities.Backend == "cpu") {
			maxWorkerFS = 8
		}
		hasexplicitFS := s.pendingV3StageCountLocked(StageFamilySearch, false) > 0
		// Allow 1 hybrid CPU slot to synthesize fresh König/graft seed packs whenever GPU seed packs run dry
		// and no high-priority close backlog is saturated (avoiding permanent family_search starvation).
		seedTarget := activeGPUs * 2
		if seedTarget < 2 {
			seedTarget = 2
		}
		needSeedPacks := (pendingSeedPacks + leasedFSAll) < seedTarget
		allowHybridFS := needSeedPacks && leasedFSWorker == 0 && pendingClose < 12
		allowFS := (pendingClose == 0 || dedicatedFS || allowHybridFS) &&
			leasedFSWorker < maxWorkerFS && (hasexplicitFS || (pendingSeedPacks+leasedFSAll) < maxSeedQueue)
		if split {
			allowFS = allowFS && gap < s.PoolGap
		}
		if allowFS && s.totalRefineItemsLocked() < BackpressureMaxRefine {
			var picked *V3Job
			for _, id := range s.V3JobOrder {
				j := s.V3Jobs[id]
				if j == nil || j.Status != "pending" || j.Stage != StageFamilySearch || !inNRange(j.N) {
					continue
				}
				if len(famAllow) > 0 && !famAllow[j.Family] {
					continue
				}
				if picked == nil || j.Priority > picked.Priority {
					picked = j
				}
			}
			if picked != nil {
				return leaseExistingV3(picked), recs
			}

			if (allowAutoWave || s.AutoWave) && pendingSeedPacks+leasedFSAll < maxSeedQueue {
				if tm, fam, seed := s.pickAutoTargetAndFamilyLocked(StageFamilySearch, caps, famAllow); tm != nil {
					j := &V3Job{
						ID:        fmt.Sprintf("v3_auto_fs_n%04d_%s_s%d", tm.N, fam, seed),
						Stage:     StageFamilySearch,
						N:         tm.N,
						Family:    fam,
						Seed:      seed,
						BatchSize: 64, // 64 diverse pre-screened seeds per CPU pack
						Priority:  tm.BasePriority,
						MainL:     tm.MainL,
						CreatedAt: now,
						Status:    "leased",
						LeaseID:   "ls3_" + randHex(8),
						WorkerID:  workerID,
						TokenID:   tokenID,
						LeasedAt:  now,
						ExpiresAt: now.Add(time.Duration(ttlSec) * time.Second),
					}
					s.V3Jobs[j.ID] = j
					s.V3JobOrder = append(s.V3JobOrder, j.ID)
					cpT := *tm
					cpJ := *j
					sc := s.NextAutoSeed
					recs = append(recs,
						walRecord{Op: "target_set", Target: &cpT},
						walRecord{Op: "counters_set", SeedCur: &sc},
						walRecord{Op: "v3_job_upsert", V3Job: &cpJ},
					)
					return j, recs
				}
			}
		}
	}

	return nil, recs
}

func (s *State) checkJobSupersededLocked(j *V3Job) (bool, string) {
	if j == nil {
		return false, ""
	}
	if j.Stage == StageCloseCertify && len(j.InputItems) > 0 {
		allClosed := true
		for _, it := range j.InputItems {
			br := s.getBasinLocked(j.N, it.GraphHash)
			if br == nil || (br.Status != BasinClosed && br.Status != BasinCertified) {
				allClosed = false
				break
			}
		}
		if allClosed {
			return true, "all_input_basins_already_closed"
		}
	}
	return false, ""
}
