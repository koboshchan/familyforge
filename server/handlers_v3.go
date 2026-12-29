package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
)

type V3TargetSeedItem struct {
	N        int      `json:"n"`
	MainL    float64  `json:"main_L"`
	Tier     string   `json:"tier"`
	Priority float64  `json:"priority"`
	Families []string `json:"families"`
}

type V3JobSeedSpec struct {
	Stage        string  `json:"stage"`
	N            int     `json:"n"`
	Family       string  `json:"family"`
	Seed         int64   `json:"seed"`
	BatchSize    int     `json:"batch_size"`
	Priority     float64 `json:"priority"`
	MainL        float64 `json:"main_L"`
	SeedBlobHash string  `json:"seed_blob_hash,omitempty"`
	SeedCount    int     `json:"seed_count,omitempty"`
}

type V3SeedRequest struct {
	Targets        []V3TargetSeedItem `json:"targets"`
	Jobs           []V3JobSeedSpec    `json:"jobs"`
	EnableAutoWave *bool              `json:"enable_auto_wave,omitempty"`
	ReplaceTargets bool               `json:"replace_targets,omitempty"`
	ReplaceJobs    bool               `json:"replace_jobs,omitempty"`
}

func (s *State) handleV3TargetsSeed(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	var req V3SeedRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}

	s.Lock()
	now := s.now()
	var recs []walRecord

	if req.ReplaceTargets {
		s.Targets = map[int]*TargetMeta{}
		recs = append(recs, walRecord{Op: "targets_replace"})
	}
	if req.ReplaceJobs {
		s.V3Jobs = map[string]*V3Job{}
		s.V3JobOrder = []string{}
		recs = append(recs, walRecord{Op: "v3_jobs_replace"})
	}

	targetsUpserted := 0
	for _, t := range req.Targets {
		if t.N < 1 || t.N > 1000 {
			continue
		}
		tm, exists := s.Targets[t.N]
		if !exists {
			tm = &TargetMeta{N: t.N}
			s.Targets[t.N] = tm
		}
		if t.MainL > 0 {
			tm.MainL = t.MainL
			// Keep any pending v3 jobs for this n aligned with refreshed main_L (e.g. after upstream main merges)
			for _, pj := range s.V3Jobs {
				if pj != nil && pj.N == t.N && pj.Status == "pending" && pj.MainL != t.MainL {
					pj.MainL = t.MainL
					cpJ := *pj
					recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cpJ})
				}
			}
		}
		if t.Tier != "" {
			tm.Tier = t.Tier
		} else if tm.Tier == "" {
			tm.Tier = inferTier(t.N, tm.MainL)
		}
		if t.Priority != 0 {
			tm.BasePriority = t.Priority
		}
		if len(t.Families) > 0 {
			tm.Families = normalizeFamilySlice(t.Families)
		}
		cp := *tm
		recs = append(recs, walRecord{Op: "target_set", Target: &cp})
		targetsUpserted++
	}

	jobsAdded := 0
	for _, js := range req.Jobs {
		if js.N < 1 || js.N > 1000 {
			continue
		}
		stage := js.Stage
		if stage == "" {
			stage = StageSqueezeBroad
		}
		fam := normalizeFamilyName(js.Family)
		if fam == "" {
			fam = "mixed_all"
		}
		id := fmt.Sprintf("v3_%s_n%04d_%s_s%d", stage, js.N, fam, js.Seed)
		if _, exists := s.V3Jobs[id]; exists {
			continue
		}
		mainL := js.MainL
		if mainL <= 0 {
			mainL = s.mainLForLocked(js.N)
		}
		j := &V3Job{
			ID:           id,
			Stage:        stage,
			N:            js.N,
			Family:       fam,
			Seed:         js.Seed,
			BatchSize:    js.BatchSize, // 0 preserved for auto-sizing!
			Priority:     js.Priority,
			MainL:        mainL,
			SeedBlobHash: js.SeedBlobHash,
			SeedCount:    js.SeedCount,
			CreatedAt:    now,
			Status:       "pending",
		}
		s.V3Jobs[id] = j
		s.V3JobOrder = append(s.V3JobOrder, id)
		cp := *j
		recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cp})
		jobsAdded++
	}

	if req.EnableAutoWave != nil {
		s.AutoWave = *req.EnableAutoWave
		if !s.AutoWave {
			// Re-register opt-in clients on their next request.
			clear(s.waves.demand)
		}
		aw := s.AutoWave
		recs = append(recs, walRecord{Op: "counters_set", AutoW: &aw})
	}

	s.waves.invalidate()
	s.appendWalBatchLocked(recs...)
	totalTargets := len(s.Targets)
	totalV3Jobs := len(s.V3Jobs)
	autoWave := s.AutoWave
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"targets_upserted": targetsUpserted,
		"total_targets":    totalTargets,
		"jobs_added":       jobsAdded,
		"total_v3_jobs":    totalV3Jobs,
		"auto_wave":        autoWave,
	})
}

type V3LeaseRequest struct {
	SyncVersion   int                 `json:"sync_version,omitempty"`
	Watch         []int               `json:"watch,omitempty"`
	Offline       bool                `json:"offline,omitempty"`
	LeanContext   bool                `json:"lean_context,omitempty"`
	CPUBundle     bool                `json:"cpu_bundle,omitempty"`
	GPUBundle     bool                `json:"gpu_bundle,omitempty"`
	Build         int                 `json:"build"`
	WaitMS        int                 `json:"wait_ms,omitempty"`
	WorkerID      string              `json:"worker_id"`
	DeviceType    string              `json:"device_type"`
	Version       string              `json:"version"`
	Capabilities  *WorkerCapabilities `json:"capabilities"`
	Families      []string            `json:"families"`
	LeaseTTLSec   int                 `json:"lease_ttl_sec"`
	EliteRadius   int                 `json:"elite_radius"`
	EliteLimit    int                 `json:"elite_limit"`
	AllowAutoWave bool                `json:"allow_auto_wave"`
}

func (s *State) baselineEliteCandidateLocked(n int) (EliteCandidate, bool) {
	bh := s.BaselineBlobs[n]
	ml := s.mainLForLocked(n)
	if bh == "" || ml <= 0 {
		return EliteCandidate{}, false
	}
	shortSHA := s.BaselineSHA
	if len(shortSHA) > 8 {
		shortSHA = shortSHA[:8]
	}
	return EliteCandidate{
		N:         n,
		L:         ml,
		RawL:      ml,
		Closed:    true,
		Family:    "published_main",
		GraphHash: fmt.Sprintf("main_%s_n%04d", shortSHA, n),
		BlobHash:  bh,
	}, true
}

func (s *State) collectElitesMetaLocked(n, radius, limit int) ([]EliteCandidate, []EliteCandidate) {
	if limit <= 0 {
		limit = 8
	}
	exact := make([]EliteCandidate, 0, limit+1)
	hasAtOrBelowMain := false
	mainL := s.mainLForLocked(n)
	if list, ok := s.V2.Elites[n]; ok {
		for i := 0; i < len(list) && i < limit; i++ {
			ec := stripEliteForStorage(list[i])
			exact = append(exact, ec)
			if mainL > 0 && ec.L <= mainL+1e-11 && ec.BlobHash != "" {
				hasAtOrBelowMain = true
			}
		}
	}
	if !hasAtOrBelowMain {
		if bc, ok := s.baselineEliteCandidateLocked(n); ok {
			if len(exact) >= limit {
				exact[limit-1] = bc
			} else {
				exact = append(exact, bc)
			}
		}
	}

	nbrLimit := limit
	if nbrLimit < 10 {
		nbrLimit = 10
	}
	neighbors := make([]EliteCandidate, 0, nbrLimit)
	seenM := map[int]bool{n: true}
	addDonorM := func(m int) {
		if m < 2 || m > 1000 || seenM[m] || len(neighbors) >= nbrLimit {
			return
		}
		seenM[m] = true
		mMainL := s.mainLForLocked(m)
		if list, ok := s.V2.Elites[m]; ok && len(list) > 0 && list[0].BlobHash != "" {
			if mMainL <= 0 || list[0].L <= mMainL+1e-9 {
				neighbors = append(neighbors, stripEliteForStorage(list[0]))
				return
			}
		}
		if bc, ok := s.baselineEliteCandidateLocked(m); ok {
			neighbors = append(neighbors, bc)
			return
		}
		if list, ok := s.V2.Elites[m]; ok && len(list) > 0 {
			neighbors = append(neighbors, stripEliteForStorage(list[0]))
		}
	}

	if radius > 0 {
		for d := 1; d <= radius; d++ {
			addDonorM(n + d)
			addDonorM(n - d)
		}
		addDonorM(n + radius + 1)
		// Also include cross-shell König & shell-peel donors (mk^2 + s) so remote workers without a local merged.csv get exact shell donors
		if n >= 9 {
			m0 := int(math.Floor(math.Sqrt(float64(n))))
			sRem := n - m0*m0
			for _, dk := range []int{1, 2, -1, 3} {
				mk := m0 + dk
				if mk < 3 {
					continue
				}
				c1 := mk*mk + sRem
				if c1 > mk*mk && c1 < (mk+1)*(mk+1) && c1 <= 1000 {
					addDonorM(c1)
				}
			}
		}
	}
	return exact, neighbors
}

func (s *State) collectClosedBasinsLocked(n, limit int) []string {
	if limit <= 0 {
		limit = 128
	}
	bm := s.Basins[n]
	if len(bm) == 0 {
		return nil
	}
	out := make([]string, 0, minInt(limit, len(bm)))
	for h, br := range bm {
		if br != nil && isClosedBasin(br.Status) {
			out = append(out, h)
			if len(out) >= limit {
				break
			}
		}
	}
	sort.Strings(out)
	return out
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func (s *State) emptyUpdateLease(w http.ResponseWriter) {
	s.Lock()
	s.pipeline.UpdateRequired++
	s.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"job": nil, "queue_empty": true, "update_required": true, "minimum_build": minimumWorkerBuild,
		"message": updateWorker,
	})
}

func (s *State) handleV3Lease(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	var req V3LeaseRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if len(req.Watch) > maxWatch {
		http.Error(w, "too many watched sizes", 400)
		return
	}
	if needsUpdate(r.Context(), req.Build) || req.Version == "v3-native" || req.Version == "v3" {
		s.emptyUpdateLease(w)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = p.WorkerID
	}
	ttl := req.LeaseTTLSec
	if ttl <= 0 {
		ttl = s.DefaultTTLSec
	}
	if ttl < 10 {
		ttl = 10
	}
	if ttl > 7200 {
		ttl = 7200
	}
	caps := normalizeCapabilities(req.Capabilities, req.DeviceType)
	// Older VM clients renew at TTL/4. Keep their negotiated TTL, but still
	// recover work on socket close. Updated clients opt into faster renewal.
	short := caps.Ephemeral && caps.Backend == "cpu"
	caps.Ephemeral = short || (caps.Backend == "cpu" && isVM(workerID))
	if short && ttl > ephemeralTTL {
		ttl = ephemeralTTL
	}
	session, _ := r.Context().Value(sessionKey{}).(*workerSession)
	if caps.Ephemeral && req.WaitMS == 0 && session != nil {
		req.WaitMS = 2000
	}
	famAllow := map[string]bool{}
	for _, f := range req.Families {
		if f = normalizeFamilyName(f); f != "" {
			famAllow[f] = true
		}
	}

	deadline := started.Add(time.Duration(min(5000, max(0, req.WaitMS))) * time.Millisecond)
	lockStart := time.Now()
	s.Lock()
	s.pipeline.Requests++
	s.pipeline.LockWait.add(time.Since(lockStart))
	now := s.now()
	reclaimed := 0

	wi, exists := s.V2.Workers[workerID]
	if !exists {
		wi = &WorkerInfo{WorkerID: workerID}
		s.V2.Workers[workerID] = wi
	}
	wi.LastSeen = now
	wi.Build = req.Build
	wi.session = nil
	if caps.Ephemeral {
		wi.session = session
	}
	if req.DeviceType != "" {
		wi.DeviceType = req.DeviceType
	} else if caps.DeviceName != "" {
		wi.DeviceType = caps.DeviceName
	}
	if req.Version != "" {
		wi.Version = req.Version
	}
	if caps.Backend != "cpu" {
		wi.allowAutoWave = req.AllowAutoWave
	}
	capsCopy := caps
	if wi.Capabilities != nil && wi.Capabilities.Backend != "cpu" && caps.Backend == "cpu" {
		merged := *wi.Capabilities
		for _, r := range caps.Roles {
			if !hasRole(merged.Roles, r) {
				merged.Roles = append(merged.Roles, r)
			}
		}
		if caps.CPUCores > merged.CPUCores {
			merged.CPUCores = caps.CPUCores
		}
		wi.Capabilities = &merged
	} else {
		wi.Capabilities = &capsCopy
	}

	s.waves.observe(workerID, caps, famAllow, s.AutoWave || req.AllowAutoWave, now)
	var picked *V3Job
	var recs []walRecord
	var reservedID string
	for {
		if r.Context().Err() != nil {
			s.wakeCloseLocked(s.V3Jobs[reservedID])
			s.Unlock()
			return
		}
		if p.TokenID != "" {
			if token := s.WorkerTokens[p.TokenID]; token == nil || token.RevokedAt != "" {
				s.wakeCloseLocked(s.V3Jobs[reservedID])
				s.Unlock()
				http.Error(w, "revoked", http.StatusForbidden)
				return
			}
		}
		scheduling := time.Now()
		reclaimed += s.reclaimExpiredLocked(now)
		picked, recs = s.leaseV3JobLocked(workerID, p.TokenID, caps, famAllow, ttl, req.AllowAutoWave, now)
		if reservedID != "" {
			s.wakeCloseLocked(s.V3Jobs[reservedID])
		}
		s.pipeline.Scheduler.add(time.Since(scheduling))
		if picked != nil {
			break
		}
		if len(recs) > 0 {
			s.appendWalBatchLocked(recs...)
		}
		if reservedID != "" || !hasRole(caps.Roles, StageCloseCertify) || len(s.waiters) >= 2048 || !time.Now().Before(deadline) {
			break
		}
		reservedID = s.waitCloseLocked(r.Context(), workerID, caps, deadline)
		now = s.now()
	}
	s.pipeline.Lease.add(time.Since(started))
	if picked == nil {
		s.pipeline.Empty++
		if p.TokenID != "" {
			if tokRec := s.WorkerTokens[p.TokenID]; tokRec != nil && tokRec.RevokedAt == "" {
				tokRec.LastSeen = now.Format(time.RFC3339)
				tokRec.LastWorkerID = workerID
			}
		}
		seq := s.Events.CurrentSeq()
		baseSHA := s.BaselineSHA
		if p.Role == RoleWorker && len(baseSHA) > 8 {
			baseSHA = baseSHA[:8]
		}
		s.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{
			"job":          nil,
			"queue_empty":  true,
			"reclaimed":    reclaimed,
			"server_seq":   seq,
			"baseline_sha": baseSHA,
		})
		return
	}

	if caps.Ephemeral {
		picked.session = session
		picked.ShortLease = short
		for i := range recs {
			if j := recs[i].V3Job; j != nil && j.ID == picked.ID {
				j.ShortLease = short
			}
		}
	}
	s.pipeline.Granted++
	if short {
		s.pipeline.ShortGrants++
	}
	switch picked.Stage {
	case StageCloseCertify:
		s.pipeline.CloseGrants++
	case StageFamilySearch:
		s.pipeline.FamilyGrants++
	case StageSqueezeBroad:
		s.pipeline.BroadGrants++
	case StageSqueezeRefine:
		s.pipeline.RefineGrants++
	}
	wi.JobsLeased++
	wi.ActiveStage, wi.ActiveN = s.activeWorkerStageLocked(workerID)
	if wi.ActiveStage == "" {
		wi.ActiveStage = picked.Stage
		wi.ActiveN = picked.N
	}
	cpW := *wi
	recs = append(recs, walRecord{Op: "worker_set", Worker: &cpW})

	radius := req.EliteRadius
	if radius <= 0 {
		radius = 2
	}
	var exact, nbrs []EliteCandidate
	selfContained := picked.Stage == StageCloseCertify || picked.Stage == StageSqueezeRefine ||
		(picked.Stage == StageSqueezeBroad && picked.SeedBlobHash != "")
	if !(req.LeanContext && selfContained) && (picked.Stage != StageCloseCertify || !short) {
		exact, nbrs = s.collectElitesMetaLocked(picked.N, radius, req.EliteLimit)
	}
	if p.TokenID != "" {
		if tokRec := s.WorkerTokens[p.TokenID]; tokRec != nil && tokRec.RevokedAt == "" {
			tokRec.LastSeen = now.Format(time.RFC3339)
			tokRec.LastWorkerID = workerID
			tokRec.JobsLeased++
			cpT := *tokRec
			recs = append(recs, walRecord{Op: "worker_token_set", WorkerToken: &cpT})
		}
		grantHashes := make([]string, 0, 2+len(picked.InputItems)+len(exact)+len(nbrs))
		if picked.SeedBlobHash != "" {
			grantHashes = append(grantHashes, picked.SeedBlobHash)
		}
		for _, it := range picked.InputItems {
			if it.BlobHash != "" {
				grantHashes = append(grantHashes, it.BlobHash)
			}
		}
		for i := range exact {
			if exact[i].BlobHash != "" {
				grantHashes = append(grantHashes, exact[i].BlobHash)
			}
		}
		for i := range nbrs {
			if nbrs[i].BlobHash != "" {
				grantHashes = append(grantHashes, nbrs[i].BlobHash)
			}
		}
		s.grantTokenBlobsLocked(p.TokenID, now, grantHashes...)
	}
	if p.Role == RoleWorker {
		for i := range exact {
			exact[i].WorkerID = ""
		}
		for i := range nbrs {
			nbrs[i].WorkerID = ""
		}
	}
	s.appendWalBatchLocked(recs...)

	bestL := s.BestL[picked.N]
	mainL := picked.MainL
	if mainL <= 0 {
		mainL = s.mainLForLocked(picked.N)
	}
	var closedBasins []string
	scoped := p.Role == RoleWorker && req.SyncVersion == 2
	replace := scoped && picked.Stage != StageCloseCertify
	if scoped {
		for _, n := range req.Watch {
			if n == picked.N {
				replace = false
				break
			}
		}
	}
	if replace {
		closedBasins = s.closedSnapshotLocked(picked.N)
	} else if req.LeanContext && picked.Stage == StageCloseCertify {
		// Close jobs only consult the hashes of their own inputs.
		for _, item := range picked.InputItems {
			br := s.Basins[picked.N][item.GraphHash]
			if br != nil && isClosedBasin(br.Status) {
				closedBasins = append(closedBasins, item.GraphHash)
			}
		}
	} else if !scoped {
		closedBasins = s.collectClosedBasinsLocked(picked.N, 160)
	}
	var standby *offlinePlan
	if req.Offline && scoped {
		var extra []walRecord
		standby, extra = s.standbyLocked(p, picked, mainL, exact, now)
		if err := s.writeWalBatchLocked(true, extra...); err != nil {
			standby = nil
			for _, rec := range extra {
				delete(s.V3Jobs, rec.V3Job.ID)
			}
			s.V3JobOrder = s.V3JobOrder[:len(s.V3JobOrder)-len(extra)]
		}
	}
	jobOut := *picked
	jobOut.Offline = nil
	if len(picked.InputItems) > 0 {
		jobOut.InputItems = append([]CandidateItem(nil), picked.InputItems...)
	}
	seq, generation := s.Events.stamp(workerID, picked.N)
	baseSHA := s.BaselineSHA
	if p.Role == RoleWorker && len(baseSHA) > 8 {
		baseSHA = baseSHA[:8]
	}
	var parents []leaseParent
	if req.CPUBundle && session != nil && jobOut.Stage == StageFamilySearch {
		parents = session.newParentsLocked(exact, nbrs)
	}
	s.Unlock()

	resp := map[string]any{
		"job":             jobOut,
		"lease_ttl_sec":   ttl,
		"lease_id":        jobOut.LeaseID,
		"expires_at":      jobOut.ExpiresAt.Format(time.RFC3339),
		"elites":          exact,
		"neighbor_elites": nbrs,
		"best_L":          bestL,
		"main_L":          mainL,
		"closed_basins":   closedBasins,
		"reclaimed":       reclaimed,
		"server_seq":      seq,
		"baseline_sha":    baseSHA,
	}
	if standby != nil {
		resp["standby"] = standby
	}
	if scoped {
		resp["sync_epoch"] = s.Events.epoch
		resp["generation"] = generation
		resp["replace_size"] = replace
	}
	if req.LeanContext && jobOut.Stage == StageCloseCertify && !replace {
		// Unlike a sampled list, this covers every input in the lease.
		resp["inputs_checked"] = true
	}
	// Attach only granted blobs. Keep storage I/O outside State.Lock.
	var inputs []byte
	if session != nil {
		switch {
		case req.GPUBundle && (jobOut.Stage == StageSqueezeBroad || jobOut.Stage == StageSqueezeRefine):
			resp["gpu_bundle"] = true
			inputs = s.leaseInputs(jobOut)
		case req.CPUBundle && jobOut.Stage == StageCloseCertify:
			resp["cpu_bundle"] = true
			inputs = s.leaseInputs(jobOut)
		case req.CPUBundle && jobOut.Stage == StageFamilySearch:
			resp["cpu_bundle"] = true
			var indices []int
			for _, parent := range parents {
				raw, err := s.Blobs.readBlob(parent.hash)
				if err == nil && len(raw) == parent.n*24 {
					indices = append(indices, parent.index)
					inputs = append(inputs, raw...)
				}
			}
			if len(indices) > 0 {
				resp["parent_indices"] = indices
			}
		}
	}
	writeJSON(w, http.StatusOK, resp)
	if len(inputs) > 0 {
		_, _ = w.Write(inputs)
	}
}

func (s *State) handleV3Heartbeat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	var req HeartbeatRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json", http.StatusBadRequest)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = p.WorkerID
	}
	ext := req.ExtendSec
	if ext <= 0 {
		ext = s.DefaultTTLSec
	}

	s.Lock()
	now := s.now()
	s.reclaimExpiredLocked(now)

	j3 := s.findLeasedV3JobLocked(req.LeaseID)
	if j3 == nil {
		s.Unlock()
		http.Error(w, "lease expired or owned by another worker", http.StatusConflict)
		return
	}
	if p.Role == RoleWorker && j3.TokenID != p.TokenID {
		s.Unlock()
		http.Error(w, "forbidden: lease owned by another token", http.StatusForbidden)
		return
	}
	if j3.WorkerID != workerID {
		s.Unlock()
		http.Error(w, "lease expired or owned by another worker", http.StatusConflict)
		return
	}

	if j3.ShortLease && ext > ephemeralTTL {
		ext = ephemeralTTL
	}
	exp := now.Add(time.Duration(ext) * time.Second)
	j3.ExpiresAt = exp
	var recs []walRecord
	cp3 := *j3
	recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cp3})

	if j3.ParentV2ID != "" {
		if j2 := s.V2.Jobs[j3.ParentV2ID]; j2 != nil && j2.Status == "leased" {
			j2.ExpiresAt = exp
			cp2 := *j2
			recs = append(recs, walRecord{Op: "v2_job_upsert", V2Job: &cp2})
		}
	}
	if wi, ok := s.V2.Workers[workerID]; ok && wi != nil {
		wi.LastSeen = now
		cpW := *wi
		recs = append(recs, walRecord{Op: "worker_set", Worker: &cpW})
	}

	cancel, cancelReason := s.checkJobSupersededLocked(j3)
	if cancel {
		s.Dedup.CanceledLeases++
		dd := s.Dedup
		recs = append(recs, walRecord{Op: "counters_set", Dedup: &dd})
	}
	s.appendWalBatchLocked(recs...)

	bestL := s.BestL[j3.N]
	mainL := j3.MainL
	if mainL <= 0 {
		mainL = s.mainLForLocked(j3.N)
	}
	seq := s.Events.CurrentSeq()
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"lease_id":      req.LeaseID,
		"expires_at":    exp.Format(time.RFC3339),
		"best_L":        bestL,
		"main_L":        mainL,
		"cancel":        cancel,
		"cancel_reason": cancelReason,
		"server_seq":    seq,
	})
}

type V3ReleaseRequest struct {
	LeaseID  string `json:"lease_id"`
	WorkerID string `json:"worker_id"`
}

func (s *State) handleV3Release(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	var req V3ReleaseRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json", http.StatusBadRequest)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = p.WorkerID
	}
	s.Lock()
	if p.Role == RoleWorker {
		if j3 := s.findLeasedV3JobLocked(req.LeaseID); j3 != nil && j3.TokenID != p.TokenID {
			s.Unlock()
			http.Error(w, "forbidden: lease owned by another token", http.StatusForbidden)
			return
		}
	}
	released := s.releaseLeaseLocked(req.LeaseID, workerID, s.now())
	s.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"released": released})
}

type V3StreamCandidatesRequest struct {
	LeaseID    string           `json:"lease_id"`
	WorkerID   string           `json:"worker_id"`
	N          int              `json:"n"`
	Family     string           `json:"family"`
	Stage      string           `json:"stage"`
	Candidates []EliteCandidate `json:"candidates"`
}

func (s *State) validateV3Candidate(n int, c *EliteCandidate) error {
	if err := validateCandidate(n, c); err != nil {
		return err
	}
	if c.BlobHash != "" && !s.Blobs.Has(c.BlobHash) {
		return fmt.Errorf("referenced blob_hash %s not found on server", c.BlobHash)
	}
	return nil
}

func (s *State) handleV3Candidates(w http.ResponseWriter, r *http.Request) {
	s.gcMarkMu.RLock()
	defer s.gcMarkMu.RUnlock()
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	var req V3StreamCandidatesRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if req.N < 1 || req.N > 1000 {
		http.Error(w, "invalid n", http.StatusBadRequest)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = p.WorkerID
	}
	for i := range req.Candidates {
		if err := s.validateV3Candidate(req.N, &req.Candidates[i]); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
	}

	s.Lock()
	now := s.now()
	j := s.findLeasedV3JobLocked(req.LeaseID)
	if p.Role == RoleWorker {
		if j == nil || j.TokenID != p.TokenID || j.N != req.N {
			s.Unlock()
			http.Error(w, "forbidden: active matching lease required for worker token", http.StatusForbidden)
			return
		}
	}
	stage := req.Stage
	if stage == "" {
		if j != nil {
			stage = j.Stage
		} else {
			stage = StageSqueezeRefine
		}
	}
	acc, wins, ds, uniqBasins, recs := s.ingestCandidatesLocked(req.N, req.Family, stage, workerID, req.Candidates, nil, now)
	// Credit OpStats & Bandit immediately when stream_candidates records a certified win
	// (otherwise handleV3Report sees CertifiedWins[n] already populated and credits 0 wins!).
	if wins > 0 {
		fam := normalizeFamilyName(req.Family)
		bestWinL := 0.0
		bestDeltaMM := 0.0
		for _, c := range req.Candidates {
			if c.BeatsMain {
				if c.Family != "" {
					fam = normalizeFamilyName(c.Family)
				}
				if bestWinL == 0.0 || (c.L > 0 && c.L < bestWinL) {
					bestWinL = c.L
				}
				if c.DeltaMM > bestDeltaMM {
					bestDeltaMM = c.DeltaMM
				}
			}
		}
		if fam == "" {
			fam = "unknown"
		}
		st, ok := s.V2.OpStats[fam]
		if !ok {
			st = &OperatorStats{Family: fam}
			s.V2.OpStats[fam] = st
		}
		st.CertifiedWins += wins
		if bestDeltaMM > st.BestDeltaMM {
			st.BestDeltaMM = bestDeltaMM
		}
		cpOp := *st
		recs = append(recs, walRecord{Op: "op_stat_set", OpStat: &cpOp})

		arm := s.updateBanditLocked(req.N, fam, bestWinL, 0.0, int64(wins), uniqBasins, wins)
		cpArm := *arm
		recs = append(recs, walRecord{Op: "bandit_set", Bandit: &cpArm})
	}
	s.appendWalBatchLocked(recs...)
	bestL := s.BestL[req.N]
	seq := s.Events.CurrentSeq()
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"accepted_elites":     acc,
		"enqueued_downstream": ds,
		"new_wins":            wins,
		"best_L":              bestL,
		"server_seq":          seq,
	})
}

type V3ReportRequest struct {
	LeaseID      string           `json:"lease_id"`
	WorkerID     string           `json:"worker_id"`
	N            int              `json:"n"`
	Family       string           `json:"family"`
	Stage        string           `json:"stage"`
	Complete     bool             `json:"complete"`
	SeedBlobHash string           `json:"seed_blob_hash,omitempty"`
	SeedCount    int              `json:"seed_count,omitempty"`
	SeedBestL    float64          `json:"seed_best_L,omitempty"`
	Candidates   []EliteCandidate `json:"candidates"`
	Stats        *ReportStats     `json:"stats"`
}

func (s *State) handleV3Report(w http.ResponseWriter, r *http.Request) {
	s.gcMarkMu.RLock()
	defer s.gcMarkMu.RUnlock()
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	var req V3ReportRequest
	bundled := r.URL.Path == "/api/v3/gpu-report" || r.URL.Path == "/api/v3/cpu-report"
	var jobID string
	if bundled {
		jobID, ok = s.readBundledReport(w, r, p, &req)
		if !ok {
			return
		}
	} else if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if req.N < 1 || req.N > 1000 {
		http.Error(w, "invalid n", http.StatusBadRequest)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = p.WorkerID
	}
	if !bundled && req.SeedBlobHash != "" && !s.Blobs.Has(req.SeedBlobHash) {
		http.Error(w, "seed_blob_hash not found on server", http.StatusBadRequest)
		return
	}
	// readBundledReport already validated each candidate and committed its blob.
	if !bundled {
		for i := range req.Candidates {
			if err := s.validateV3Candidate(req.N, &req.Candidates[i]); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
		}
	}

	s.Lock()
	now := s.now()
	var recs []walRecord

	leaseMatched := false
	stage := req.Stage
	var inputHashes []string
	var parentPrio float64 = 100.0
	var seedVal int64

	var j3 *V3Job
	if bundled {
		j3 = s.V3Jobs[jobID]
		if !matchesBundledReport(j3, p, &req) {
			s.Unlock()
			http.Error(w, "active matching lease required", http.StatusForbidden)
			return
		}
		hashes := make([]string, 0, len(req.Candidates)+1)
		if req.SeedBlobHash != "" {
			hashes = append(hashes, req.SeedBlobHash)
		}
		for _, c := range req.Candidates {
			hashes = append(hashes, c.BlobHash)
		}
		s.recordBlobUploadsLocked(p, hashes...)
	} else {
		j3 = s.findLeasedV3JobLocked(req.LeaseID)
		if p.Role == RoleWorker && (j3 == nil || j3.TokenID != p.TokenID || j3.N != req.N) {
			s.Unlock()
			http.Error(w, "forbidden: active matching lease required for worker token", http.StatusForbidden)
			return
		}
	}
	if j3 != nil {
		leaseMatched = true
		if stage == "" {
			stage = j3.Stage
		}
		parentPrio = j3.Priority
		seedVal = j3.Seed
		for _, it := range j3.InputItems {
			if it.GraphHash != "" {
				inputHashes = append(inputHashes, it.GraphHash)
			}
		}
		if req.Complete {
			if j3.Stage == StageCloseCertify {
				s.pipeline.Close.add(now.Sub(j3.LeasedAt))
				s.pipeline.record(req.Stats)
			} else if j3.Stage == StageFamilySearch {
				s.pipeline.Family.record(req.Stats)
			}
			j3.Status = "completed"
			j3.session = nil
			j3.CompletedAt = now
			j3.LeaseID = ""
			j3.TokenID = ""
			j3.ExpiresAt = time.Time{}
			cp3 := *j3
			recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cp3})

			if j3.ParentV2ID != "" {
				if j2 := s.V2.Jobs[j3.ParentV2ID]; j2 != nil {
					j2.Status = "completed"
					j2.CompletedAt = now
					j2.LeaseID = ""
					j2.ExpiresAt = time.Time{}
					cp2 := *j2
					recs = append(recs, walRecord{Op: "v2_job_upsert", V2Job: &cp2})
				}
			}
		}
	}
	if stage == "" {
		stage = StageSqueezeBroad
	}

	downstream := 0
	// Handoff 1: CPU family_search -> GPU squeeze_broad seed-pack job!
	if stage == StageFamilySearch && req.SeedBlobHash != "" && req.SeedCount > 0 {
		mainL := s.mainLForLocked(req.N)
		prio := parentPrio + 15.0
		if mainL > 0 && req.SeedBestL > 0 && req.SeedBestL < mainL+0.25 {
			prio += (mainL + 0.25 - req.SeedBestL) * 40.0
		}
		sbJob := &V3Job{
			ID:           fmt.Sprintf("v3_sb_pack_n%04d_%s_%s", req.N, req.Family, randHex(4)),
			Stage:        StageSqueezeBroad,
			N:            req.N,
			Family:       req.Family,
			Seed:         seedVal,
			BatchSize:    0,
			Priority:     math.Round(prio*1000) / 1000,
			MainL:        mainL,
			SeedBlobHash: req.SeedBlobHash,
			SeedCount:    req.SeedCount,
			CreatedAt:    now,
			Status:       "pending",
		}
		s.V3Jobs[sbJob.ID] = sbJob
		s.V3JobOrder = append(s.V3JobOrder, sbJob.ID)
		cpSB := *sbJob
		recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cpSB})
		downstream++
	}

	// Handoff 2 & 3: squeeze_broad -> RefineBuffer; squeeze_refine -> close_certify; close_certify -> Elites/Wins
	acc, wins, ds2, uniqBasins, candRecs := s.ingestCandidatesLocked(
		req.N, req.Family, stage, workerID, req.Candidates, inputHashes, now,
	)
	downstream += ds2
	recs = append(recs, candRecs...)

	// Update WorkerInfo
	wi, exists := s.V2.Workers[workerID]
	if !exists {
		wi = &WorkerInfo{WorkerID: workerID}
		s.V2.Workers[workerID] = wi
	}
	wi.LastSeen = now
	if req.Complete {
		wi.JobsCompleted++
	}
	wi.ActiveStage, wi.ActiveN = s.activeWorkerStageLocked(workerID)
	if req.Stats != nil {
		recordWorkerLayoutsLocked(wi, req.Stats.Attempts, req.Stats.Throughput, now)
	}
	cpW := *wi
	recs = append(recs, walRecord{Op: "worker_set", Worker: &cpW})

	if p.TokenID != "" {
		if tokRec := s.WorkerTokens[p.TokenID]; tokRec != nil && tokRec.RevokedAt == "" {
			tokRec.LastSeen = now.Format(time.RFC3339)
			tokRec.LastWorkerID = workerID
			if req.Complete {
				tokRec.JobsCompleted++
			}
			if req.Stats != nil && req.Stats.Attempts > 0 {
				tokRec.TotalLayouts += req.Stats.Attempts
			}
			cpT := *tokRec
			recs = append(recs, walRecord{Op: "worker_token_set", WorkerToken: &cpT})
		}
	}

	// Update OpStats
	fam := normalizeFamilyName(req.Family)
	if fam == "" {
		fam = "unknown"
	}
	st, ok := s.V2.OpStats[fam]
	if !ok {
		st = &OperatorStats{Family: fam}
		s.V2.OpStats[fam] = st
	}
	if req.Complete && (stage == StageSqueezeBroad || stage == StageCloseCertify) {
		st.JobsCompleted++
	}
	if req.Stats != nil {
		st.TotalAttempts += req.Stats.Attempts
		st.TotalStage2 += req.Stats.Stage2Count
		st.TotalCPUClosed += req.Stats.CPUClosed
		st.TotalFeasible += req.Stats.FeasibleCount
		st.TotalWallSec += req.Stats.WallSec
		if st.TotalWallSec > 0 {
			st.MeanThroughput = float64(st.TotalAttempts) / st.TotalWallSec
		}
	}
	st.CertifiedWins += wins
	for _, c := range req.Candidates {
		if c.BeatsMain && c.DeltaMM > st.BestDeltaMM {
			st.BestDeltaMM = c.DeltaMM
		}
	}
	cpOp := *st
	recs = append(recs, walRecord{Op: "op_stat_set", OpStat: &cpOp})

	// Update Target completion count & UCB Bandit
	if tm := s.Targets[req.N]; tm != nil && req.Complete && stage == StageSqueezeBroad {
		tm.CompletedJobs++
		cpT := *tm
		recs = append(recs, walRecord{Op: "target_set", Target: &cpT})
	}
	if stage == StageSqueezeBroad || stage == StageSqueezeRefine || stage == StageCloseCertify {
		repBestL := 0.0
		wallSec := 0.0
		var feas int64
		if req.Stats != nil {
			repBestL = req.Stats.BestL
			wallSec = req.Stats.WallSec
			feas = req.Stats.FeasibleCount
		}
		if repBestL <= 0 && len(req.Candidates) > 0 {
			repBestL = req.Candidates[0].L
		}
		arm := s.updateBanditLocked(req.N, fam, repBestL, wallSec, feas, uniqBasins, wins)
		cpArm := *arm
		recs = append(recs, walRecord{Op: "bandit_set", Bandit: &cpArm})
	}

	s.appendWalBatchLocked(recs...)
	bestL := s.BestL[req.N]
	seq, generation := s.Events.stamp("", 0)
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"sync_epoch": s.Events.epoch, "generation": generation,
		"lease_matched":       leaseMatched,
		"accepted_elites":     acc,
		"enqueued_downstream": downstream,
		"new_wins":            wins,
		"best_L":              bestL,
		"server_seq":          seq,
	})
}

const updateWorker = "Update required: install the latest FamilyForge worker from https://github.com/koboshchan/familyforge/releases/latest (blob format 2)"

func (s *State) recordBlobUploadsLocked(p AuthPrincipal, hashes ...string) bool {
	if s.blobUploads == nil {
		s.blobUploads = map[string]int64{}
	}
	first := s.blobUploads[p.WorkerID] == 0
	s.blobUploads[p.WorkerID] += int64(len(hashes))
	s.grantTokenBlobsLocked(p.TokenID, s.now(), hashes...)
	return first
}

func (s *State) handleV3BlobUpload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	q := r.URL.Query()
	enc := q.Get("encoding")
	if len(q["format"]) != 1 || q.Get("format") != "2" || len(q["encoding"]) != 1 || (enc != "raw" && enc != "gzip") || len(q["sha256"]) != 1 || !isValidHexHash(q.Get("sha256")) {
		http.Error(w, updateWorker, http.StatusUpgradeRequired)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, MaxBlobBytes)
	defer r.Body.Close()
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read failed: "+err.Error(), http.StatusBadRequest)
		return
	}
	magic := len(body) >= 2 && body[0] == 0x1f && body[1] == 0x8b
	if magic != (enc == "gzip") || (r.Header.Get("Content-Encoding") != "" && r.Header.Get("Content-Encoding") != enc) {
		http.Error(w, "Conflicting upload encoding. "+updateWorker, http.StatusBadRequest)
		return
	}
	raw := body
	if enc == "gzip" {
		raw, err = MaybeGunzip(body)
		if err != nil {
			http.Error(w, "Invalid gzip data. "+updateWorker, http.StatusBadRequest)
			return
		}
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != q.Get("sha256") {
		http.Error(w, "Upload checksum mismatch. "+updateWorker, http.StatusBadRequest)
		return
	}
	if q.Get("n") == "" || (q.Get("dtype") != "f32" && q.Get("dtype") != "f64") {
		http.Error(w, "n and dtype=f32 or f64 required", http.StatusBadRequest)
		return
	}
	if nStr := q.Get("n"); nStr != "" {
		n, err := strconv.Atoi(nStr)
		if err != nil || n < 1 || n > 1000 {
			http.Error(w, "invalid n query param", http.StatusBadRequest)
			return
		}
		dtype := q.Get("dtype")
		switch dtype {
		case "f32":
			if len(raw) == 0 || len(raw)%(n*3*4) != 0 {
				http.Error(w, fmt.Sprintf("f32 blob length %d not a multiple of %d", len(raw), n*12), http.StatusBadRequest)
				return
			}
		default: // f64 single or batch
			if len(raw) == 0 || len(raw)%(n*3*8) != 0 {
				http.Error(w, fmt.Sprintf("f64 blob length %d not a multiple of %d", len(raw), n*24), http.StatusBadRequest)
				return
			}
		}
	}
	hash := q.Get("sha256")
	if err := s.Blobs.putVerified([]blobWrite{{hash: hash, raw: raw}}); err != nil {
		http.Error(w, "store failed: "+err.Error(), http.StatusInternalServerError)
		return
	}
	s.Lock()
	firstUpload := s.recordBlobUploadsLocked(p, hash)
	s.Unlock()
	if firstUpload {
		log.Printf("blob upload succeeded worker=%q bytes=%d", p.WorkerID, len(raw))
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"blob_hash": hash,
		"byte_len":  len(raw),
	})
}

func (s *State) handleV3BlobDownload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	hash := strings.TrimPrefix(r.URL.Path, "/api/v3/blobs/")
	hash = strings.ToLower(strings.TrimSpace(hash))
	if p.Role != RoleAdmin {
		s.Lock()
		allowed := s.canPrincipalReadBlobLocked(p, hash, s.now())
		s.Unlock()
		if !allowed {
			http.Error(w, "forbidden: blob not granted to active worker lease", http.StatusForbidden)
			return
		}
	}
	if r.Method == http.MethodHead {
		if s.Blobs.Has(hash) {
			w.WriteHeader(http.StatusOK)
		} else {
			http.NotFound(w, r)
		}
		return
	}
	raw, err := s.Blobs.Get(hash)
	if err != nil {
		if os.IsNotExist(err) {
			http.NotFound(w, r)
			return
		}
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	w.Header().Set("Cache-Control", "private, max-age=86400, immutable")
	w.Header().Set("X-Blob-Bytes", strconv.Itoa(len(raw)))
	if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") && len(raw) >= 512 {
		if gz, err := GzipBytes(raw); err == nil && (len(gz) < len(raw) || (raw[0] == 0x1f && raw[1] == 0x8b)) {
			w.Header().Set("Content-Type", "application/octet-stream")
			w.Header().Set("Content-Encoding", "gzip")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(gz)
			return
		}
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(raw)
}

func (s *State) handleV3Sync(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	since, _ := strconv.ParseInt(r.URL.Query().Get("since"), 10, 64)
	waitSec, _ := strconv.Atoi(r.URL.Query().Get("wait"))
	filterN, _ := strconv.Atoi(r.URL.Query().Get("n"))
	if waitSec < 0 {
		waitSec = 0
	}
	if waitSec > 20 {
		waitSec = 20 // Safe margin below 35s Go WriteTimeout & 100s Cloudflare timeout
	}

	if p.Role == RoleWorker && filterN == 0 && r.URL.Query().Get("compact") == "1" {
		if r.URL.Query().Get("v") == "2" {
			s.scopedSync(w, r, p, since, time.Duration(waitSec)*time.Second)
			return
		}
		s.workerSync(w, r, since, time.Duration(waitSec)*time.Second)
		return
	}

	events, curSeq, fullResync := s.Events.WaitSince(
		since,
		filterN,
		time.Duration(waitSec)*time.Second,
		r.Context().Done(),
	)

	if p.Role == RoleWorker && len(events) > 0 {
		redacted := make([]SyncEvent, len(events))
		for i, ev := range events {
			cpEv := ev
			if len(ev.Data) > 0 {
				cleanData := make(map[string]any, len(ev.Data))
				for k, v := range ev.Data {
					switch k {
					case "blob_hash", "blob_id", "worker_id", "family", "csv_text", "coords_b64":
						continue
					case "baseline_sha":
						if sVal, ok := v.(string); ok && len(sVal) > 8 {
							cleanData[k] = sVal[:8]
							continue
						}
					}
					cleanData[k] = v
				}
				cpEv.Data = cleanData
			}
			redacted[i] = cpEv
		}
		events = redacted
	}

	resp := map[string]any{
		"server_seq":  curSeq,
		"full_resync": fullResync,
		"events":      events,
	}
	s.Lock()
	if s.BaselineSHA != "" {
		bsha := s.BaselineSHA
		if p.Role == RoleWorker && len(bsha) > 8 {
			bsha = bsha[:8]
		}
		resp["baseline_sha"] = bsha
	}
	s.Unlock()

	if fullResync {
		s.Lock()
		bestSnap := make(map[int]float64, len(s.BestL))
		for n, l := range s.BestL {
			if filterN <= 0 || filterN == n {
				bestSnap[n] = l
			}
		}
		var elitesSnap map[int][]EliteCandidate
		if p.Role == RoleAdmin {
			elitesSnap = make(map[int][]EliteCandidate, len(s.V2.Elites))
			for n, pool := range s.V2.Elites {
				if filterN > 0 && filterN != n {
					continue
				}
				lim := minInt(4, len(pool))
				if lim > 0 {
					elitesSnap[n] = stripPoolForStorage(pool[:lim])
				}
			}
		}
		closedSnap := make(map[int][]string)
		for n := range s.Basins {
			if filterN > 0 && filterN != n {
				continue
			}
			if cb := s.collectClosedBasinsLocked(n, 64); len(cb) > 0 {
				closedSnap[n] = cb
			}
		}
		s.Unlock()
		resp["best_L"] = bestSnap
		if p.Role == RoleAdmin {
			resp["top_elites"] = elitesSnap
		}
		resp["closed_basins"] = closedSnap
	}

	writeJSON(w, http.StatusOK, resp)
}

func (s *State) handleV3SSE(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Time{})

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	curSeq, _ := strconv.ParseInt(r.URL.Query().Get("since"), 10, 64)
	if curSeq <= 0 {
		curSeq = s.Events.CurrentSeq()
	}
	_, _ = fmt.Fprintf(w, ": connected seq=%d\n\n", curSeq)
	flusher.Flush()

	ctxDone := r.Context().Done()
	for {
		select {
		case <-ctxDone:
			return
		default:
		}
		evs, nextSeq, _ := s.Events.WaitSince(curSeq, 0, 15*time.Second, ctxDone)
		select {
		case <-ctxDone:
			return
		default:
		}
		if len(evs) == 0 {
			if _, err := w.Write([]byte(": ping\n\n")); err != nil {
				return
			}
			flusher.Flush()
			curSeq = nextSeq
			continue
		}
		for _, ev := range evs {
			b, _ := json.Marshal(ev)
			if _, err := fmt.Fprintf(w, "id: %d\nevent: %s\ndata: %s\n\n", ev.Seq, ev.Kind, string(b)); err != nil {
				return
			}
		}
		flusher.Flush()
		curSeq = nextSeq
	}
}

func (s *State) handleV3Elites(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	n, err := strconv.Atoi(r.URL.Query().Get("n"))
	if err != nil || n < 1 || n > 1000 {
		http.Error(w, "invalid n query parameter", http.StatusBadRequest)
		return
	}
	radius, _ := strconv.Atoi(r.URL.Query().Get("radius"))
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	hydrate := r.URL.Query().Get("hydrate") == "1"

	s.Lock()
	var exact, nbrs []EliteCandidate
	if hydrate {
		exact, nbrs = s.collectElitesHydratedLocked(n, radius, limit)
	} else {
		exact, nbrs = s.collectElitesMetaLocked(n, radius, limit)
	}
	bestL := s.BestL[n]
	mainL := s.mainLForLocked(n)
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"n":               n,
		"best_L":          bestL,
		"main_L":          mainL,
		"elites":          exact,
		"neighbor_elites": nbrs,
	})
}

func (s *State) handleV3Stats(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "POST/GET mismatch", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}

	s.Lock()
	now := s.now()
	s.reclaimExpiredLocked(now)

	type stageCounts struct {
		Prepared  int `json:"prepared"`
		Pending   int `json:"pending"`
		Leased    int `json:"leased"`
		Completed int `json:"completed"`
	}
	stages := map[string]*stageCounts{
		StageFamilySearch:  {},
		StageSqueezeBroad:  {},
		StageSqueezeRefine: {},
		StageCloseCertify:  {},
		"legacy_v2":        {},
	}
	for _, j2 := range s.V2.Jobs {
		if j2 == nil {
			continue
		}
		sc := stages["legacy_v2"]
		switch j2.Status {
		case "pending":
			sc.Pending++
		case "leased":
			sc.Leased++
		case "completed":
			sc.Completed++
		}
	}
	for _, j3 := range s.V3Jobs {
		if j3 == nil {
			continue
		}
		sc, ok := stages[j3.Stage]
		if !ok {
			sc = &stageCounts{}
			stages[j3.Stage] = sc
		}
		switch j3.Status {
		case "pending":
			sc.Pending++
		case "leased":
			sc.Leased++
		case "completed":
			sc.Completed++
		}
	}
	for _, stage := range []string{StageSqueezeBroad, StageFamilySearch} {
		stages[stage].Prepared = s.waves.count(stage)
		stages[stage].Pending += stages[stage].Prepared

	}
	stages[StageSqueezeRefine].Pending += s.pendingRefineBatchesLocked()

	hasFP64, activeGPUs, activeCPUs := s.fleetCapabilitiesLocked(now)
	onlineCount := 0
	workersList := make([]map[string]any, 0, len(s.V2.Workers))
	for _, wi := range s.V2.Workers {
		if wi == nil {
			continue
		}
		online := workerOnline(wi, now)
		if online {
			onlineCount++
		}
		actStage, actN := s.activeWorkerStageLocked(wi.WorkerID)
		if actStage == "" {
			actStage = wi.ActiveStage
			actN = wi.ActiveN
		}
		workersList = append(workersList, map[string]any{
			"worker_id":                wi.WorkerID,
			"blob_uploads_since_start": s.blobUploads[wi.WorkerID],
			"device_type":              wi.DeviceType,
			"online":                   online,
			"last_seen":                wi.LastSeen.Format(time.RFC3339),
			"jobs_leased":              wi.JobsLeased,
			"jobs_completed":           wi.JobsCompleted,
			"total_layouts":            wi.TotalLayouts,
			"active_stage":             actStage,
			"active_n":                 actN,
			"last_throughput":          workerEffectiveThroughputLocked(wi, now),
			"version":                  wi.Version,
			"build":                    wi.Build,
			"capabilities":             wi.Capabilities,
		})
	}
	sort.Slice(workersList, func(i, j int) bool {
		return workersList[i]["last_seen"].(string) > workersList[j]["last_seen"].(string)
	})

	// Closest-to-main leaderboard
	type leaderItem struct {
		N        int     `json:"n"`
		BestL    float64 `json:"best_L"`
		MainL    float64 `json:"main_L"`
		GapMM    float64 `json:"gap_mm"`
		Closed   bool    `json:"closed"`
		Family   string  `json:"family"`
		WorkerID string  `json:"worker_id"`
		BlobHash string  `json:"blob_hash"`
	}
	leaders := make([]leaderItem, 0, len(s.V2.Elites))
	for n, pool := range s.V2.Elites {
		if len(pool) == 0 {
			continue
		}
		mainL := s.mainLForLocked(n)
		if mainL <= 0 {
			continue
		}
		top := pool[0]
		leaders = append(leaders, leaderItem{
			N:        n,
			BestL:    top.L,
			MainL:    mainL,
			GapMM:    (top.L - mainL) * 1000.0,
			Closed:   top.Closed,
			Family:   top.Family,
			WorkerID: top.WorkerID,
			BlobHash: top.BlobHash,
		})
	}
	sort.Slice(leaders, func(i, j int) bool { return leaders[i].GapMM < leaders[j].GapMM })
	if len(leaders) > 25 {
		leaders = leaders[:25]
	}

	// Bandit leaderboard
	type banditRow struct {
		Key          string  `json:"key"`
		Tier         string  `json:"tier"`
		Family       string  `json:"family"`
		Pulls        int     `json:"pulls"`
		MeanReward   float64 `json:"mean_reward"`
		BestGapMM    float64 `json:"best_gap_mm"`
		UniqueBasins int     `json:"unique_basins"`
		Wins         int     `json:"wins"`
	}
	banditRows := make([]banditRow, 0, len(s.Bandit))
	for _, arm := range s.Bandit {
		if arm == nil || arm.Pulls <= 0 {
			continue
		}
		gapMM := 999999.0
		if arm.BestGapToMain < 900 {
			gapMM = arm.BestGapToMain * 1000.0
		}
		banditRows = append(banditRows, banditRow{
			Key:          arm.Key,
			Tier:         arm.Tier,
			Family:       arm.Family,
			Pulls:        arm.Pulls,
			MeanReward:   math.Round((arm.RewardSum/float64(arm.Pulls))*10000) / 10000,
			BestGapMM:    math.Round(gapMM*1000) / 1000,
			UniqueBasins: arm.UniqueBasins,
			Wins:         arm.Wins,
		})
	}
	sort.Slice(banditRows, func(i, j int) bool { return banditRows[i].MeanReward > banditRows[j].MeanReward })
	if len(banditRows) > 25 {
		banditRows = banditRows[:25]
	}

	// Certified wins
	winsSummary := make([]map[string]any, 0, len(s.V2.CertifiedWins))
	winNs := make([]int, 0, len(s.V2.CertifiedWins))
	for k := range s.V2.CertifiedWins {
		winNs = append(winNs, k)
	}
	sort.Ints(winNs)
	for _, n := range winNs {
		c := s.V2.CertifiedWins[n]
		winsSummary = append(winsSummary, map[string]any{
			"n":          n,
			"L_literal":  c.CertifiedLiteral,
			"L_pandas":   c.CertifiedPandas,
			"delta_mm":   c.DeltaMM,
			"family":     c.Family,
			"worker_id":  c.WorkerID,
			"updated_at": c.UpdatedAt,
		})
	}

	refineItems := s.totalRefineItemsLocked()
	ready, waiting, oldest := s.refineReadinessLocked(now)
	autoWave := s.AutoWave
	totalTargets := len(s.Targets)
	totalRequeues := s.V2.TotalRequeues
	dedup := s.Dedup
	eliteGroups := len(s.V2.Elites)

	evaluatedTargets := 0
	exactTies := 0
	nonDustWins := 0
	targetsScoreDelta := 0.0
	for n, tm := range s.Targets {
		if tm == nil || n <= 0 {
			continue
		}
		pool := s.V2.Elites[n]
		if tm.CompletedJobs > 0 || len(pool) > 0 {
			evaluatedTargets++
		}
		if tm.MainL > 0 && len(pool) > 0 {
			bestL := pool[0].L
			diff := bestL - tm.MainL
			if diff <= -1e-6 {
				nonDustWins++
				targetsScoreDelta += diff / math.Sqrt(float64(n))
			} else if math.Abs(diff) < 1e-6 {
				exactTies++
			}
		}
	}

	opsCopy := make(map[string]OperatorStats, len(s.V2.OpStats))
	for k, v := range s.V2.OpStats {
		if v != nil {
			opsCopy[k] = *v
		}
	}
	seq := s.Events.CurrentSeq()
	baseSHA := s.BaselineSHA
	baseScore := s.BaselineScore
	baseUpd := s.BaselineUpdatedAt
	pipeline := s.pipeline
	waitingCPU := len(s.waiters)
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"pipeline": pipeline, "waiting_cpu": waitingCPU,
		"server_seq": seq,
		"baseline": map[string]any{
			"sha":        baseSHA,
			"score":      baseScore,
			"updated_at": baseUpd,
		},
		"queues": map[string]any{
			"stages":                stages,
			"refine_buffer_items":   refineItems,
			"refine_buffer_groups":  ready + waiting,
			"refine_ready_groups":   ready,
			"refine_waiting_groups": waiting,
			"refine_oldest_sec":     oldest,
			"total_targets":         totalTargets,
			"total_requeues":        totalRequeues,
			"auto_wave":             autoWave,
		},
		"sweep_summary": map[string]any{
			"total_targets":       totalTargets,
			"evaluated_targets":   evaluatedTargets,
			"exact_ties":          exactTies,
			"non_dust_wins":       nonDustWins,
			"targets_score_delta": targetsScoreDelta,
		},
		"fleet": map[string]any{
			"online_workers":   onlineCount,
			"total_workers":    len(workersList),
			"high_fp64_online": hasFP64,
			"active_gpus":      activeGPUs,
			"active_cpus":      activeCPUs,
			"workers":          workersList,
		},
		"dedup":           dedup,
		"elite_groups":    eliteGroups,
		"closest_to_main": leaders,
		"bandit_top":      banditRows,
		"certified_wins":  winsSummary,
		"operator_stats":  opsCopy,
	})
}
