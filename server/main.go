package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func (s *State) now() time.Time {
	if s.Now != nil {
		return s.Now()
	}
	return time.Now().UTC()
}

func (s *State) auth(r *http.Request) (string, bool) {
	tok := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
	if tok == "" {
		return "", false
	}
	if dev, ok := s.Tokens[tok]; ok {
		return dev, true
	}
	if s.SharedToken != "" && tok == s.SharedToken {
		wid := strings.TrimSpace(r.Header.Get("X-Worker-ID"))
		if wid == "" {
			wid = "shared-worker"
		}
		return wid, true
	}
	return "", false
}

func writeJSON(w http.ResponseWriter, code int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(payload)
}

func readJSON(w http.ResponseWriter, r *http.Request, dst any) error {
	r.Body = http.MaxBytesReader(w, r.Body, MaxV2BodyBytes)
	defer r.Body.Close()
	data, err := io.ReadAll(r.Body)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, dst)
}

// ---------------------------------------------------------------------------
// Legacy v1 /exchange handler (100% unchanged semantics)
// ---------------------------------------------------------------------------

func (s *State) handle(w http.ResponseWriter, r *http.Request) {
	if r.Method != "POST" {
		http.Error(w, "POST required", 405)
		return
	}
	device, ok := s.Tokens[strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")]
	if !ok {
		http.Error(w, "unauthorized", 401)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, 16384)
	defer r.Body.Close()
	var b strings.Builder
	tmp := make([]byte, 2048)
	for {
		n, e := r.Body.Read(tmp)
		b.Write(tmp[:n])
		if b.Len() > 16384 {
			http.Error(w, "too large", 413)
			return
		}
		if e != nil {
			if e.Error() != "EOF" {
				http.Error(w, "read error", 400)
				return
			}
			break
		}
	}
	f := strings.SplitN(b.String(), "\t", 4)
	if len(f) != 4 || f[0] != device {
		http.Error(w, "bad device or payload", 400)
		return
	}
	n, e1 := strconv.Atoi(f[1])
	l, e2 := strconv.ParseFloat(f[2], 64)
	if e1 != nil || e2 != nil || n < 1 || n > 1000 || math.IsNaN(l) || math.IsInf(l, 0) || l < math.Sqrt(float64(n))-1e-6 || l > 1000 || strings.ContainsAny(f[3], "\r\n") {
		http.Error(w, "invalid candidate", 400)
		return
	}
	s.Lock()
	defer s.Unlock()
	s.Exchanges++
	entry := Entry{device, n, l, f[3], s.now().Format(time.RFC3339)}
	h := s.Hall[n]
	duplicate := false
	for _, v := range h {
		if v.Genome == entry.Genome {
			duplicate = true
		}
	}
	if !duplicate {
		h = append(h, entry)
		sort.Slice(h, func(i, j int) bool { return h[i].L < h[j].L })
		if len(h) > 8 {
			h = h[:8]
		}
		s.Hall[n] = h
	}
	atomicWriteJSON(s.Path, s.Hall)
	w.Header().Set("Content-Type", "text/plain")
	for target, entries := range s.Hall {
		if target == n || abs(target-n) <= 5 {
			for _, v := range entries {
				if v.Device != device {
					fmt.Fprintf(w, "%d\t%s\n", target, v.Genome)
					break
				}
			}
		}
	}
}

// ---------------------------------------------------------------------------
// v2 Endpoints: 100% wire-compatible, backed by unified v3 blob/WAL store
// ---------------------------------------------------------------------------

type SeedJobSpec struct {
	N         int     `json:"n"`
	Family    string  `json:"family"`
	BatchSize int     `json:"batch_size"`
	Seed      int64   `json:"seed"`
	Priority  float64 `json:"priority"`
	MainL     float64 `json:"main_L"`
}

type SeedRequest struct {
	Jobs    []SeedJobSpec `json:"jobs"`
	Replace bool          `json:"replace"`
}

func (s *State) handleV2Seed(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	var req SeedRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	s.Lock()
	var recs []walRecord
	if req.Replace {
		s.V2.Jobs = map[string]*Job{}
		s.V2.JobOrder = []string{}
		recs = append(recs, walRecord{Op: "v2_jobs_replace"})
	}
	added := 0
	dirtyTargets := map[int]bool{}
	for _, spec := range req.Jobs {
		if spec.N < 1 || spec.N > 1000 || strings.TrimSpace(spec.Family) == "" {
			continue
		}
		id := fmt.Sprintf("n%04d_%s_s%d", spec.N, spec.Family, spec.Seed)
		if _, exists := s.V2.Jobs[id]; exists {
			continue
		}
		bs := spec.BatchSize
		if bs < 0 {
			bs = 0 // 0 => worker auto-sizes for its GPU/CPU
		}
		j := &Job{
			ID:        id,
			N:         spec.N,
			Family:    spec.Family,
			BatchSize: bs,
			Seed:      spec.Seed,
			Priority:  spec.Priority,
			MainL:     spec.MainL,
			Status:    "pending",
		}
		s.V2.Jobs[id] = j
		s.V2.JobOrder = append(s.V2.JobOrder, id)
		cp := *j
		recs = append(recs, walRecord{Op: "v2_job_upsert", V2Job: &cp})
		added++

		tm, ok := s.Targets[spec.N]
		if !ok {
			tm = &TargetMeta{
				N:            spec.N,
				MainL:        spec.MainL,
				Tier:         inferTier(spec.N, spec.MainL),
				BasePriority: spec.Priority,
			}
			s.Targets[spec.N] = tm
		}
		if spec.MainL > 0 && tm.MainL <= 0 {
			tm.MainL = spec.MainL
		}
		if spec.Priority > tm.BasePriority {
			tm.BasePriority = spec.Priority
		}
		addUniqueStr(&tm.Families, spec.Family)
		dirtyTargets[spec.N] = true
	}
	for n := range dirtyTargets {
		cpT := *s.Targets[n]
		recs = append(recs, walRecord{Op: "target_set", Target: &cpT})
	}
	s.appendWalBatchLocked(recs...)
	total := len(s.V2.Jobs)
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"added":      added,
		"total_jobs": total,
	})
}

type LeaseRequest struct {
	Build       int      `json:"build"`
	WorkerID    string   `json:"worker_id"`
	DeviceType  string   `json:"device_type"`
	Families    []string `json:"families"`
	LeaseTTLSec int      `json:"lease_ttl_sec"`
	EliteRadius int      `json:"elite_radius"`
	EliteLimit  int      `json:"elite_limit"`
}

func (s *State) hydrateEliteLocked(c EliteCandidate) EliteCandidate {
	if c.CoordsB64 == "" && c.BlobHash != "" {
		if b64, err := s.Blobs.GetCoordsB64(c.BlobHash); err == nil {
			c.CoordsB64 = b64
		}
	}
	return c
}

func (s *State) collectElitesHydratedLocked(n, radius, limit int) ([]EliteCandidate, []EliteCandidate) {
	if limit <= 0 {
		limit = 8
	}
	exact := []EliteCandidate{}
	if list, ok := s.V2.Elites[n]; ok {
		for i := 0; i < len(list) && i < limit; i++ {
			exact = append(exact, s.hydrateEliteLocked(list[i]))
		}
	}
	neighbors := []EliteCandidate{}
	if radius > 0 {
		for dn := -radius; dn <= radius; dn++ {
			if dn == 0 {
				continue
			}
			m := n + dn
			if m < 1 || m > 1000 {
				continue
			}
			if list, ok := s.V2.Elites[m]; ok && len(list) > 0 {
				neighbors = append(neighbors, s.hydrateEliteLocked(list[0]))
				if len(neighbors) >= limit {
					break
				}
			}
		}
	}
	return exact, neighbors
}

func (s *State) handleV2Lease(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireAdmin(w, r)
	if !ok {
		return
	}
	authDev := p.WorkerID
	var req LeaseRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if needsUpdate(r.Context(), req.Build) {
		s.emptyUpdateLease(w)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = authDev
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
	famAllow := map[string]bool{}
	for _, f := range req.Families {
		famAllow[f] = true
	}

	s.Lock()
	now := s.now()
	reclaimed := s.reclaimExpiredLocked(now)

	wi, exists := s.V2.Workers[workerID]
	if !exists {
		wi = &WorkerInfo{WorkerID: workerID}
		s.V2.Workers[workerID] = wi
	}
	wi.LastSeen = now
	wi.Version = "v2"
	if req.DeviceType != "" {
		wi.DeviceType = req.DeviceType
	}

	var picked *Job
	for _, id := range s.V2.JobOrder {
		j := s.V2.Jobs[id]
		if j == nil || j.Status != "pending" {
			continue
		}
		if len(famAllow) > 0 && !famAllow[j.Family] {
			continue
		}
		if picked == nil || j.Priority > picked.Priority {
			picked = j
		}
	}
	if picked == nil {
		wi.ActiveStage = ""
		wi.ActiveN = 0
		cpW := *wi
		s.appendWalLocked(walRecord{Op: "worker_set", Worker: &cpW})
		s.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{
			"job":         nil,
			"queue_empty": true,
			"reclaimed":   reclaimed,
		})
		return
	}

	picked.Status = "leased"
	picked.LeaseID = "ls_" + randHex(8)
	picked.WorkerID = workerID
	picked.LeasedAt = now
	picked.ExpiresAt = now.Add(time.Duration(ttl) * time.Second)
	wi.JobsLeased++
	wi.ActiveStage = "legacy_v2"
	wi.ActiveN = picked.N

	cpJ := *picked
	cpW := *wi
	s.appendWalBatchLocked(
		walRecord{Op: "v2_job_upsert", V2Job: &cpJ},
		walRecord{Op: "worker_set", Worker: &cpW},
	)

	radius := req.EliteRadius
	if radius <= 0 {
		radius = 3
	}
	exact, nbrs := s.collectElitesHydratedLocked(picked.N, radius, req.EliteLimit)
	var bestL float64
	if len(exact) > 0 {
		bestL = exact[0].L
	}
	jobOut := *picked
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"job":             jobOut,
		"lease_id":        jobOut.LeaseID,
		"expires_at":      jobOut.ExpiresAt.Format(time.RFC3339),
		"elites":          exact,
		"neighbor_elites": nbrs,
		"best_L":          bestL,
		"reclaimed":       reclaimed,
	})
}

type HeartbeatRequest struct {
	LeaseID   string `json:"lease_id"`
	WorkerID  string `json:"worker_id"`
	ExtendSec int    `json:"extend_sec"`
}

func (s *State) handleV2Heartbeat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireAdmin(w, r)
	if !ok {
		return
	}
	authDev := p.WorkerID
	var req HeartbeatRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json", http.StatusBadRequest)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = authDev
	}
	ext := req.ExtendSec
	if ext <= 0 {
		ext = s.DefaultTTLSec
	}

	s.Lock()
	now := s.now()
	s.reclaimExpiredLocked(now)

	var target *Job
	for _, j := range s.V2.Jobs {
		if j != nil && j.LeaseID == req.LeaseID && j.Status == "leased" {
			target = j
			break
		}
	}
	if target == nil || target.WorkerID != workerID {
		s.Unlock()
		http.Error(w, "lease expired or owned by another worker", http.StatusConflict)
		return
	}
	target.ExpiresAt = now.Add(time.Duration(ext) * time.Second)
	var recs []walRecord
	cpJ := *target
	recs = append(recs, walRecord{Op: "v2_job_upsert", V2Job: &cpJ})
	if wi, ok := s.V2.Workers[workerID]; ok && wi != nil {
		wi.LastSeen = now
		cpW := *wi
		recs = append(recs, walRecord{Op: "worker_set", Worker: &cpW})
	}
	s.appendWalBatchLocked(recs...)
	leaseID := target.LeaseID
	expStr := target.ExpiresAt.Format(time.RFC3339)
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"lease_id":   leaseID,
		"expires_at": expStr,
	})
}

type ReportStats struct {
	Pipeline      *clientTiming `json:"pipeline,omitempty"`
	Attempts      int64         `json:"attempts"`
	Stage2Count   int64         `json:"stage2_count"`
	CPUClosed     int64         `json:"cpu_closed"`
	FeasibleCount int64         `json:"feasible_count"`
	WallSec       float64       `json:"wall_sec"`
	Throughput    float64       `json:"throughput"`
	BestL         float64       `json:"best_L"`
	BestDeltaL    float64       `json:"best_delta_L"`
}

type ReportRequest struct {
	LeaseID    string           `json:"lease_id"`
	WorkerID   string           `json:"worker_id"`
	N          int              `json:"n"`
	Family     string           `json:"family"`
	Complete   bool             `json:"complete"`
	Candidates []EliteCandidate `json:"candidates"`
	Stats      *ReportStats     `json:"stats"`
}

func validateCandidate(n int, c *EliteCandidate) error {
	if n < 1 || n > 1000 {
		return fmt.Errorf("invalid n=%d", n)
	}
	if math.IsNaN(c.L) || math.IsInf(c.L, 0) || c.L < math.Sqrt(float64(n))-1e-6 || c.L > 1000 {
		return fmt.Errorf("invalid L=%v for n=%d", c.L, n)
	}
	if c.CoordsB64 != "" {
		raw, err := base64.StdEncoding.DecodeString(c.CoordsB64)
		if err != nil {
			return fmt.Errorf("invalid coords_b64: %w", err)
		}
		if len(raw) != n*3*8 {
			return fmt.Errorf("coords_b64 byte length %d != %d", len(raw), n*3*8)
		}
	}
	return nil
}

func (s *State) handleV2Report(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireAdmin(w, r)
	if !ok {
		return
	}
	authDev := p.WorkerID
	var req ReportRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	workerID := strings.TrimSpace(req.WorkerID)
	if workerID == "" {
		workerID = authDev
	}
	if req.N < 1 || req.N > 1000 {
		http.Error(w, "invalid n", http.StatusBadRequest)
		return
	}
	for i := range req.Candidates {
		if err := validateCandidate(req.N, &req.Candidates[i]); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
	}

	s.Lock()
	now := s.now()
	var recs []walRecord

	leaseMatched := false
	if req.LeaseID != "" {
		for _, j := range s.V2.Jobs {
			if j != nil && j.LeaseID == req.LeaseID {
				leaseMatched = true
				if req.Complete {
					j.Status = "completed"
					j.CompletedAt = now
					j.LeaseID = ""
					j.ExpiresAt = time.Time{}
					cpJ := *j
					recs = append(recs, walRecord{Op: "v2_job_upsert", V2Job: &cpJ})
				}
				break
			}
		}
	}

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

	acceptedElites, newWins, _, uniqBasins, candRecs := s.ingestCandidatesLocked(
		req.N, req.Family, "legacy_v2", workerID, req.Candidates, nil, now,
	)
	recs = append(recs, candRecs...)

	fam := req.Family
	if fam == "" {
		fam = "unknown"
	}
	st, ok := s.V2.OpStats[fam]
	if !ok {
		st = &OperatorStats{Family: fam}
		s.V2.OpStats[fam] = st
	}
	if req.Complete {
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
	st.CertifiedWins += newWins
	for _, c := range req.Candidates {
		if c.BeatsMain && c.DeltaMM > st.BestDeltaMM {
			st.BestDeltaMM = c.DeltaMM
		}
	}
	cpOp := *st
	recs = append(recs, walRecord{Op: "op_stat_set", OpStat: &cpOp})

	if tm := s.Targets[req.N]; tm != nil && req.Complete {
		tm.CompletedJobs++
		cpT := *tm
		recs = append(recs, walRecord{Op: "target_set", Target: &cpT})
	}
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
	arm := s.updateBanditLocked(req.N, fam, repBestL, wallSec, feas, uniqBasins, newWins)
	cpArm := *arm
	recs = append(recs, walRecord{Op: "bandit_set", Bandit: &cpArm})

	s.appendWalBatchLocked(recs...)

	pool := s.V2.Elites[req.N]
	var bestL float64
	if len(pool) > 0 {
		bestL = pool[0].L
	}
	poolSize := len(pool)
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"lease_matched":   leaseMatched,
		"accepted_elites": acceptedElites,
		"elite_pool_size": poolSize,
		"new_wins":        newWins,
		"best_L":          bestL,
	})
}

func (s *State) handleV2Elites(w http.ResponseWriter, r *http.Request) {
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
	if limit <= 0 {
		limit = 8
	}
	s.Lock()
	exact, nbrs := s.collectElitesHydratedLocked(n, radius, limit)
	s.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"n":               n,
		"elites":          exact,
		"neighbor_elites": nbrs,
	})
}

func (s *State) handleV2Stats(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	s.Lock()
	s.reclaimExpiredLocked(s.now())
	pending, leased, completed := 0, 0, 0
	for _, j := range s.V2.Jobs {
		if j == nil {
			continue
		}
		switch j.Status {
		case "pending":
			pending++
		case "leased":
			leased++
		case "completed":
			completed++
		}
	}
	winsSummary := []map[string]any{}
	ns := make([]int, 0, len(s.V2.CertifiedWins))
	for k := range s.V2.CertifiedWins {
		ns = append(ns, k)
	}
	sort.Ints(ns)
	for _, n := range ns {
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
	payload := map[string]any{
		"queue": map[string]int{
			"total":          len(s.V2.Jobs),
			"pending":        pending,
			"leased":         leased,
			"completed":      completed,
			"total_requeues": s.V2.TotalRequeues,
		},
		"elite_groups":   len(s.V2.Elites),
		"certified_wins": winsSummary,
		"operator_stats": s.V2.OpStats,
		"workers":        s.V2.Workers,
	}
	b, _ := json.Marshal(payload)
	s.Unlock()
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(b)
}

func (s *State) handleV2ExportFinalCSV(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	s.Lock()
	ns := make([]int, 0, len(s.V2.CertifiedWins))
	for k := range s.V2.CertifiedWins {
		ns = append(ns, k)
	}
	sort.Ints(ns)
	var b strings.Builder
	b.WriteString("id,x,y,deg\n")
	for _, n := range ns {
		csvTxt := s.V2.CertifiedWins[n].CSVText
		if csvTxt == "" {
			if loaded, err := s.Blobs.GetCertifiedCSV(n); err == nil {
				csvTxt = loaded
			}
		}
		lines := strings.Split(strings.TrimRight(csvTxt, "\r\n"), "\n")
		for idx, line := range lines {
			if idx == 0 && strings.TrimSpace(line) == "id,x,y,deg" {
				continue
			}
			if strings.TrimSpace(line) != "" {
				b.WriteString(strings.TrimRight(line, "\r"))
				b.WriteByte('\n')
			}
		}
	}
	s.Unlock()
	w.Header().Set("Content-Type", "text/csv")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(b.String()))
}

func (s *State) buildMux() *http.ServeMux {
	mux := http.NewServeMux()
	// Public aggregate stats + best-current scores/n/summary + AI onboarding instructions (never secrets, layouts, coordinates, hashes, or solver families)
	mux.HandleFunc("/", s.handlePublicRoot)
	mux.HandleFunc("/api/public/stats", s.handlePublicStats)
	mux.HandleFunc("/llms.txt", s.handleLLMsTxt)

	// Token-authenticated admin dashboard & per-person revocable worker token management
	mux.HandleFunc("/dashboard", s.handleAdminDashboard)
	mux.HandleFunc("/admin", s.handleAdminDashboard)
	mux.HandleFunc("/api/v3/admin/blobs/gc", s.handleBlobGC)
	mux.HandleFunc("/api/v3/admin/tokens", s.handleV3AdminTokens)
	mux.HandleFunc("/api/v3/admin/tokens/revoke", s.handleV3AdminTokensRevoke)

	// Legacy v1 endpoints (admin only)
	mux.HandleFunc("/exchange", s.handle)
	mux.HandleFunc("/targets", func(w http.ResponseWriter, r *http.Request) {
		if _, ok := s.requireAdmin(w, r); !ok {
			return
		}
		fmt.Fprint(w, "5,10,11,17,18,19,52,55,101")
	})

	// Legacy v2 endpoints (admin only)
	mux.HandleFunc("/api/v2/jobs/seed", s.handleV2Seed)
	mux.HandleFunc("/api/v2/lease", s.handleV2Lease)
	mux.HandleFunc("/api/v2/heartbeat", s.handleV2Heartbeat)
	mux.HandleFunc("/api/v2/report", s.handleV2Report)
	mux.HandleFunc("/api/v2/elites", s.handleV2Elites)
	mux.HandleFunc("/api/v2/stats", s.handleV2Stats)
	mux.HandleFunc("/api/v2/export/final.csv", s.handleV2ExportFinalCSV)

	// v3 Heterogeneous Staged Pipeline & Live State Sync endpoints
	// Share only the finite worker operations with the WebSocket transport.
	workerMux := http.NewServeMux()
	for _, m := range []*http.ServeMux{mux, workerMux} {
		m.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "ok\n") })
		m.HandleFunc("/api/v3/worker/session", s.handleV3WorkerSession)
		m.HandleFunc("/api/v3/targets/seed", s.handleV3TargetsSeed)
		m.HandleFunc("/api/v3/lease", s.handleV3Lease)
		m.HandleFunc("/api/v3/offline-report", s.handleOfflineReport)
		m.HandleFunc("/api/v3/heartbeat", s.handleV3Heartbeat)
		m.HandleFunc("/api/v3/release", s.handleV3Release)
		m.HandleFunc("/api/v3/candidates", s.handleV3Candidates)
		m.HandleFunc("/api/v3/report", s.handleV3Report)
		m.HandleFunc("/api/v3/blobs", s.handleV3BlobUpload)
		m.HandleFunc("/api/v3/blobs/", s.handleV3BlobDownload)
		m.HandleFunc("/api/v3/baseline/merged.csv", s.handleV3BaselineMergedCSV)
		m.HandleFunc("/api/v3/baseline/refresh", s.handleV3BaselineRefresh)
		m.HandleFunc("/api/v3/sync", s.handleV3Sync)
		m.HandleFunc("/api/v3/stats", s.handleV3Stats)
	}
	workerMux.HandleFunc("/api/v3/gpu-report", s.handleV3Report)
	workerMux.HandleFunc("/api/v3/cpu-report", s.handleV3Report)
	mux.HandleFunc("/api/v3/ws", s.workerSocket(workerMux))
	mux.HandleFunc("/api/v3/events", s.handleV3SSE)
	mux.HandleFunc("/api/v3/elites", s.handleV3Elites)
	mux.HandleFunc("/api/v3/export/final.csv", s.handleV2ExportFinalCSV)
	return mux
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func main() {
	addr := flag.String("listen", "127.0.0.1:18379", "listen address (e.g. 0.0.0.0:18379)")
	path := flag.String("state", "hall.json", "legacy v1 hall state file")
	v2Path := flag.String("v2-state", "forge_v2_state.json", "v2 job/elite/stats state file (migrated on first v3 boot)")
	dataDir := flag.String("data-dir", "", "v3 split storage directory (defaults to dirname of -v2-state)")
	blobDir := flag.String("blob-dir", os.Getenv("FAMILYFORGE_BLOB_DIR"), "blob directory (defaults to data-dir/blobs); mount separately for another volume")
	gcOnce := flag.Bool("blob-gc-once", false, "offline maintenance: collect blobs once and exit; server must be stopped")
	gcInterval := flag.Duration("blob-gc-interval", 6*time.Hour, "periodic blob GC interval (0 disables)")
	gcGrace := flag.Duration("blob-gc-grace", time.Hour, "minimum unused blob age before GC (must be positive)")
	ttl := flag.Int("lease-ttl", DefaultLeaseTTL, "default job lease TTL in seconds")
	autoWave := flag.Bool("auto-wave", true, "enable adaptive UCB auto-wave replenishment for v3 workers")
	poolGap := flag.Int("pool-gap", DefaultPoolGap, "pending batch imbalance that pauses the faster split pool")
	flag.Parse()
	if *poolGap < 1 {
		log.Fatal("-pool-gap must be positive")
	}
	if *gcGrace <= 0 || *gcInterval < 0 {
		log.Fatal("blob GC grace must be positive and interval nonnegative")
	}

	tokens := map[string]string{}
	for _, item := range strings.Split(os.Getenv("FAMILYFORGE_DEVICES"), ",") {
		f := strings.SplitN(item, "=", 2)
		if len(f) == 2 && f[0] != "" && f[1] != "" {
			tokens[f[1]] = f[0]
		}
	}
	shared := strings.TrimSpace(os.Getenv("FAMILYFORGE_SHARED_TOKEN"))
	if len(tokens) == 0 && shared == "" && !*gcOnce {
		log.Fatal("set FAMILYFORGE_DEVICES=device=token,... or FAMILYFORGE_SHARED_TOKEN=...")
	}

	resolvedDir := *dataDir
	if resolvedDir == "" && *v2Path != "" {
		resolvedDir = filepath.Dir(*v2Path)
	}

	if *blobDir != "" && resolvedDir != "" {
		if _, err := os.Stat(filepath.Join(resolvedDir, "state_meta.json")); err == nil {
			if _, err := os.Stat(filepath.Join(*blobDir, "blobs.sqlite3")); err != nil {
				log.Fatalf("existing state requires migrated blob volume: %v", err)
			}
		}
	}
	s := newStateWithBlobDir(tokens, shared, *path, *v2Path, resolvedDir, *blobDir, *ttl, *autoWave)
	s.gcGrace = *gcGrace
	s.PoolGap = *poolGap
	if *gcOnce {
		defer s.Close()
		result, err := s.CollectBlobGarbage(*gcGrace)
		if err != nil {
			log.Fatal(err)
		}
		raw, _ := json.Marshal(result)
		fmt.Println(string(raw))
		return
	}
	s.StartBlobGC(*gcInterval)
	s.startWaveReserve()
	s.StartFlusher(60 * time.Second)
	s.StartBaselineWatcher(2 * time.Minute)

	srv := &http.Server{
		Addr:              *addr,
		Handler:           s.buildMux(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       35 * time.Second,
		WriteTimeout:      35 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	shutdownDone := make(chan struct{})
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		sig := <-sigCh
		log.Printf("Received %v; shutting down HTTP server and flushing v3 snapshot...", sig)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		s.Close()
		close(shutdownDone)
	}()

	log.Printf("FamilyForge v3 server listening on %s (data_dir=%s, v2_migration=%s, lease_ttl=%ds, auto_wave=%v)",
		*addr, resolvedDir, *v2Path, *ttl, *autoWave)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		s.Close()
		log.Fatal(err)
	}
	<-shutdownDone
}
