package main

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

type walRecord struct {
	Seq         int64              `json:"seq"`
	Op          string             `json:"op"`
	N           int                `json:"n,omitempty"`
	ID          string             `json:"id,omitempty"`
	V2Job       *Job               `json:"v2_job,omitempty"`
	V3Job       *V3Job             `json:"v3_job,omitempty"`
	Refine      []CandidateItem    `json:"refine,omitempty"`
	Elites      []EliteCandidate   `json:"elites,omitempty"`
	BestL       float64            `json:"best_L,omitempty"`
	Win         *EliteCandidate    `json:"win,omitempty"`
	Basin       *BasinRecord       `json:"basin,omitempty"`
	OpStat      *OperatorStats     `json:"op_stat,omitempty"`
	Worker      *WorkerInfo        `json:"worker,omitempty"`
	Target      *TargetMeta        `json:"target,omitempty"`
	Bandit      *BanditArm         `json:"bandit,omitempty"`
	Requeue     *int               `json:"requeue,omitempty"`
	Dedup       *DedupStats        `json:"dedup,omitempty"`
	AutoW       *bool              `json:"auto_wave,omitempty"`
	SeedCur     *int64             `json:"seed_cur,omitempty"`
	WorkerToken *WorkerTokenRecord `json:"worker_token,omitempty"`
}

func randHex(nBytes int) string {
	b := make([]byte, nBytes)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

func atomicWriteBytes(path string, data []byte) error {
	if path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.%s.tmp", path, randHex(4))
	if err := os.WriteFile(tmp, data, 0600); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

func atomicWriteJSON(path string, v any) {
	if path == "" {
		return
	}
	data, err := json.Marshal(v)
	if err != nil {
		return
	}
	_ = atomicWriteBytes(path, data)
}

func NewState(tokens map[string]string, sharedToken, v1Path, v2Path string, defaultTTL int) *State {
	dataDir := ""
	if v2Path != "" {
		dataDir = filepath.Dir(v2Path)
	}
	return NewStateWithDir(tokens, sharedToken, v1Path, v2Path, dataDir, defaultTTL, false)
}

func NewStateWithDir(tokens map[string]string, sharedToken, v1Path, v2Path, dataDir string, defaultTTL int, autoWave bool) *State {
	return newStateWithBlobDir(tokens, sharedToken, v1Path, v2Path, dataDir, "", defaultTTL, autoWave)
}

func newStateWithBlobDir(tokens map[string]string, sharedToken, v1Path, v2Path, dataDir, blobDir string, defaultTTL int, autoWave bool) *State {
	if defaultTTL <= 0 {
		defaultTTL = DefaultLeaseTTL
	}
	s := &State{
		Hall:          map[int][]Entry{},
		Tokens:        tokens,
		SharedToken:   sharedToken,
		Path:          v1Path,
		V2Path:        v2Path,
		DataDir:       dataDir,
		DefaultTTLSec: defaultTTL,
		PoolGap:       DefaultPoolGap,
		V2: V2Store{
			Jobs:          map[string]*Job{},
			JobOrder:      []string{},
			Elites:        map[int][]EliteCandidate{},
			CertifiedWins: map[int]EliteCandidate{},
			OpStats:       map[string]*OperatorStats{},
			Workers:       map[string]*WorkerInfo{},
		},
		V3Jobs:        map[string]*V3Job{},
		V3JobOrder:    []string{},
		RefineBuffer:  map[int][]CandidateItem{},
		Basins:        map[int]map[string]*BasinRecord{},
		BestL:         map[int]float64{},
		Targets:       map[int]*TargetMeta{},
		Bandit:        map[string]*BanditArm{},
		AutoWave:      autoWave,
		NextAutoSeed:  2026121700,
		BaselineMainL: map[int]float64{},
		BaselineBlobs: map[int]string{},
		WorkerTokens:  map[string]*WorkerTokenRecord{},
		Blobs:         NewBlobStoreAt(dataDir, blobDir),
		Events:        NewEventBus(EventRingSize),
		StartedAt:     time.Now().UTC(),
		Now:           func() time.Time { return time.Now().UTC() },
	}

	if v1Path != "" {
		if b, e := os.ReadFile(v1Path); e == nil {
			_ = json.Unmarshal(b, &s.Hall)
		}
	}

	s.loadOrMigrateState(autoWave)
	return s
}

func (s *State) metaPath() string {
	if s.DataDir == "" {
		return ""
	}
	return filepath.Join(s.DataDir, "state_meta.json")
}

func (s *State) walPath() string {
	if s.DataDir == "" {
		return ""
	}
	return filepath.Join(s.DataDir, "wal.ndjson")
}

func (s *State) walFlushingPath() string {
	if s.DataDir == "" {
		return ""
	}
	return filepath.Join(s.DataDir, "wal.flushing.ndjson")
}

func (s *State) ensureMapsLocked() {
	if s.V2.Jobs == nil {
		s.V2.Jobs = map[string]*Job{}
	}
	if s.V2.Elites == nil {
		s.V2.Elites = map[int][]EliteCandidate{}
	}
	if s.V2.CertifiedWins == nil {
		s.V2.CertifiedWins = map[int]EliteCandidate{}
	}
	if s.V2.OpStats == nil {
		s.V2.OpStats = map[string]*OperatorStats{}
	}
	if s.V2.Workers == nil {
		s.V2.Workers = map[string]*WorkerInfo{}
	}
	if s.V3Jobs == nil {
		s.V3Jobs = map[string]*V3Job{}
	}
	if s.RefineBuffer == nil {
		s.RefineBuffer = map[int][]CandidateItem{}
	}
	if s.Basins == nil {
		s.Basins = map[int]map[string]*BasinRecord{}
	}
	if s.BestL == nil {
		s.BestL = map[int]float64{}
	}
	if s.Targets == nil {
		s.Targets = map[int]*TargetMeta{}
	}
	if s.Bandit == nil {
		s.Bandit = map[string]*BanditArm{}
	}
	if s.BaselineMainL == nil {
		s.BaselineMainL = map[int]float64{}
	}
	if s.BaselineBlobs == nil {
		s.BaselineBlobs = map[int]string{}
	}
	if s.WorkerTokens == nil {
		s.WorkerTokens = map[string]*WorkerTokenRecord{}
	}
	if s.NextAutoSeed <= 0 {
		s.NextAutoSeed = 2026121700
	}
}

// pruneBasinsForNLocked caps s.Basins[n] to maxPerN, prioritizing certified/closed/closing/refined
// basins with lowest BestL and dropping unbounded unclosed BasinRaw records.
func (s *State) pruneBasinsForNLocked(n, maxPerN int) int {
	bm := s.Basins[n]
	if maxPerN <= 0 || len(bm) <= maxPerN {
		return 0
	}
	list := make([]*BasinRecord, 0, len(bm))
	for _, br := range bm {
		if br != nil {
			list = append(list, br)
		}
	}
	sort.Slice(list, func(i, j int) bool {
		ri, rj := basinRank(list[i].Status), basinRank(list[j].Status)
		if (ri >= 4) != (rj >= 4) {
			return ri >= 4
		}
		if ri != rj && (ri >= 3 || rj >= 3) {
			return ri > rj
		}
		li, lj := list[i].BestL, list[j].BestL
		if li <= 0 {
			li = 1e9
		}
		if lj <= 0 {
			lj = 1e9
		}
		if li != lj {
			return li < lj
		}
		return list[i].UpdatedAt.After(list[j].UpdatedAt)
	})
	var removed []string
	kept := make(map[string]*BasinRecord, maxPerN)
	for i, br := range list {
		if i < maxPerN {
			kept[br.GraphHash] = br
		} else if isClosedBasin(br.Status) {
			removed = append(removed, br.GraphHash)
			s.Dedup.ClosedBasins--
		}
	}
	if len(removed) > 0 {
		delete(s.closedSnapshots, n)
		if s.Events != nil {
			now := time.Now()
			if len(removed) > 64 {
				s.Events.Publish(now, "basins_invalidated", n, nil)
			} else {
				for _, h := range removed {
					s.Events.Publish(now, "basin_removed", n, map[string]any{"graph_hash": h})
				}
			}
		}
	}
	// Account for evictions here instead of recounting every target under the lock.
	dropped := len(bm) - len(kept)
	s.Dedup.TotalBasins -= int64(dropped)
	s.Basins[n] = kept
	return dropped
}

func (s *State) pruneAllBasinsLocked(maxPerN int) int {
	totalDropped := 0
	for n := range s.Basins {
		totalDropped += s.pruneBasinsForNLocked(n, maxPerN)
	}
	return totalDropped
}

func (s *State) normalizeLoadedFamiliesLocked() {
	for _, tm := range s.Targets {
		if tm != nil && len(tm.Families) > 0 {
			tm.Families = normalizeFamilySlice(tm.Families)
		}
	}
	for _, j := range s.V3Jobs {
		if j != nil && j.Family != "" {
			j.Family = normalizeFamilyName(j.Family)
		}
	}
	if len(s.Bandit) > 0 {
		merged := make(map[string]*BanditArm, len(s.Bandit))
		for _, arm := range s.Bandit {
			if arm == nil {
				continue
			}
			nf := normalizeFamilyName(arm.Family)
			nk := arm.Tier + ":" + nf
			if cur, has := merged[nk]; has {
				cur.Pulls += arm.Pulls
				cur.WallSec += arm.WallSec
				cur.RewardSum += arm.RewardSum
				if arm.BestGapToMain < cur.BestGapToMain {
					cur.BestGapToMain = arm.BestGapToMain
				}
				cur.UniqueBasins += arm.UniqueBasins
				cur.FeasibleCount += arm.FeasibleCount
				cur.Wins += arm.Wins
			} else {
				cp := *arm
				cp.Family = nf
				cp.Key = nk
				merged[nk] = &cp
			}
		}
		s.Bandit = merged
	}
}

func (s *State) loadOrMigrateState(autoWaveDefault bool) {
	if s.DataDir != "" {
		// Remove any interrupted snapshot temp files from prior runs
		if matches, err := filepath.Glob(filepath.Join(s.DataDir, "state_meta.json.*.tmp")); err == nil {
			for _, m := range matches {
				_ = os.Remove(m)
			}
		}
	}

	metaFile := s.metaPath()
	loadedV3 := false
	if metaFile != "" {
		if b, err := os.ReadFile(metaFile); err == nil && len(b) > 0 {
			var snap V3MetaSnapshot
			if err := json.Unmarshal(b, &snap); err == nil {
				s.WalSeq = snap.WalSeq
				s.V2 = snap.V2
				s.V3Jobs = snap.V3Jobs
				s.V3JobOrder = snap.V3JobOrder
				s.RefineBuffer = snap.RefineBuffer
				s.Basins = snap.Basins
				s.BestL = snap.BestL
				s.Targets = snap.Targets
				s.Bandit = snap.Bandit
				s.Dedup = snap.Dedup
				s.AutoWave = snap.AutoWave || autoWaveDefault
				if snap.NextAutoSeed > 0 {
					s.NextAutoSeed = snap.NextAutoSeed
				}
				s.BaselineSHA = snap.BaselineSHA
				s.BaselineScore = snap.BaselineScore
				s.BaselineUpdatedAt = snap.BaselineUpdatedAt
				if len(snap.BaselineMainL) > 0 {
					s.BaselineMainL = snap.BaselineMainL
				}
				if len(snap.BaselineBlobs) > 0 {
					s.BaselineBlobs = snap.BaselineBlobs
				}
				if len(snap.WorkerTokens) > 0 {
					s.WorkerTokens = snap.WorkerTokens
				}
				s.ensureMapsLocked()
				loadedV3 = true
			}
		}
	}

	replayWalFile := func(path string) int {
		if path == "" {
			return 0
		}
		f, err := os.Open(path)
		if err != nil {
			return 0
		}
		defer f.Close()
		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
		replayed := 0
		for scanner.Scan() {
			line := bytes.TrimSpace(scanner.Bytes())
			if len(line) == 0 {
				continue
			}
			var rec walRecord
			if err := json.Unmarshal(line, &rec); err != nil {
				continue
			}
			if rec.Seq <= s.WalSeq {
				continue
			}
			s.applyWalRecordLocked(&rec)
			s.WalSeq = rec.Seq
			replayed++
			loadedV3 = true
		}
		return replayed
	}

	replayed := replayWalFile(s.walFlushingPath()) + replayWalFile(s.walPath())
	if replayed > 0 {
		s.ensureMapsLocked()
	}

	if loadedV3 {
		s.rehydrateCertifiedCSVsLocked()
		s.normalizeLoadedFamiliesLocked()
		droppedBasins := s.pruneAllBasinsLocked(MaxBasinsPerN)
		if droppedBasins > 0 {
			log.Printf("[store] Compacted in-memory basin registry by %d stale entries (max %d/n)", droppedBasins, MaxBasinsPerN)
		}
		if pruneRecs := s.pruneStaleCloseQueueLocked(); len(pruneRecs) > 0 {
			log.Printf("[scheduler] Pruned %d stale/uncompetitive close_certify WAL entries on startup", len(pruneRecs))
			s.appendWalBatchLocked(pruneRecs...)
		}
		s.recomputeDedupCountsLocked()
		if droppedBasins > 10000 || replayed > 5000 {
			_ = s.FlushSnapshot()
		}
		return
	}

	// Seamless one-time migration from legacy forge_v2_state.json
	if s.V2Path != "" {
		if b, err := os.ReadFile(s.V2Path); err == nil && len(b) > 0 {
			if err := json.Unmarshal(b, &s.V2); err == nil {
				s.ensureMapsLocked()
				s.migrateFromV2Locked(autoWaveDefault)
				_ = s.FlushSnapshot()
				log.Printf(
					"[migration] Imported v2 state from %s: %d v2_jobs, %d elite_groups, %d wins, %d targets",
					s.V2Path, len(s.V2.Jobs), len(s.V2.Elites), len(s.V2.CertifiedWins), len(s.Targets),
				)
			}
		}
	}
}

func (s *State) rehydrateCertifiedCSVsLocked() {
	for n, win := range s.V2.CertifiedWins {
		if win.CSVText == "" {
			if txt, err := s.Blobs.GetCertifiedCSV(n); err == nil {
				win.CSVText = txt
				s.V2.CertifiedWins[n] = win
			}
		}
	}
}

func (s *State) recomputeDedupCountsLocked() {
	var total, closed int64
	for _, m := range s.Basins {
		for _, br := range m {
			total++
			if isClosedBasin(br.Status) {
				closed++
			}
		}
	}
	s.Dedup.TotalBasins = total
	s.Dedup.ClosedBasins = closed
}

func (s *State) migrateFromV2Locked(autoWaveDefault bool) {
	now := s.now()
	s.AutoWave = autoWaveDefault

	// 1. Infer target metadata from existing v2 jobs
	for _, j := range s.V2.Jobs {
		if j == nil || j.N < 1 || j.N > 1000 {
			continue
		}
		tm, ok := s.Targets[j.N]
		if !ok {
			tm = &TargetMeta{
				N:            j.N,
				MainL:        j.MainL,
				Tier:         inferTier(j.N, j.MainL),
				BasePriority: j.Priority,
			}
			s.Targets[j.N] = tm
		}
		if j.MainL > 0 && tm.MainL <= 0 {
			tm.MainL = j.MainL
		}
		if j.Priority > tm.BasePriority {
			tm.BasePriority = j.Priority
		}
		if j.Status == "completed" {
			tm.CompletedJobs++
		}
		addUniqueStr(&tm.Families, j.Family)
	}

	// 2. Extract inline CoordsB64 from elites into content-addressed blobs & populate basin registry
	for n, pool := range s.V2.Elites {
		for idx := range pool {
			c := &pool[idx]
			c.N = n
			if c.CoordsB64 != "" && c.BlobHash == "" {
				if h, err := s.Blobs.PutCoordsB64(n, c.CoordsB64); err == nil {
					c.BlobHash = h
					c.CoordsB64 = ""
				}
			}
			if c.GraphHash == "" {
				c.GraphHash = fmt.Sprintf("%s_%.9f", c.Family, c.L)
			}
			closed := math.Abs(c.L-c.RawL) > 1e-11 || (c.CertifiedLiteral != "" && c.CertifiedPandas != "")
			c.Closed = closed
			if c.Stage == "" {
				if closed {
					c.Stage = StageCloseCertify
				} else {
					c.Stage = StageSqueezeRefine
				}
			}
			status := BasinRefined
			if c.CertifiedLiteral != "" && c.CertifiedPandas != "" {
				status = BasinCertified
			} else if closed {
				status = BasinClosed
			}
			if s.Basins[n] == nil {
				s.Basins[n] = map[string]*BasinRecord{}
			}
			s.Basins[n][c.GraphHash] = &BasinRecord{
				GraphHash: c.GraphHash,
				Status:    status,
				BestL:     c.L,
				BlobHash:  c.BlobHash,
				Family:    c.Family,
				WorkerID:  c.WorkerID,
				Hits:      1,
				UpdatedAt: now,
			}
			if cur, has := s.BestL[n]; !has || c.L < cur {
				s.BestL[n] = c.L
			}

			// Enqueue promising unclosed migrated elites for CPU exact close!
			mainL := s.mainLForLocked(n)
			if !closed && c.BlobHash != "" && mainL > 0 && c.L <= mainL+0.030 {
				s.enqueueCloseCertifyLocked(n, mainL, []CandidateItem{{
					BlobHash:  c.BlobHash,
					GraphHash: c.GraphHash,
					Family:    c.Family,
					Genome:    c.Genome,
					L:         c.L,
					RawL:      c.RawL,
					MinGap:    c.MinGap,
					Enqueued:  now.Unix(),
				}}, now)
			}
		}
		sort.Slice(pool, func(i, j int) bool { return pool[i].L < pool[j].L })
		s.V2.Elites[n] = pool
	}

	// 3. Extract certified win CSVs to /data/certified/nXXXX.csv
	for n, win := range s.V2.CertifiedWins {
		if win.CSVText != "" {
			_ = s.Blobs.PutCertifiedCSV(n, win.CSVText)
		}
		if win.CoordsB64 != "" && win.BlobHash == "" {
			if h, err := s.Blobs.PutCoordsB64(n, win.CoordsB64); err == nil {
				win.BlobHash = h
				win.CoordsB64 = ""
			}
		}
		s.V2.CertifiedWins[n] = win
	}

	// 4. Warm-start UCB bandit arms from existing OpStats & Elites
	for fam, st := range s.V2.OpStats {
		if st == nil || st.JobsCompleted <= 0 {
			continue
		}
		armKey := "general:" + fam
		feasRate := 0.0
		if st.TotalStage2 > 0 {
			feasRate = math.Min(1.0, float64(st.TotalFeasible)/float64(st.TotalStage2))
		}
		s.Bandit[armKey] = &BanditArm{
			Key:           armKey,
			Tier:          "general",
			Family:        fam,
			Pulls:         st.JobsCompleted,
			WallSec:       st.TotalWallSec,
			RewardSum:     float64(st.JobsCompleted) * (0.25 + 0.35*feasRate),
			BestGapToMain: 999.0,
			FeasibleCount: st.TotalFeasible,
			Wins:          st.CertifiedWins,
		}
	}
	s.recomputeDedupCountsLocked()
}

func inferTier(n int, mainL float64) string {
	sqn := math.Sqrt(float64(n))
	k := int(math.Ceil(sqn))
	if mainL > 0 && math.Abs(mainL-float64(k)) < 1e-7 {
		return "near_integer_wall"
	}
	rem := n - (k-1)*(k-1)
	if n >= 100 && rem >= 1 && rem <= 3 {
		return "k2_plus_1_bump"
	}
	if n >= 300 {
		return "high_n_excess"
	}
	return "general"
}

func addUniqueStr(slice *[]string, val string) {
	val = strings.TrimSpace(val)
	if val == "" {
		return
	}
	for _, s := range *slice {
		if s == val {
			return
		}
	}
	*slice = append(*slice, val)
}

func stripEliteForStorage(c EliteCandidate) EliteCandidate {
	c.CoordsB64 = ""
	c.CSVText = ""
	return c
}

func stripPoolForStorage(pool []EliteCandidate) []EliteCandidate {
	out := make([]EliteCandidate, len(pool))
	for i := range pool {
		out[i] = stripEliteForStorage(pool[i])
	}
	return out
}

func (s *State) appendWalLocked(rec walRecord) {
	if s.DataDir == "" {
		return
	}
	s.WalSeq++
	rec.Seq = s.WalSeq
	s.walOps++

	b, err := json.Marshal(rec)
	if err != nil {
		return
	}
	b = append(b, '\n')
	f, err := os.OpenFile(s.walPath(), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	if err != nil {
		return
	}
	_, _ = f.Write(b)
	_ = f.Close()
}

func (s *State) appendWalBatchLocked(recs ...walRecord) {
	_ = s.writeWalBatchLocked(false, recs...)
}

// Offline receipts authorize deletion of the worker's only durable copy.
// Wait for the log write before returning an acknowledgement.
func (s *State) writeWalBatchLocked(durable bool, recs ...walRecord) error {
	if len(s.waiters) > 0 {
		for _, rec := range recs {
			s.wakeCloseLocked(rec.V3Job)
		}
	}
	if s.DataDir == "" || len(recs) == 0 {
		return nil
	}
	var buf bytes.Buffer
	for i := range recs {
		s.WalSeq++
		recs[i].Seq = s.WalSeq
		s.walOps++
		b, err := json.Marshal(recs[i])
		if err != nil {
			if durable {
				return err
			}
			continue
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	f, err := os.OpenFile(s.walPath(), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	if err != nil {
		return err
	}
	_, err = f.Write(buf.Bytes())
	if durable && err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	return err
}

func (s *State) applyWalRecordLocked(rec *walRecord) {
	s.ensureMapsLocked()
	switch rec.Op {
	case "v2_jobs_replace":
		s.V2.Jobs = map[string]*Job{}
		s.V2.JobOrder = []string{}
	case "v3_jobs_replace":
		s.V3Jobs = map[string]*V3Job{}
		s.V3JobOrder = []string{}
	case "targets_replace":
		s.Targets = map[int]*TargetMeta{}
	case "v2_job_upsert":
		if rec.V2Job != nil {
			if _, exists := s.V2.Jobs[rec.V2Job.ID]; !exists {
				s.V2.JobOrder = append(s.V2.JobOrder, rec.V2Job.ID)
			}
			cp := *rec.V2Job
			s.V2.Jobs[cp.ID] = &cp
		}
	case "v3_job_upsert":
		if rec.V3Job != nil {
			if _, exists := s.V3Jobs[rec.V3Job.ID]; !exists {
				s.V3JobOrder = append(s.V3JobOrder, rec.V3Job.ID)
			}
			cp := *rec.V3Job
			if len(rec.V3Job.InputItems) > 0 {
				cp.InputItems = append([]CandidateItem(nil), rec.V3Job.InputItems...)
			}
			s.V3Jobs[cp.ID] = &cp
		}
	case "v3_job_delete":
		if rec.ID != "" {
			delete(s.V3Jobs, rec.ID)
		}
	case "refine_buf_set":
		if rec.N > 0 {
			if len(rec.Refine) == 0 {
				delete(s.RefineBuffer, rec.N)
			} else {
				s.RefineBuffer[rec.N] = append([]CandidateItem(nil), rec.Refine...)
			}
		}
	case "elites_set":
		if rec.N > 0 {
			s.V2.Elites[rec.N] = append([]EliteCandidate(nil), rec.Elites...)
			if rec.BestL > 0 {
				s.BestL[rec.N] = rec.BestL
			}
		}
	case "win_set":
		if rec.Win != nil && rec.N > 0 {
			w := *rec.Win
			s.V2.CertifiedWins[rec.N] = w
		}
	case "win_delete":
		if rec.N > 0 {
			delete(s.V2.CertifiedWins, rec.N)
		}
	case "basin_upsert":
		if rec.Basin != nil && rec.N > 0 {
			if s.Basins[rec.N] == nil {
				s.Basins[rec.N] = map[string]*BasinRecord{}
			}
			cp := *rec.Basin
			s.Basins[rec.N][cp.GraphHash] = &cp
		}
	case "op_stat_set":
		if rec.OpStat != nil {
			cp := *rec.OpStat
			s.V2.OpStats[cp.Family] = &cp
		}
	case "worker_set":
		if rec.Worker != nil {
			cp := *rec.Worker
			s.V2.Workers[cp.WorkerID] = &cp
		}
	case "target_set":
		if rec.Target != nil {
			cp := *rec.Target
			s.Targets[cp.N] = &cp
		}
	case "bandit_set":
		if rec.Bandit != nil {
			cp := *rec.Bandit
			s.Bandit[cp.Key] = &cp
		}
	case "counters_set":
		if rec.Requeue != nil {
			s.V2.TotalRequeues = *rec.Requeue
		}
		if rec.Dedup != nil {
			s.Dedup = *rec.Dedup
		}
		if rec.AutoW != nil {
			s.AutoWave = *rec.AutoW
		}
		if rec.SeedCur != nil && *rec.SeedCur > 0 {
			s.NextAutoSeed = *rec.SeedCur
		}
	case "worker_token_set":
		if rec.WorkerToken != nil && rec.WorkerToken.ID != "" {
			cp := *rec.WorkerToken
			s.WorkerTokens[cp.ID] = &cp
		}
	}
}

// cloneSnapshotLocked takes a fast deep-enough copy of metadata so JSON marshaling happens OUTSIDE s.Mutex.
func (s *State) cloneSnapshotLocked() V3MetaSnapshot {
	s.pruneCompletedV3JobsLocked(2000)

	v2Jobs := make(map[string]*Job, len(s.V2.Jobs))
	for k, v := range s.V2.Jobs {
		if v != nil {
			cp := *v
			v2Jobs[k] = &cp
		}
	}
	v2Order := append([]string(nil), s.V2.JobOrder...)

	v2Elites := make(map[int][]EliteCandidate, len(s.V2.Elites))
	for n, pool := range s.V2.Elites {
		v2Elites[n] = stripPoolForStorage(pool)
	}

	v2Wins := make(map[int]EliteCandidate, len(s.V2.CertifiedWins))
	for n, w := range s.V2.CertifiedWins {
		v2Wins[n] = stripEliteForStorage(w)
	}

	v2Ops := make(map[string]*OperatorStats, len(s.V2.OpStats))
	for k, v := range s.V2.OpStats {
		if v != nil {
			cp := *v
			v2Ops[k] = &cp
		}
	}

	v2Workers := make(map[string]*WorkerInfo, len(s.V2.Workers))
	for k, v := range s.V2.Workers {
		if v != nil {
			cp := *v
			cp.LayoutWindow = nil
			v2Workers[k] = &cp
		}
	}

	v3Jobs := make(map[string]*V3Job, len(s.V3Jobs))
	for k, v := range s.V3Jobs {
		if v != nil {
			cp := *v
			if len(v.InputItems) > 0 {
				cp.InputItems = append([]CandidateItem(nil), v.InputItems...)
			}
			v3Jobs[k] = &cp
		}
	}
	v3Order := append([]string(nil), s.V3JobOrder...)

	refBuf := make(map[int][]CandidateItem, len(s.RefineBuffer))
	for n, items := range s.RefineBuffer {
		if len(items) > 0 {
			refBuf[n] = append([]CandidateItem(nil), items...)
		}
	}

	basins := make(map[int]map[string]*BasinRecord, len(s.Basins))
	for n, bm := range s.Basins {
		m2 := make(map[string]*BasinRecord, len(bm))
		for h, br := range bm {
			if br != nil {
				cp := *br
				m2[h] = &cp
			}
		}
		basins[n] = m2
	}

	bestL := make(map[int]float64, len(s.BestL))
	for n, l := range s.BestL {
		bestL[n] = l
	}

	targets := make(map[int]*TargetMeta, len(s.Targets))
	for n, tm := range s.Targets {
		if tm != nil {
			cp := *tm
			cp.Families = append([]string(nil), tm.Families...)
			targets[n] = &cp
		}
	}

	bandit := make(map[string]*BanditArm, len(s.Bandit))
	for k, arm := range s.Bandit {
		if arm != nil {
			cp := *arm
			bandit[k] = &cp
		}
	}

	baseMainL := make(map[int]float64, len(s.BaselineMainL))
	for n, l := range s.BaselineMainL {
		baseMainL[n] = l
	}
	baseBlobs := make(map[int]string, len(s.BaselineBlobs))
	for n, h := range s.BaselineBlobs {
		baseBlobs[n] = h
	}
	workerToks := make(map[string]*WorkerTokenRecord, len(s.WorkerTokens))
	for k, wt := range s.WorkerTokens {
		if wt != nil {
			cp := *wt
			workerToks[k] = &cp
		}
	}

	return V3MetaSnapshot{
		WalSeq: s.WalSeq,
		V2: V2Store{
			Jobs:          v2Jobs,
			JobOrder:      v2Order,
			Elites:        v2Elites,
			CertifiedWins: v2Wins,
			OpStats:       v2Ops,
			Workers:       v2Workers,
			TotalRequeues: s.V2.TotalRequeues,
		},
		V3Jobs:            v3Jobs,
		V3JobOrder:        v3Order,
		RefineBuffer:      refBuf,
		Basins:            basins,
		BestL:             bestL,
		Targets:           targets,
		Bandit:            bandit,
		Dedup:             s.Dedup,
		AutoWave:          s.AutoWave,
		NextAutoSeed:      s.NextAutoSeed,
		BaselineSHA:       s.BaselineSHA,
		BaselineScore:     s.BaselineScore,
		BaselineUpdatedAt: s.BaselineUpdatedAt,
		BaselineMainL:     baseMainL,
		BaselineBlobs:     baseBlobs,
		WorkerTokens:      workerToks,
	}
}

func (s *State) pruneCompletedV3JobsLocked(keepCompleted int) {
	completedCount := 0
	for _, id := range s.V3JobOrder {
		if j := s.V3Jobs[id]; j != nil && j.Status == "completed" {
			completedCount++
		}
	}
	if completedCount <= keepCompleted {
		return
	}
	toDrop := completedCount - keepCompleted
	newOrder := make([]string, 0, len(s.V3JobOrder)-toDrop)
	for _, id := range s.V3JobOrder {
		j := s.V3Jobs[id]
		if j == nil {
			continue
		}
		if j.Status == "completed" && toDrop > 0 {
			delete(s.V3Jobs, id)
			toDrop--
			continue
		}
		newOrder = append(newOrder, id)
	}
	s.V3JobOrder = newOrder
}

// FlushSnapshot writes compact state_meta.json outside s.Mutex and atomically rotates wal.ndjson
// so continuous worker traffic never prevents WAL compaction.
func (s *State) FlushSnapshot() error {
	s.snapshotMu.Lock()
	defer s.snapshotMu.Unlock()
	if s.DataDir == "" {
		return nil
	}
	s.Lock()
	s.pruneAllBasinsLocked(MaxBasinsPerN)
	snap := s.cloneSnapshotLocked()
	walRotated := false
	pendingRotation := false
	if wp, fp := s.walPath(), s.walFlushingPath(); wp != "" && fp != "" {
		if _, err := os.Stat(fp); err == nil {
			// A failed prior snapshot (or replay on startup) still needs this WAL.
			// Do not overwrite it. The new snapshot will cover both WAL files.
			pendingRotation = true
		} else if !os.IsNotExist(err) {
			s.Unlock()
			return err
		}
		if !pendingRotation {
			if err := os.Rename(wp, fp); err == nil {
				walRotated = true
			} else if !os.IsNotExist(err) {
				s.Unlock()
				return err
			}
		}
	}

	s.walOps = 0
	s.Unlock()

	data, err := json.Marshal(&snap)
	if err != nil {
		return err
	}
	if err := atomicWriteBytes(s.metaPath(), data); err != nil {
		return err
	}
	if walRotated || pendingRotation {
		_ = os.Remove(s.walFlushingPath())
	} else {
		s.Lock()
		if s.WalSeq == snap.WalSeq {
			_ = os.Truncate(s.walPath(), 0)
		}
		s.Unlock()
	}
	return nil
}

func (s *State) StartFlusher(interval time.Duration) {
	if s.DataDir == "" || s.stopFlusher != nil {
		return
	}
	if interval <= 0 {
		interval = 60 * time.Second
	}
	s.stopFlusher = make(chan struct{})
	s.flusherDone = make(chan struct{})
	go func() {
		defer close(s.flusherDone)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				s.Lock()
				dirty := s.walOps > 0
				s.Unlock()
				if dirty {
					_ = s.FlushSnapshot()
				}
			case <-s.stopFlusher:
				_ = s.FlushSnapshot()
				return
			}
		}
	}()
}

func (s *State) Close() {
	defer s.Blobs.Close()
	if s.waves.stop != nil {
		close(s.waves.stop)
		<-s.waves.done
		s.waves.stop = nil
	}
	if s.stopGC != nil {
		close(s.stopGC)
		<-s.gcDone
		s.stopGC = nil
	}
	if s.stopBaseline != nil {
		close(s.stopBaseline)
		<-s.baselineDone
		s.stopBaseline = nil
	}
	if s.stopFlusher != nil {
		close(s.stopFlusher)
		<-s.flusherDone
		s.stopFlusher = nil
	} else {
		_ = s.FlushSnapshot()
	}
}
