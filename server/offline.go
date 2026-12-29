package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"io"
	"math"
	"net/http"
	"time"
)

const offlineSlots = 8
const offlinePackSize = 64

// A standby slot is never taken from the live work queue. On successful
// upload the same durable job becomes a pending GPU job, so retrying after
// a lost acknowledgement cannot enqueue it twice.
type offlineOwner struct {
	Token    string `json:"token_id"`
	Worker   string `json:"worker_id"`
	Baseline string `json:"baseline"`
}

type offlineTicket struct {
	ID      string `json:"id"`
	Seed    int64  `json:"seed"`
	Expires int64  `json:"expires"`
}
type offlinePlan struct {
	Baseline string          `json:"baseline_sha"`
	N        int             `json:"n"`
	Main     float64         `json:"main_L"`
	Family   string          `json:"family"`
	Parent   string          `json:"parent"`
	FP32     bool            `json:"fp32"`
	Tickets  []offlineTicket `json:"tickets"`
}

func (s *State) standbyLocked(p AuthPrincipal, j *V3Job, main float64, parents []EliteCandidate, now time.Time) (*offlinePlan, []walRecord) {
	if p.Role != RoleWorker || p.TokenID == "" || j.WorkerID != p.WorkerID || main <= 0 || j.N < 2 || j.N > 1000 {
		return nil, nil
	}
	plan := &offlinePlan{N: j.N, Main: main, Family: "mixed_all", Baseline: s.BaselineSHA[:min(8, len(s.BaselineSHA))]}
	switch {
	case len(j.InputItems) > 0:
		plan.Parent = j.InputItems[0].BlobHash
	case len(parents) > 0:
		plan.Parent = parents[0].BlobHash
	case j.SeedBlobHash != "":
		plan.Parent = j.SeedBlobHash
		plan.FP32 = true
	}
	if plan.Parent == "" {
		return nil, nil
	}
	owner := offlineOwner{p.TokenID, p.WorkerID, s.BaselineSHA}
	count, tokenCount := 0, 0
	for _, g := range s.V3Jobs {
		if g == nil || g.Status != "offline" || g.Offline == nil || g.Offline.Token != p.TokenID {
			continue
		}
		tokenCount++
		if *g.Offline != owner {
			continue
		}
		count++
		if g.N == j.N {
			plan.Tickets = append(plan.Tickets, offlineTicket{g.ID, g.Seed, g.ExpiresAt.Unix()})
		}
	}
	var recs []walRecord
	for count < offlineSlots && tokenCount < offlineSlots*64 {
		id := "standby_" + randHex(16)
		h := sha256.Sum256([]byte(id))
		g := &V3Job{ID: id, Status: "offline", Stage: StageFamilySearch, Family: plan.Family, N: j.N, MainL: main, Offline: &owner,
			Seed: int64(binary.LittleEndian.Uint32(h[:])) + 1, CreatedAt: now, ExpiresAt: now.Add(24 * time.Hour)}
		s.V3Jobs[id] = g
		s.V3JobOrder = append(s.V3JobOrder, id)
		plan.Tickets = append(plan.Tickets, offlineTicket{id, g.Seed, g.ExpiresAt.Unix()})
		recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: g})
		count++
		tokenCount++
	}
	if len(plan.Tickets) == 0 {
		return nil, nil
	}
	return plan, recs
}

func (s *State) handleOfflineReport(w http.ResponseWriter, r *http.Request) {
	if r.Method != "POST" {
		http.Error(w, "POST required", 405)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}
	if p.Role != RoleWorker || p.TokenID == "" {
		http.Error(w, "worker required", 403)
		return
	}
	q := r.URL.Query()
	id, hash := q.Get("id"), q.Get("sha256")
	if !isValidHexHash(hash) {
		http.Error(w, "invalid digest", 400)
		return
	}
	// Check authorization again after reading and storing the payload.
	check := func() (*V3Job, int) {
		if token := s.WorkerTokens[p.TokenID]; token == nil || token.RevokedAt != "" {
			return nil, 403
		}
		j := s.V3Jobs[id]
		if j == nil || j.Offline == nil {
			return nil, 410
		}
		if j.Offline.Token != p.TokenID || j.Offline.Worker != p.WorkerID {
			return nil, 403
		}
		if j.Status != "offline" {
			if j.SeedBlobHash == hash {
				return nil, 200
			}
			return nil, 409
		}
		if !s.now().Before(j.ExpiresAt) || s.BaselineSHA != j.Offline.Baseline {
			return nil, 410
		}
		return j, 0
	}
	reply := func(code int) {
		if code == 200 {
			writeJSON(w, 200, map[string]any{"accepted": true, "id": id, "sha256": hash})
			return
		}
		http.Error(w, "invalid, expired or conflicting offline assignment", code)
	}
	s.Lock()
	j, code := check()
	s.Unlock()
	if code != 0 {
		reply(code)
		return
	}
	stride := j.N * 12
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, int64(offlinePackSize*stride)))
	digest := sha256.Sum256(raw)
	if err != nil || len(raw) == 0 || len(raw)%stride != 0 || hex.EncodeToString(digest[:]) != hash {
		http.Error(w, "invalid seed pack", 400)
		return
	}
	for k := 0; k < len(raw); k += 4 {
		x := float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[k:])))
		if math.IsNaN(x) || math.IsInf(x, 0) {
			http.Error(w, "nonfinite seed", 400)
			return
		}
	}
	s.gcMarkMu.RLock()
	defer s.gcMarkMu.RUnlock()
	if _, err = s.Blobs.Put(raw); err != nil {
		http.Error(w, "storage failed", 500)
		return
	}
	s.Lock()
	if j, code = check(); code == 0 {
		next := *j
		next.SeedBlobHash = hash
		next.SeedCount = len(raw) / stride
		next.Stage = StageSqueezeBroad
		next.Status = "pending"
		next.Priority = 100
		next.ExpiresAt = time.Time{}
		next.CreatedAt = s.now()
		if err = s.writeWalBatchLocked(true, walRecord{Op: "v3_job_upsert", V3Job: &next}); err != nil {
			s.Unlock()
			http.Error(w, "offline receipt unavailable", 503)
			return
		}
		s.V3Jobs[id] = &next
		code = 200
	}
	s.Unlock()
	reply(code)
}
