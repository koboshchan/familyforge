package main

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"
)

const (
	RoleAdmin              = "admin"
	RoleWorker             = "worker"
	TokenBlobGrantTTL      = 45 * time.Minute
	blobGrantSweepInterval = time.Minute
)

type AuthPrincipal struct {
	Role     string
	Name     string
	TokenID  string // non-empty for minted revocable worker tokens
	WorkerID string
}

type WorkerTokenRecord struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	TokenHash     string `json:"token_hash"`
	TokenPrefix   string `json:"token_prefix"`
	Role          string `json:"role"`
	CreatedAt     string `json:"created_at"`
	RevokedAt     string `json:"revoked_at,omitempty"`
	LastSeen      string `json:"last_seen,omitempty"`
	LastWorkerID  string `json:"last_worker_id,omitempty"`
	JobsLeased    int    `json:"jobs_leased"`
	JobsCompleted int    `json:"jobs_completed"`
	TotalLayouts  int64  `json:"total_layouts"`
}

type WorkerTokenPublicView struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	TokenPrefix   string `json:"token_prefix"`
	Role          string `json:"role"`
	Active        bool   `json:"active"`
	CreatedAt     string `json:"created_at"`
	RevokedAt     string `json:"revoked_at,omitempty"`
	LastSeen      string `json:"last_seen,omitempty"`
	LastWorkerID  string `json:"last_worker_id,omitempty"`
	JobsLeased    int    `json:"jobs_leased"`
	JobsCompleted int    `json:"jobs_completed"`
	TotalLayouts  int64  `json:"total_layouts"`
}

func sha256HexString(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func constantTimeEqual(a, b string) bool {
	if len(a) == 0 || len(a) != len(b) {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(a), []byte(b)) == 1
}

func (rec *WorkerTokenRecord) toPublicView() WorkerTokenPublicView {
	return WorkerTokenPublicView{
		ID:            rec.ID,
		Name:          rec.Name,
		TokenPrefix:   rec.TokenPrefix,
		Role:          rec.Role,
		Active:        rec.RevokedAt == "",
		CreatedAt:     rec.CreatedAt,
		RevokedAt:     rec.RevokedAt,
		LastSeen:      rec.LastSeen,
		LastWorkerID:  rec.LastWorkerID,
		JobsLeased:    rec.JobsLeased,
		JobsCompleted: rec.JobsCompleted,
		TotalLayouts:  rec.TotalLayouts,
	}
}

func (s *State) authPrincipal(r *http.Request) (AuthPrincipal, bool) {
	hdr := r.Header.Get("Authorization")
	if !strings.HasPrefix(hdr, "Bearer ") {
		return AuthPrincipal{}, false
	}
	tok := strings.TrimSpace(strings.TrimPrefix(hdr, "Bearer "))
	if tok == "" {
		return AuthPrincipal{}, false
	}
	wid := strings.TrimSpace(r.Header.Get("X-Worker-ID"))

	// 1. Static per-device admin tokens (FAMILYFORGE_DEVICES)
	for k, dev := range s.Tokens {
		if constantTimeEqual(tok, k) {
			effWid := wid
			if effWid == "" {
				effWid = dev
			}
			return AuthPrincipal{
				Role:     RoleAdmin,
				Name:     dev,
				WorkerID: effWid,
			}, true
		}
	}

	// 2. Shared admin token (FAMILYFORGE_SHARED_TOKEN)
	if s.SharedToken != "" && constantTimeEqual(tok, s.SharedToken) {
		effWid := wid
		if effWid == "" {
			effWid = "shared-worker"
		}
		return AuthPrincipal{
			Role:     RoleAdmin,
			Name:     "admin",
			WorkerID: effWid,
		}, true
	}

	// 3. Per-person named revocable worker-only tokens
	tokHash := sha256HexString(tok)
	s.Lock()
	var matched *WorkerTokenRecord
	for _, rec := range s.WorkerTokens {
		if rec != nil && rec.RevokedAt == "" && constantTimeEqual(rec.TokenHash, tokHash) {
			cp := *rec
			matched = &cp
			break
		}
	}
	s.Unlock()

	if matched != nil {
		effWid := wid
		if effWid == "" {
			effWid = "worker-" + matched.Name
		}
		return AuthPrincipal{
			Role:     RoleWorker,
			Name:     matched.Name,
			TokenID:  matched.ID,
			WorkerID: effWid,
		}, true
	}

	return AuthPrincipal{}, false
}

func (s *State) requireWorkerOrAdmin(w http.ResponseWriter, r *http.Request) (AuthPrincipal, bool) {
	p, ok := s.authPrincipal(r)
	if !ok {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return AuthPrincipal{}, false
	}
	return p, true
}

func (s *State) requireAdmin(w http.ResponseWriter, r *http.Request) (AuthPrincipal, bool) {
	p, ok := s.authPrincipal(r)
	if !ok {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return AuthPrincipal{}, false
	}
	if p.Role != RoleAdmin {
		http.Error(w, "forbidden: admin token required", http.StatusForbidden)
		return AuthPrincipal{}, false
	}
	return p, true
}

func (s *State) isPrincipalActive(p AuthPrincipal) bool {
	if p.Role == RoleAdmin && p.TokenID == "" {
		return true
	}
	if p.TokenID == "" {
		return false
	}
	s.Lock()
	rec := s.WorkerTokens[p.TokenID]
	active := rec != nil && rec.RevokedAt == ""
	s.Unlock()
	return active
}

// Sweep all tokens so idle devices don't retain expired grants. A token may
// serve many devices, so only expiry or revocation should remove a live grant.
func (s *State) pruneBlobGrantsLocked(now time.Time) {
	for tokenID, grants := range s.tokenBlobGrants {
		for hash, exp := range grants {
			if now.After(exp) {
				delete(grants, hash)
			}
		}
		if len(grants) == 0 {
			delete(s.tokenBlobGrants, tokenID)
		}
	}
	s.nextGrantSweep = now.Add(blobGrantSweepInterval)
}

// Lease-scoped blob read grants so worker-only tokens can download ONLY blobs needed for their leased jobs.
func (s *State) grantTokenBlobsLocked(tokenID string, now time.Time, hashes ...string) {
	if tokenID == "" || len(hashes) == 0 {
		return
	}
	if !now.Before(s.nextGrantSweep) {
		s.pruneBlobGrantsLocked(now)
	}
	if s.tokenBlobGrants == nil {
		s.tokenBlobGrants = map[string]map[string]time.Time{}
	}
	gm := s.tokenBlobGrants[tokenID]
	if gm == nil {
		gm = map[string]time.Time{}
		s.tokenBlobGrants[tokenID] = gm
	}
	exp := now.Add(TokenBlobGrantTTL)
	for _, h := range hashes {
		h = strings.ToLower(strings.TrimSpace(h))
		if h != "" {
			gm[h] = exp
		}
	}
}

func (s *State) canPrincipalReadBlobLocked(p AuthPrincipal, hash string, now time.Time) bool {
	if p.Role == RoleAdmin {
		return true
	}
	if p.TokenID == "" {
		return false
	}
	rec := s.WorkerTokens[p.TokenID]
	if rec == nil || rec.RevokedAt != "" {
		return false
	}
	gm := s.tokenBlobGrants[p.TokenID]
	if gm == nil {
		return false
	}
	hash = strings.ToLower(strings.TrimSpace(hash))
	exp, ok := gm[hash]
	if !ok {
		return false
	}
	if now.After(exp) {
		delete(gm, hash)
		if len(gm) == 0 {
			delete(s.tokenBlobGrants, p.TokenID)
		}
		return false
	}
	return true
}

func (s *State) registerWSConn(tokenID string, closeFn func()) uint64 {
	if tokenID == "" || closeFn == nil {
		return 0
	}
	s.wsMu.Lock()
	defer s.wsMu.Unlock()
	if s.wsConns == nil {
		s.wsConns = map[string]map[uint64]func(){}
	}
	s.wsNextID++
	cid := s.wsNextID
	if s.wsConns[tokenID] == nil {
		s.wsConns[tokenID] = map[uint64]func(){}
	}
	s.wsConns[tokenID][cid] = closeFn
	return cid
}

func (s *State) unregisterWSConn(tokenID string, connID uint64) {
	if tokenID == "" || connID == 0 {
		return
	}
	s.wsMu.Lock()
	defer s.wsMu.Unlock()
	if m := s.wsConns[tokenID]; m != nil {
		delete(m, connID)
		if len(m) == 0 {
			delete(s.wsConns, tokenID)
		}
	}
}

func (s *State) disconnectTokenWSConns(tokenID string) int {
	if tokenID == "" {
		return 0
	}
	s.wsMu.Lock()
	m := s.wsConns[tokenID]
	delete(s.wsConns, tokenID)
	var closers []func()
	for _, fn := range m {
		if fn != nil {
			closers = append(closers, fn)
		}
	}
	s.wsMu.Unlock()
	for _, fn := range closers {
		fn()
	}
	return len(closers)
}

func sanitizePersonName(raw string) (string, error) {
	name := strings.TrimSpace(raw)
	if len(name) < 1 || len(name) > 48 {
		return "", fmt.Errorf("name must be 1..48 characters")
	}
	var b strings.Builder
	for _, r := range name {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' || r == ' ':
			b.WriteRune(r)
		default:
			return "", fmt.Errorf("name may only contain letters, digits, spaces, '-', '_', '.'")
		}
	}
	clean := strings.TrimSpace(b.String())
	if clean == "" {
		return "", fmt.Errorf("name cannot be empty")
	}
	return clean, nil
}

type MintTokenRequest struct {
	Name string `json:"name"`
}

type RevokeTokenRequest struct {
	ID   string `json:"id"`
	Name string `json:"name"`
}

func (s *State) handleV3AdminTokens(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	switch r.Method {
	case http.MethodGet:
		s.Lock()
		views := make([]WorkerTokenPublicView, 0, len(s.WorkerTokens))
		for _, rec := range s.WorkerTokens {
			if rec != nil {
				views = append(views, rec.toPublicView())
			}
		}
		s.Unlock()
		sort.Slice(views, func(i, j int) bool {
			if views[i].Active != views[j].Active {
				return views[i].Active
			}
			if views[i].CreatedAt != views[j].CreatedAt {
				return views[i].CreatedAt > views[j].CreatedAt
			}
			return views[i].ID < views[j].ID
		})
		writeJSON(w, http.StatusOK, map[string]any{
			"tokens": views,
		})

	case http.MethodPost:
		var req MintTokenRequest
		if err := readJSON(w, r, &req); err != nil {
			http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
			return
		}
		cleanName, err := sanitizePersonName(req.Name)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		rawTok := "ffw_" + randHex(24)
		tokHash := sha256HexString(rawTok)
		tokID := "tok_" + randHex(6)

		s.Lock()
		now := s.now()
		if s.WorkerTokens == nil {
			s.WorkerTokens = map[string]*WorkerTokenRecord{}
		}
		rec := &WorkerTokenRecord{
			ID:          tokID,
			Name:        cleanName,
			TokenHash:   tokHash,
			TokenPrefix: rawTok[:10],
			Role:        RoleWorker,
			CreatedAt:   now.Format(time.RFC3339),
		}
		s.WorkerTokens[tokID] = rec
		cp := *rec
		s.appendWalLocked(walRecord{Op: "worker_token_set", WorkerToken: &cp})
		view := rec.toPublicView()
		s.Unlock()

		writeJSON(w, http.StatusCreated, map[string]any{
			"token":        rawTok, // Returned ONCE; only SHA-256 hash is stored on server
			"token_record": view,
		})

	default:
		http.Error(w, "GET or POST required", http.StatusMethodNotAllowed)
	}
}

func (s *State) handleV3AdminTokensRevoke(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	var req RevokeTokenRequest
	if err := readJSON(w, r, &req); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	id := strings.TrimSpace(req.ID)
	name := strings.TrimSpace(req.Name)
	if id == "" && name == "" {
		http.Error(w, "id or name required", http.StatusBadRequest)
		return
	}

	s.Lock()
	now := s.now()
	var revokedIDs []string
	var views []WorkerTokenPublicView
	for _, rec := range s.WorkerTokens {
		if rec == nil {
			continue
		}
		if (id != "" && rec.ID == id) || (id == "" && name != "" && strings.EqualFold(rec.Name, name)) {
			if rec.RevokedAt == "" {
				rec.RevokedAt = now.Format(time.RFC3339)
				cp := *rec
				s.appendWalLocked(walRecord{Op: "worker_token_set", WorkerToken: &cp})
			}
			delete(s.tokenBlobGrants, rec.ID)
			revokedIDs = append(revokedIDs, rec.ID)
			views = append(views, rec.toPublicView())
		}
	}

	// Reclaim any active V3 leases held by the revoked token(s) immediately
	releasedLeases := 0
	if len(revokedIDs) > 0 {
		revSet := map[string]bool{}
		for _, tid := range revokedIDs {
			revSet[tid] = true
		}
		var toRelease []struct{ lid, wid string }
		for _, j := range s.V3Jobs {
			if j != nil && j.Status == "leased" && revSet[j.TokenID] && j.LeaseID != "" {
				toRelease = append(toRelease, struct{ lid, wid string }{j.LeaseID, j.WorkerID})
			}
		}
		for _, item := range toRelease {
			if s.releaseLeaseLocked(item.lid, item.wid, now) {
				releasedLeases++
			}
		}
	}
	s.Unlock()

	if len(revokedIDs) == 0 {
		http.Error(w, "token not found", http.StatusNotFound)
		return
	}

	closedWS := 0
	for _, tid := range revokedIDs {
		closedWS += s.disconnectTokenWSConns(tid)
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"revoked":            views,
		"released_leases":    releasedLeases,
		"disconnected_conns": closedWS,
	})
}

// handleV3WorkerSession provides a safe login-verification and aggregate progress summary
// for both worker-only and admin tokens without exposing coordinates, blobs, families, or admin detail.
func (s *State) handleV3WorkerSession(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	p, ok := s.requireWorkerOrAdmin(w, r)
	if !ok {
		return
	}

	s.Lock()
	now := s.now()
	if p.TokenID != "" {
		if rec := s.WorkerTokens[p.TokenID]; rec != nil && rec.RevokedAt == "" {
			rec.LastSeen = now.Format(time.RFC3339)
			if p.WorkerID != "" {
				rec.LastWorkerID = p.WorkerID
			}
		}
	}

	totalTargets := len(s.Targets)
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
				targetsScoreDelta += diff / (float64Sqrt(n))
			} else if diff > -1e-6 && diff < 1e-6 {
				exactTies++
			}
		}
	}
	shortSHA := s.BaselineSHA
	if len(shortSHA) > 8 {
		shortSHA = shortSHA[:8]
	}
	baseScore := s.BaselineScore
	seq := s.Events.CurrentSeq()
	s.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"ok":             true,
		"role":           p.Role,
		"principal_name": p.Name,
		"server_seq":     seq,
		"baseline": map[string]any{
			"sha":   shortSHA,
			"score": baseScore,
		},
		"queues": map[string]any{
			"total_targets": totalTargets,
		},
		"sweep_summary": map[string]any{
			"total_targets":       totalTargets,
			"evaluated_targets":   evaluatedTargets,
			"exact_ties":          exactTies,
			"non_dust_wins":       nonDustWins,
			"targets_score_delta": targetsScoreDelta,
		},
	})
}
