package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	DefaultBaselineRepo   = "koboshcom/squares-in-squares"
	DefaultBaselineBranch = "main"
	DefaultBaselinePath   = "poc/pell_corrugation/data/border-scan/merged.csv"
)

type BaselineMetaDisk struct {
	SHA       string  `json:"sha"`
	Score     float64 `json:"score"`
	UpdatedAt string  `json:"updated_at"`
	Source    string  `json:"source"`
}

type ParsedBaseline struct {
	Sides        map[int]float64
	LayoutsF64   map[int][]byte
	TiltFrac     map[int]float64
	AngleModes   map[int]int
	Score        float64
	ContentSHA64 string
}

func normalizeFamilyName(fam string) string {
	fam = strings.TrimSpace(fam)
	switch fam {
	case "ocean_dual_axis_konig":
		return "dual_axis_konig"
	case "ocean_soft_triple_konig":
		return "soft_triple_konig"
	default:
		return fam
	}
}

func normalizeFamilySlice(fams []string) []string {
	out := make([]string, 0, len(fams))
	for _, f := range fams {
		nf := normalizeFamilyName(f)
		if nf != "" {
			addUniqueStr(&out, nf)
		}
	}
	return out
}

// ParseMergedCSV parses the 1000-group upstream merged.csv (`id,n,square_id,x,y,angle` in radians),
// centers each layout, computes exact side lengths & official score, and packs little-endian f64 blobs.
func ParseMergedCSV(raw []byte) (*ParsedBaseline, error) {
	if len(raw) == 0 {
		return nil, fmt.Errorf("empty baseline CSV")
	}
	type pose struct{ x, y, a float64 }
	groups := make(map[int][]pose, 1000)

	scanner := bufio.NewScanner(bytes.NewReader(raw))
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	first := true
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if first {
			first = false
			if strings.HasPrefix(line, "id,") {
				continue
			}
		}
		parts := strings.Split(line, ",")
		if len(parts) < 6 {
			continue
		}
		n, err1 := strconv.Atoi(parts[1])
		sid, err2 := strconv.Atoi(parts[2])
		if err1 != nil || err2 != nil || n < 1 || n > 1000 || sid < 0 || sid >= n {
			continue
		}
		x, err3 := strconv.ParseFloat(parts[3], 64)
		y, err4 := strconv.ParseFloat(parts[4], 64)
		a, err5 := strconv.ParseFloat(parts[5], 64)
		if err3 != nil || err4 != nil || err5 != nil {
			return nil, fmt.Errorf("invalid float at n=%d sid=%d", n, sid)
		}
		if math.IsNaN(x) || math.IsNaN(y) || math.IsNaN(a) || math.IsInf(x, 0) || math.IsInf(y, 0) || math.IsInf(a, 0) {
			return nil, fmt.Errorf("non-finite pose at n=%d sid=%d", n, sid)
		}
		g := groups[n]
		if len(g) < n {
			ng := make([]pose, n)
			copy(ng, g)
			g = ng
			groups[n] = g
		}
		g[sid] = pose{x: x, y: y, a: a}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(groups) != 1000 {
		return nil, fmt.Errorf("expected 1000 groups in merged.csv, got %d", len(groups))
	}

	sides := make(map[int]float64, 1000)
	blobs := make(map[int][]byte, 1000)
	tiltFrac := make(map[int]float64, 1000)
	angleModes := make(map[int]int, 1000)
	scoreSum := 0.0

	for n := 1; n <= 1000; n++ {
		g, ok := groups[n]
		if !ok || len(g) != n {
			return nil, fmt.Errorf("missing or incomplete group n=%d", n)
		}
		minX, maxX := math.Inf(1), math.Inf(-1)
		minY, maxY := math.Inf(1), math.Inf(-1)
		for i := 0; i < n; i++ {
			c := math.Abs(math.Cos(g[i].a))
			s := math.Abs(math.Sin(g[i].a))
			h := 0.5 * (c + s)
			if g[i].x-h < minX {
				minX = g[i].x - h
			}
			if g[i].x+h > maxX {
				maxX = g[i].x + h
			}
			if g[i].y-h < minY {
				minY = g[i].y - h
			}
			if g[i].y+h > maxY {
				maxY = g[i].y + h
			}
		}
		L := maxX - minX
		if maxY-minY > L {
			L = maxY - minY
		}
		cx := 0.5 * (minX + maxX)
		cy := 0.5 * (minY + maxY)

		buf := make([]byte, n*24)
		tiltedCnt := 0
		modes := make(map[int]struct{}, 16)
		const halfPi = math.Pi * 0.5
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint64(buf[(i*3+0)*8:], math.Float64bits(g[i].x-cx))
			binary.LittleEndian.PutUint64(buf[(i*3+1)*8:], math.Float64bits(g[i].y-cy))
			binary.LittleEndian.PutUint64(buf[(i*3+2)*8:], math.Float64bits(g[i].a))
			fa := math.Abs(g[i].a - halfPi*math.Round(g[i].a/halfPi))
			if fa > 0.008 {
				tiltedCnt++
				modes[int(math.Round(fa*100.0))] = struct{}{}
			}
		}
		sides[n] = L
		blobs[n] = buf
		tiltFrac[n] = float64(tiltedCnt) / float64(n)
		angleModes[n] = len(modes)
		scoreSum += L/math.Sqrt(float64(n)) - 1.0
	}

	sum256 := sha256.Sum256(raw)
	return &ParsedBaseline{
		Sides:        sides,
		LayoutsF64:   blobs,
		TiltFrac:     tiltFrac,
		AngleModes:   angleModes,
		Score:        scoreSum,
		ContentSHA64: hex.EncodeToString(sum256[:]),
	}, nil
}

// isLockedSqrt2Plateau detects exact 45-degree algebraic plateaus `L = a + b/sqrt(2)`
// where `L[n+1] == L[n]` (e.g. n=125, 201, 290, 325, 362) so they don't masquerade as step-cliff bugs.
func isLockedSqrt2Plateau(L, nextL float64) bool {
	if nextL > 0 && math.Abs(nextL-L) > 1e-6 {
		return false
	}
	const invSqrt2 = 0.70710678118654752440
	for b := 1; b <= 9; b++ {
		rem := L - float64(b)*invSqrt2
		if math.Abs(rem-math.Round(rem)) < 2e-6 {
			return true
		}
	}
	return false
}

// RankAnomalyTargets ranks the top trend-anomaly & donor-unlocked search targets across n=1..1000.
func RankAnomalyTargets(sides map[int]float64, recentlyImproved map[int]bool, maxTargets int) []*TargetMeta {
	return RankAnomalyTargetsWithStructure(sides, nil, nil, recentlyImproved, maxTargets)
}

// RankAnomalyTargetsWithStructure combines 1D L(n) trend anomalies with per-n structural defect
// complexity (tilted square fraction and distinct angle modes) to prioritize packings with real topological slack.
func RankAnomalyTargetsWithStructure(sides map[int]float64, tiltFrac map[int]float64, angleModes map[int]int, recentlyImproved map[int]bool, maxTargets int) []*TargetMeta {
	if maxTargets <= 0 {
		maxTargets = 240
	}
	var out []*TargetMeta

	for n := 50; n <= 1000; n++ {
		L, ok := sides[n]
		if !ok || L <= 0 {
			continue
		}
		k := int(math.Ceil(math.Sqrt(float64(n))))
		if k*k == n {
			continue
		}
		km := k - 1
		s := n - km*km
		frac := L - float64(km)
		isWall := math.Abs(L-float64(k)) < 1e-6
		lockedDiag := !isWall && isLockedSqrt2Plateau(L, sides[n+1])

		isoUpGain := 0.0
		multiShellGain := 0.0
		donorFresh := false
		for mStep := 1; mStep <= 6; mStep++ {
			nUp := (km+mStep)*(km+mStep) + s
			if nUp <= 1000 && nUp < (km+mStep+1)*(km+mStep+1) {
				if uL, has := sides[nUp]; has {
					gain := frac - (uL - float64(km+mStep))
					if mStep <= 2 && gain > isoUpGain {
						isoUpGain = gain
					}
					if gain > multiShellGain {
						multiShellGain = gain
					}
					if mStep <= 2 && recentlyImproved[nUp] && gain > 0.0005 {
						donorFresh = true
					}
				}
			}
		}
		for _, nb := range []int{n + 1, n + 2, n + 3, n - 1} {
			if recentlyImproved[nb] {
				donorFresh = true
			}
		}

		nDn1 := -1
		if k >= 4 && s < 2*(k-1)-1 {
			nDn1 = (k-2)*(k-2) + s
		}
		nUp1 := k*k + s

		plateauCascade := 0.0
		if !isWall && !lockedDiag && nDn1 > 0 && multiShellGain > 0.0025 {
			if dnL, has := sides[nDn1]; has {
				fDn1 := dnL - float64(km-1)
				if math.Abs(fDn1-frac) < 0.0012 {
					plateauCascade = math.Min(0.035, multiShellGain) * 1.10
				}
			}
		}

		isoConvBump := 0.0
		if nDn1 > 0 && nUp1 <= 1000 {
			dnL, hasDn := sides[nDn1]
			upL, hasUp := sides[nUp1]
			if hasDn && hasUp {
				fDn := dnL - float64(km-1)
				fUp := upL - float64(k)
				isoConvBump = math.Max(0.0, frac-0.5*(fDn+fUp))
			}
		}

		inShellD2 := 0.0
		if (n-1) > km*km && (n+1) < k*k {
			lPrev, okP := sides[n-1]
			lNext, okN := sides[n+1]
			if okP && okN {
				inShellD2 = math.Max(0.0, L-0.5*(lPrev+lNext))
			}
		}

		stepUp := 1.0
		if (n + 1) <= k*k {
			if lNext, okN := sides[n+1]; okN {
				stepUp = lNext - L
			}
		}
		stepCliff := 0.0
		if !isWall && !lockedDiag && stepUp >= 0.0 && stepUp < 0.014 {
			mult := 1.5
			if stepUp < 0.004 {
				mult = 2.6
			}
			stepCliff = (0.014 - stepUp) * mult
		}

		if isWall && isoUpGain < 0.004 {
			continue
		}
		if lockedDiag && isoUpGain < 0.005 {
			continue
		}

		asym := math.Max(0.0, frac*(1.0-float64(km)/float64(k)))
		excessIso := math.Max(0.0, isoUpGain-asym*0.85)
		weaknessMM := isoConvBump*1600.0 + excessIso*1350.0 +
			plateauCascade*1350.0 + inShellD2*1250.0 + stepCliff*1650.0
		tf := 0.0
		am := 0
		hasStruct := len(tiltFrac) > 0 && len(angleModes) > 0
		if hasStruct {
			tf = tiltFrac[n]
			am = angleModes[n]
		}
		highDefect := hasStruct && !isWall && !lockedDiag && n >= 260 && tf >= 0.22 && am >= 8
		if weaknessMM < 1.5 && !donorFresh && !highDefect {
			continue
		}

		prio := 110.0 + 24.0*math.Log1p(math.Max(0.5, weaknessMM))
		if isWall {
			prio -= 18.0
		}
		if lockedDiag {
			prio -= 24.0
		}
		// Prefer mid/high-n interior targets (n >= 260) where most unmined non-algebraic slack remains
		if n >= 260 {
			prio += 10.0
		} else if n < 130 {
			prio -= 12.0
		}
		if hasStruct && !isWall && !lockedDiag {
			if n >= 260 && tf >= 0.12 && am >= 5 {
				prio += 14.0 + 10.0*math.Min(1.0, float64(am-4)/10.0) + 12.0*math.Min(1.0, tf/0.35)
			} else if n < 220 && am <= 2 {
				prio -= 16.0
			} else if tf < 0.02 && am <= 1 {
				prio -= 12.0
			}
		}
		if donorFresh && !isWall && !lockedDiag {
			prio += 16.0
		}

		tier := "within_shell_spike"
		if plateauCascade >= 0.003 || isoConvBump >= 0.005 || excessIso >= 0.005 {
			tier = "iso_shell_lag"
		}

		out = append(out, &TargetMeta{
			N:            n,
			MainL:        L,
			Tier:         tier,
			BasePriority: math.Round(prio*100) / 100,
			Families: []string{
				"motif_step_surgical",
				"motif_param_evolve",
				"motif_shell_peel",
				"dual_axis_konig",
				"soft_triple_konig",
			},
		})
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].BasePriority != out[j].BasePriority {
			return out[i].BasePriority > out[j].BasePriority
		}
		return out[i].N > out[j].N
	})
	if len(out) > maxTargets {
		out = out[:maxTargets]
	}
	return out
}

func (s *State) baselineCSVFilePath() string {
	if p := strings.TrimSpace(os.Getenv("FAMILYFORGE_BASELINE_CSV")); p != "" {
		return p
	}
	if s.DataDir == "" {
		return ""
	}
	return filepath.Join(s.DataDir, "baseline_merged.csv")
}

func (s *State) baselineMetaFilePath() string {
	if s.DataDir == "" {
		return ""
	}
	return filepath.Join(s.DataDir, "baseline_meta.json")
}

// ApplyBaselineCSV validates a 1000-group merged.csv, persists it & its donor f64 blobs,
// updates all 1..1000 main_L baselines, retires already-merged wins, and re-ranks targets.
func (s *State) ApplyBaselineCSV(sha string, raw []byte, source string) (map[string]any, error) {
	s.gcMarkMu.RLock()
	defer s.gcMarkMu.RUnlock()
	parsed, err := ParseMergedCSV(raw)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(sha) == "" {
		sha = parsed.ContentSHA64[:12]
	}

	// Pre-write 1000 centered f64 blobs outside s.Mutex (BlobStore is content-addressed & safe)
	blobHashes := make(map[int]string, 1000)
	if s.Blobs != nil && s.DataDir != "" {
		for n := 1; n <= 1000; n++ {
			h, bErr := s.Blobs.Put(parsed.LayoutsF64[n])
			if bErr == nil {
				blobHashes[n] = h
			}
		}
	}

	// Persist baseline_merged.csv & baseline_meta.json atomically on disk
	nowUTC := s.now()
	if csvPath := s.baselineCSVFilePath(); csvPath != "" && s.DataDir != "" {
		_ = atomicWriteBytes(csvPath, raw)
		if st, stErr := os.Stat(csvPath); stErr == nil {
			s.Lock()
			s.baselineMtime = st.ModTime()
			s.Unlock()
		}
	}
	if metaPath := s.baselineMetaFilePath(); metaPath != "" {
		atomicWriteJSON(metaPath, BaselineMetaDisk{
			SHA:       sha,
			Score:     parsed.Score,
			UpdatedAt: nowUTC.Format(time.RFC3339),
			Source:    source,
		})
	}

	s.Lock()
	now := s.now()
	prevSHA := s.BaselineSHA
	prevScore := s.BaselineScore

	recentlyImproved := make(map[int]bool)
	improvedGroups := 0
	for n := 1; n <= 1000; n++ {
		oldL := s.mainLForLocked(n)
		newL := parsed.Sides[n]
		if oldL > 0 && oldL-newL > 1e-7 {
			recentlyImproved[n] = true
			improvedGroups++
		}
	}

	s.BaselineSHA = sha
	s.BaselineScore = parsed.Score
	s.BaselineUpdatedAt = now.Format(time.RFC3339)
	s.BaselineMainL = parsed.Sides
	if len(blobHashes) > 0 {
		s.BaselineBlobs = blobHashes
	}

	// Retire certified wins that published main has now matched or beaten (L > newMainL - 1e-6)
	var recs []walRecord
	retiredWins := 0
	for n, win := range s.V2.CertifiedWins {
		newMainL := parsed.Sides[n]
		if newMainL > 0 && win.L > newMainL-1e-6 {
			delete(s.V2.CertifiedWins, n)
			recs = append(recs, walRecord{Op: "win_delete", N: n})
			retiredWins++
			if s.DataDir != "" {
				srcCSV := filepath.Join(s.DataDir, "certified", fmt.Sprintf("n%04d.csv", n))
				archDir := filepath.Join(s.DataDir, "certified_merged")
				_ = os.MkdirAll(archDir, 0700)
				_ = os.Rename(srcCSV, filepath.Join(archDir, fmt.Sprintf("n%04d.csv", n)))
			}
		}
	}

	// Re-rank active search targets against the refreshed 1000-group baseline
	ranked := RankAnomalyTargetsWithStructure(parsed.Sides, parsed.TiltFrac, parsed.AngleModes, recentlyImproved, 240)
	newTargets := make(map[int]*TargetMeta, len(ranked))
	recs = append(recs, walRecord{Op: "targets_replace"})
	for _, tm := range ranked {
		// Preserve completed_jobs telemetry if target existed, but reset WaveCursor when baseline changes
		if prev, ok := s.Targets[tm.N]; ok && prev != nil {
			tm.CompletedJobs = prev.CompletedJobs
			if prevSHA == sha {
				tm.WaveCursor = prev.WaveCursor
			}
		}
		newTargets[tm.N] = tm
		cp := *tm
		recs = append(recs, walRecord{Op: "target_set", Target: &cp})
	}
	s.Targets = newTargets
	s.waves.invalidate()

	// Align pending V3 jobs with new main_L and prune any stale close_certify / RefineBuffer items
	for _, pj := range s.V3Jobs {
		if pj != nil && pj.Status == "pending" {
			if nl := parsed.Sides[pj.N]; nl > 0 && pj.MainL != nl {
				pj.MainL = nl
				cpJ := *pj
				recs = append(recs, walRecord{Op: "v3_job_upsert", V3Job: &cpJ})
			}
			pj.Family = normalizeFamilyName(pj.Family)
		}
	}
	for n, buf := range s.RefineBuffer {
		nl := parsed.Sides[n]
		if nl <= 0 || len(buf) == 0 {
			continue
		}
		cutoff := s.stage1RefineCutoffLocked(n, nl)
		kept := buf[:0]
		for _, it := range buf {
			it.Family = normalizeFamilyName(it.Family)
			if it.L <= cutoff {
				kept = append(kept, it)
			}
		}
		if len(kept) != len(buf) {
			if len(kept) == 0 {
				delete(s.RefineBuffer, n)
			} else {
				s.RefineBuffer[n] = kept
			}
			recs = append(recs, walRecord{Op: "refine_buf_set", N: n, Refine: append([]CandidateItem(nil), kept...)})
		}
	}
	if pruneRecs := s.pruneStaleCloseQueueLocked(); len(pruneRecs) > 0 {
		recs = append(recs, pruneRecs...)
	}
	s.appendWalBatchLocked(recs...)

	if prevSHA != sha || math.Abs(prevScore-parsed.Score) > 1e-12 {
		s.Events.Publish(now, "baseline_updated", 0, map[string]any{
			"baseline_sha":    sha,
			"baseline_score":  parsed.Score,
			"improved_groups": improvedGroups,
			"retired_wins":    retiredWins,
			"targets":         len(s.Targets),
			"source":          source,
		})
	}
	activeWins := len(s.V2.CertifiedWins)
	targetCount := len(s.Targets)
	s.Unlock()

	log.Printf("[baseline] Applied %s baseline sha=%s score=%.12f (prev=%s %.12f): %d groups improved on main, %d merged wins retired, %d active wins, %d targets ranked",
		source, sha, parsed.Score, prevSHA, prevScore, improvedGroups, retiredWins, activeWins, targetCount)

	return map[string]any{
		"baseline_sha":    sha,
		"baseline_score":  parsed.Score,
		"improved_groups": improvedGroups,
		"retired_wins":    retiredWins,
		"active_wins":     activeWins,
		"targets":         targetCount,
		"source":          source,
	}, nil
}

func (s *State) resolveGitHubToken() string {
	for _, envKey := range []string{"FAMILYFORGE_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"} {
		if v := strings.TrimSpace(os.Getenv(envKey)); v != "" {
			return v
		}
	}
	if s.DataDir != "" {
		if b, err := os.ReadFile(filepath.Join(s.DataDir, ".github_token")); err == nil {
			if v := strings.TrimSpace(string(b)); v != "" {
				return v
			}
		}
	}
	return ""
}

func fetchGitHubBaselineIfChanged(ctx context.Context, token, repo, branch, filePath, currentSHA string) (newSHA string, rawCSV []byte, changed bool, err error) {
	if repo == "" {
		repo = DefaultBaselineRepo
	}
	if branch == "" {
		branch = DefaultBaselineBranch
	}
	if filePath == "" {
		filePath = DefaultBaselinePath
	}

	client := &http.Client{Timeout: 25 * time.Second}
	addAuth := func(req *http.Request, accept string) {
		req.Header.Set("User-Agent", "familyforge-server/3.0")
		req.Header.Set("Accept", accept)
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
	}

	// 1. Lightweight commit SHA check on branch head
	commitURL := fmt.Sprintf("https://api.github.com/repos/%s/commits/%s", repo, branch)
	req1, err := http.NewRequestWithContext(ctx, http.MethodGet, commitURL, nil)
	if err != nil {
		return "", nil, false, err
	}
	addAuth(req1, "application/vnd.github+json")
	resp1, err := client.Do(req1)
	if err != nil {
		return "", nil, false, err
	}
	body1, _ := io.ReadAll(io.LimitReader(resp1.Body, 2*1024*1024))
	resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK {
		return "", nil, false, fmt.Errorf("github commits API HTTP %d", resp1.StatusCode)
	}
	var commitObj struct {
		SHA string `json:"sha"`
	}
	if err := json.Unmarshal(body1, &commitObj); err != nil || commitObj.SHA == "" {
		return "", nil, false, fmt.Errorf("invalid github commit json")
	}
	headSHA := commitObj.SHA
	if currentSHA != "" && (currentSHA == headSHA || strings.HasPrefix(headSHA, currentSHA)) {
		return headSHA, nil, false, nil
	}

	// 2. Fetch raw merged.csv at exact headSHA via GitHub Contents raw media type (supports up to 100 MB)
	contentsURL := fmt.Sprintf("https://api.github.com/repos/%s/contents/%s?ref=%s", repo, filePath, headSHA)
	req2, err := http.NewRequestWithContext(ctx, http.MethodGet, contentsURL, nil)
	if err != nil {
		return "", nil, false, err
	}
	addAuth(req2, "application/vnd.github.raw+json")
	resp2, err := client.Do(req2)
	if err != nil {
		return "", nil, false, err
	}
	raw, readErr := io.ReadAll(io.LimitReader(resp2.Body, 64*1024*1024))
	resp2.Body.Close()
	if readErr != nil {
		return "", nil, false, readErr
	}
	if resp2.StatusCode != http.StatusOK {
		return "", nil, false, fmt.Errorf("github contents raw API HTTP %d", resp2.StatusCode)
	}
	return headSHA, raw, true, nil
}

func (s *State) syncBaselineOnce(ctx context.Context, forceGitHub bool) (map[string]any, error) {
	// 1. Check if local disk baseline_merged.csv was newly placed or modified externally
	csvPath := s.baselineCSVFilePath()
	if csvPath != "" {
		if st, err := os.Stat(csvPath); err == nil && st.Size() > 0 {
			s.Lock()
			needDiskLoad := len(s.BaselineMainL) < 1000 || (!s.baselineMtime.IsZero() && st.ModTime().After(s.baselineMtime))
			curSHA := s.BaselineSHA
			s.Unlock()
			if needDiskLoad {
				if raw, rErr := os.ReadFile(csvPath); rErr == nil {
					diskSHA := curSHA
					if metaPath := s.baselineMetaFilePath(); metaPath != "" {
						if mb, mErr := os.ReadFile(metaPath); mErr == nil {
							var md BaselineMetaDisk
							if json.Unmarshal(mb, &md) == nil && md.SHA != "" {
								diskSHA = md.SHA
							}
						}
					}
					if res, aErr := s.ApplyBaselineCSV(diskSHA, raw, "local_disk"); aErr == nil && !forceGitHub {
						// Still allow GitHub poll below to upgrade if upstream moved ahead of diskSHA
						_ = res
					}
				}
			}
		}
	}

	// 2. Poll GitHub upstream main if token or public repo is reachable
	tok := s.resolveGitHubToken()
	repo := strings.TrimSpace(os.Getenv("FAMILYFORGE_BASELINE_REPO"))
	branch := strings.TrimSpace(os.Getenv("FAMILYFORGE_BASELINE_BRANCH"))
	filePath := strings.TrimSpace(os.Getenv("FAMILYFORGE_BASELINE_PATH"))
	if tok == "" && repo == "" && !forceGitHub {
		return nil, nil
	}

	s.Lock()
	curSHA := ""
	if len(s.BaselineMainL) == 1000 {
		curSHA = s.BaselineSHA
	}
	s.Unlock()

	newSHA, raw, changed, err := fetchGitHubBaselineIfChanged(ctx, tok, repo, branch, filePath, curSHA)
	if err != nil {
		return nil, err
	}
	if !changed {
		return map[string]any{"baseline_sha": newSHA, "changed": false}, nil
	}
	return s.ApplyBaselineCSV(newSHA, raw, "github_main")
}

func (s *State) StartBaselineWatcher(interval time.Duration) {
	if s.stopBaseline != nil {
		return
	}
	if interval <= 0 {
		interval = 2 * time.Minute
	}
	s.stopBaseline = make(chan struct{})
	s.baselineDone = make(chan struct{})
	go func() {
		defer close(s.baselineDone)
		ctx0, cancel0 := context.WithTimeout(context.Background(), 35*time.Second)
		if _, err := s.syncBaselineOnce(ctx0, false); err != nil {
			log.Printf("[baseline] initial sync warning: %v", err)
		}
		cancel0()

		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				ctx, cancel := context.WithTimeout(context.Background(), 35*time.Second)
				if _, err := s.syncBaselineOnce(ctx, false); err != nil {
					log.Printf("[baseline] periodic sync warning: %v", err)
				}
				cancel()
			case <-s.stopBaseline:
				return
			}
		}
	}()
}

func (s *State) handleV3BaselineMergedCSV(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	csvPath := s.baselineCSVFilePath()
	if csvPath == "" {
		http.NotFound(w, r)
		return
	}
	raw, err := os.ReadFile(csvPath)
	if err != nil || len(raw) == 0 {
		http.NotFound(w, r)
		return
	}
	s.Lock()
	sha := s.BaselineSHA
	score := s.BaselineScore
	s.Unlock()

	if sha != "" {
		w.Header().Set("X-Baseline-SHA", sha)
		w.Header().Set("ETag", `"`+sha+`"`)
		if inm := strings.Trim(r.Header.Get("If-None-Match"), `"`); inm != "" && inm == sha {
			w.WriteHeader(http.StatusNotModified)
			return
		}
	}
	if score > 0 {
		w.Header().Set("X-Baseline-Score", fmt.Sprintf("%.15f", score))
	}
	if r.Method == http.MethodHead {
		w.WriteHeader(http.StatusOK)
		return
	}
	w.Header().Set("Content-Type", "text/csv; charset=utf-8")
	if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") && len(raw) >= 1024 {
		if gz, gzErr := GzipBytes(raw); gzErr == nil {
			w.Header().Set("Content-Encoding", "gzip")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(gz)
			return
		}
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(raw)
}

func (s *State) handleV3BaselineRefresh(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	if _, ok := s.requireAdmin(w, r); !ok {
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, 48*1024*1024)
	defer r.Body.Close()
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read failed: "+err.Error(), http.StatusBadRequest)
		return
	}
	raw, err := MaybeGunzip(body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if len(bytes.TrimSpace(raw)) > 0 {
		sha := strings.TrimSpace(r.URL.Query().Get("sha"))
		res, aErr := s.ApplyBaselineCSV(sha, raw, "api_upload")
		if aErr != nil {
			http.Error(w, aErr.Error(), http.StatusBadRequest)
			return
		}
		writeJSON(w, http.StatusOK, res)
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 35*time.Second)
	defer cancel()
	res, sErr := s.syncBaselineOnce(ctx, true)
	if sErr != nil {
		http.Error(w, sErr.Error(), http.StatusBadGateway)
		return
	}
	writeJSON(w, http.StatusOK, res)
}
