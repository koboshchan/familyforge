package main

import (
	"encoding/json"
	"math"
	"net/http"
	"sort"
	"time"
)

type publicStageCounts struct {
	Prepared  int `json:"prepared"`
	Pending   int `json:"pending"`
	Leased    int `json:"leased"`
	Completed int `json:"completed"`
}

type publicWorkerRow struct {
	WorkerID         string  `json:"worker_id"`
	DeviceType       string  `json:"device_type"`
	Online           bool    `json:"online"`
	ActiveStage      string  `json:"active_stage"`
	JobsCompleted    int     `json:"jobs_completed"`
	TotalLayouts     int64   `json:"total_layouts"`
	ThroughputPerSec float64 `json:"throughput_per_sec"`
	LastSeenAgoSec   int64   `json:"last_seen_ago_sec"`
}

type publicFleetStats struct {
	OnlineWorkers         int               `json:"online_workers"`
	RegisteredWorkers     int               `json:"registered_workers"`
	ActiveGPUs            int               `json:"active_gpus"`
	ActiveCPUs            int               `json:"active_cpus"`
	LiveThroughputPerSec  float64           `json:"live_throughput_per_sec"`
	TotalLayoutsEvaluated int64             `json:"total_layouts_evaluated"`
	Workers               []publicWorkerRow `json:"workers"`
}

type publicJobStats struct {
	RefineReadyGroups   int                           `json:"refine_ready_groups"`
	RefineWaitingGroups int                           `json:"refine_waiting_groups"`
	RefineOldestSec     float64                       `json:"refine_oldest_sec"`
	TotalCompleted      int                           `json:"total_completed"`
	ActiveLeases        int                           `json:"active_leases"`
	PendingQueue        int                           `json:"pending_queue"`
	RefineBufferItems   int                           `json:"refine_buffer_items"`
	TotalRequeues       int                           `json:"total_requeues"`
	DedupSaved          int64                         `json:"dedup_saved"`
	AutoWave            bool                          `json:"auto_wave"`
	Stages              map[string]*publicStageCounts `json:"stages"`
}

type publicBestSummary struct {
	TotalTargets      int     `json:"total_targets"`
	EvaluatedTargets  int     `json:"evaluated_targets"`
	EliteGroups       int     `json:"elite_groups"`
	StrictWins        int     `json:"strict_wins"`
	CertifiedWins     int     `json:"certified_wins"`
	ExactTies         int     `json:"exact_ties"`
	TargetsScoreDelta float64 `json:"targets_score_delta"`
	BaselineScore     float64 `json:"baseline_score,omitempty"`
	CurrentScore      float64 `json:"current_score,omitempty"`
}

type publicBestRow struct {
	N          int     `json:"n"`
	BestL      float64 `json:"best_L"`
	MainL      float64 `json:"main_L"`
	GapMM      float64 `json:"gap_mm"`
	ScoreDelta float64 `json:"score_delta"`
	Status     string  `json:"status"`
}

type publicBestCurrent struct {
	Summary publicBestSummary `json:"summary"`
	Results []publicBestRow   `json:"results"`
}

type publicStatsPayload struct {
	Status      string            `json:"status"`
	UptimeSec   int64             `json:"uptime_sec"`
	ServerTime  string            `json:"server_time"`
	Fleet       publicFleetStats  `json:"fleet"`
	Jobs        publicJobStats    `json:"jobs"`
	BestCurrent publicBestCurrent `json:"best_current"`
}

func (s *State) handlePublicStats(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}

	s.Lock()
	now := s.now()
	s.reclaimExpiredLocked(now)

	uptimeSec := int64(0)
	if !s.StartedAt.IsZero() && now.After(s.StartedAt) {
		uptimeSec = int64(now.Sub(s.StartedAt).Seconds())
	}

	stages := map[string]*publicStageCounts{
		StageFamilySearch:  {},
		StageSqueezeBroad:  {},
		StageSqueezeRefine: {},
		StageCloseCertify:  {},
	}
	stageWindowDone := 0
	activeLeases := 0
	pendingQueue := 0

	for _, j2 := range s.V2.Jobs {
		if j2 == nil {
			continue
		}
		switch j2.Status {
		case "pending":
			if len(s.Targets) == 0 {
				pendingQueue++
			}
		case "leased":
			activeLeases++
		case "completed":
			stageWindowDone++
		}
	}
	for _, j3 := range s.V3Jobs {
		if j3 == nil {
			continue
		}
		sc, ok := stages[j3.Stage]
		if !ok {
			sc = &publicStageCounts{}
			stages[j3.Stage] = sc
		}
		switch j3.Status {
		case "pending":
			sc.Pending++
			pendingQueue++
		case "leased":
			sc.Leased++
			activeLeases++
		case "completed":
			sc.Completed++
			stageWindowDone++
		}
	}

	ready, waiting, oldest := s.refineReadinessLocked(now)
	for _, stage := range []string{StageSqueezeBroad, StageFamilySearch} {
		stages[stage].Prepared = s.waves.count(stage)
		stages[stage].Pending += stages[stage].Prepared
		pendingQueue += stages[stage].Prepared
	}
	refineBatches := s.pendingRefineBatchesLocked()
	if refineBatches > 0 {
		stages[StageSqueezeRefine].Pending += refineBatches
		pendingQueue += refineBatches
	}

	const publicRecentWindowSec = 600 // Hide stale workers not seen for >10 minutes

	_, activeGPUs, activeCPUs := s.fleetCapabilitiesLocked(now)
	onlineCount := 0
	liveThroughput := 0.0
	var workerLayoutsSum int64
	workerJobsSum := 0

	type sortableWorker struct {
		row      publicWorkerRow
		lastSeen time.Time
	}
	wRows := make([]sortableWorker, 0, len(s.V2.Workers))
	for _, wi := range s.V2.Workers {
		if wi == nil {
			continue
		}
		online := workerOnline(wi, now)
		rate := 0.0
		stage := ""
		if online {
			onlineCount++
			rate = workerEffectiveThroughputLocked(wi, now)
			liveThroughput += rate
			actSt, _ := s.activeWorkerStageLocked(wi.WorkerID)
			if actSt != "" {
				stage = actSt
			} else {
				stage = wi.ActiveStage
			}
		}
		ago := int64(0)
		if !wi.LastSeen.IsZero() && now.After(wi.LastSeen) {
			ago = int64(now.Sub(wi.LastSeen).Seconds())
		}
		workerLayoutsSum += wi.TotalLayouts
		workerJobsSum += wi.JobsCompleted

		// Omit workers not seen within the last 10 minutes from the public fleet table
		if wi.LastSeen.IsZero() || ago > publicRecentWindowSec {
			continue
		}
		wRows = append(wRows, sortableWorker{
			lastSeen: wi.LastSeen,
			row: publicWorkerRow{
				WorkerID:         wi.WorkerID,
				DeviceType:       wi.DeviceType,
				Online:           online,
				ActiveStage:      stage,
				JobsCompleted:    wi.JobsCompleted,
				TotalLayouts:     wi.TotalLayouts,
				ThroughputPerSec: rate,
				LastSeenAgoSec:   ago,
			},
		})
	}
	sort.Slice(wRows, func(i, j int) bool {
		if wRows[i].row.Online != wRows[j].row.Online {
			return wRows[i].row.Online
		}
		return wRows[i].lastSeen.After(wRows[j].lastSeen)
	})
	publicWorkers := make([]publicWorkerRow, 0, minInt(25, len(wRows)))
	for i := 0; i < len(wRows) && i < 25; i++ {
		publicWorkers = append(publicWorkers, wRows[i].row)
	}

	var opLayoutsSum int64
	opJobsSum := 0
	for _, op := range s.V2.OpStats {
		if op != nil {
			opLayoutsSum += op.TotalAttempts
			opJobsSum += op.JobsCompleted
		}
	}
	totalLayouts := workerLayoutsSum
	if opLayoutsSum > totalLayouts {
		totalLayouts = opLayoutsSum
	}
	totalCompleted := workerJobsSum
	if opJobsSum > totalCompleted {
		totalCompleted = opJobsSum
	}
	if stageWindowDone > totalCompleted {
		totalCompleted = stageWindowDone
	}

	// Best current results summary & leaderboard (scores/n/summary only; never layouts, coordinates, hashes, or solver families)
	bestSummary := publicBestSummary{
		TotalTargets:  len(s.Targets),
		EliteGroups:   len(s.V2.Elites),
		BaselineScore: s.BaselineScore,
	}
	var certifiedDelta float64
	seenResultN := make(map[int]bool, len(s.V2.Elites)+len(s.V2.CertifiedWins))
	bestRows := make([]publicBestRow, 0, len(s.V2.Elites))

	for n, tm := range s.Targets {
		if tm == nil || n <= 0 {
			continue
		}
		if tm.CompletedJobs > 0 || len(s.V2.Elites[n]) > 0 {
			bestSummary.EvaluatedTargets++
		}
	}

	collectN := func(n int) {
		if n <= 0 || seenResultN[n] {
			return
		}
		mainL := s.mainLForLocked(n)
		if mainL <= 0 {
			return
		}
		pool := s.V2.Elites[n]
		win, hasCert := s.V2.CertifiedWins[n]
		if len(pool) == 0 && !hasCert {
			return
		}
		seenResultN[n] = true

		bestL := 0.0
		status := "open"
		if len(pool) > 0 {
			bestL = pool[0].L
			if pool[0].Closed {
				status = "closed"
			}
		}
		if hasCert && win.L > 0 {
			if bestL <= 0 || win.L <= bestL+1e-9 {
				bestL = win.L
			}
			if win.L <= mainL-1e-6 {
				status = "certified"
				// A better elite may be unverified. Only the certified length
				// replaces main's contribution to the overall score.
				certifiedDelta += (win.L - mainL) / math.Sqrt(float64(n))
				bestSummary.CertifiedWins++
			} else if status == "open" {
				status = "closed"
			}
		}
		if bestL <= 0 {
			return
		}

		diff := bestL - mainL
		scoreDelta := diff / math.Sqrt(float64(n))
		if diff <= -1e-6 {
			bestSummary.StrictWins++
			bestSummary.TargetsScoreDelta += scoreDelta
		} else if math.Abs(diff) < 1e-6 {
			bestSummary.ExactTies++
		}

		bestRows = append(bestRows, publicBestRow{
			N:          n,
			BestL:      bestL,
			MainL:      mainL,
			GapMM:      diff * 1000.0,
			ScoreDelta: scoreDelta,
			Status:     status,
		})
	}

	for n := range s.V2.Elites {
		collectN(n)
	}
	for n := range s.V2.CertifiedWins {
		collectN(n)
	}
	if s.BaselineScore > 0 {
		bestSummary.CurrentScore = s.BaselineScore + certifiedDelta
	}
	sort.Slice(bestRows, func(i, j int) bool {
		if bestRows[i].GapMM != bestRows[j].GapMM {
			return bestRows[i].GapMM < bestRows[j].GapMM
		}
		return bestRows[i].N < bestRows[j].N
	})
	maxRows := 25
	if bestSummary.StrictWins > maxRows {
		maxRows = bestSummary.StrictWins
	}
	if len(bestRows) > maxRows {
		bestRows = bestRows[:maxRows]
	}

	payload := publicStatsPayload{
		Status:     "online",
		UptimeSec:  uptimeSec,
		ServerTime: now.Format(time.RFC3339),
		Fleet: publicFleetStats{
			OnlineWorkers:         onlineCount,
			RegisteredWorkers:     len(wRows),
			ActiveGPUs:            activeGPUs,
			ActiveCPUs:            activeCPUs,
			LiveThroughputPerSec:  liveThroughput,
			TotalLayoutsEvaluated: totalLayouts,
			Workers:               publicWorkers,
		},
		Jobs: publicJobStats{
			TotalCompleted:      totalCompleted,
			ActiveLeases:        activeLeases,
			PendingQueue:        pendingQueue,
			RefineBufferItems:   s.totalRefineItemsLocked(),
			RefineReadyGroups:   ready,
			RefineWaitingGroups: waiting,
			RefineOldestSec:     oldest,
			TotalRequeues:       s.V2.TotalRequeues,
			DedupSaved:          s.Dedup.SkippedRefineDups + s.Dedup.SkippedCloseDups,
			AutoWave:            s.AutoWave,
			Stages:              stages,
		},
		BestCurrent: publicBestCurrent{
			Summary: bestSummary,
			Results: bestRows,
		},
	}
	s.Unlock()

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(payload)
}

const publicStatsHTML = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FamilyForge — Cluster Stats</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --green:#3fb950; --blue:#58a6ff; --amber:#d29922; }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px; background:var(--bg); color:var(--fg); font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; max-width:1440px; margin-inline:auto; }
  .head { display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:12px; margin-bottom:6px; }
  h1 { font-size:19px; margin:0; display:flex; align-items:center; gap:10px; }
  .sub { color:var(--muted); margin-bottom:20px; }
  .pill { display:inline-block; padding:1px 8px; border-radius:99px; font-size:11px; border:1px solid var(--border); }
  .on { color:var(--green); border-color:var(--green); }
  .off { color:var(--muted); }
  .win { color:var(--green); font-weight:700; }
  .near { color:var(--amber); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:14px 16px; }
  .card h2 { font-size:11.5px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 8px; }
  .card-head { display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:10px; margin-bottom:8px; }
  .card-head h2 { margin:0; }
  .best-meta { color:var(--muted); font-size:12px; }
  .kpi { font-size:24px; font-weight:700; }
  .kpi-sub { color:var(--muted); font-size:12px; margin-top:4px; }
  .two { display:grid; grid-template-columns:minmax(400px,0.95fr) minmax(0,1.45fr); gap:12px; align-items:start; margin-bottom:16px; }
  @media (max-width:1140px) { .two { grid-template-columns:1fr; } }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:6px 7px; border-bottom:1px solid var(--border); white-space:nowrap; }
  th { color:var(--muted); font-weight:600; }
  td.num, th.num { text-align:right; }
</style>
</head>
<body>
  <div class="head">
    <h1>FamilyForge <span id="statusPill" class="pill off">connecting...</span></h1>
    <span id="updatedAt" style="color:var(--muted);font-size:12px"></span>
  </div>
  <div class="sub">Distributed CPU + GPU compute fleet telemetry</div>

  <div class="grid">
    <div class="card">
      <h2>Workers Online</h2>
      <div class="kpi" id="kWorkers">-</div>
      <div class="kpi-sub" id="kWorkersSub">-</div>
    </div>
    <div class="card">
      <h2>Live Throughput</h2>
      <div class="kpi" id="kRate">-</div>
      <div class="kpi-sub" id="kLayouts">-</div>
    </div>
    <div class="card">
      <h2>Jobs Completed</h2>
      <div class="kpi" id="kJobs">-</div>
      <div class="kpi-sub" id="kJobsSub">-</div>
    </div>
    <div class="card">
      <h2>Server Uptime</h2>
      <div class="kpi" id="kUptime">-</div>
      <div class="kpi-sub" id="kDedup">-</div>
    </div>
    <div class="card">
      <h2>Current Score</h2>
      <div class="kpi" id="kScore">-</div>
      <div class="kpi-sub" id="kScoreSub">Awaiting baseline</div>
    </div>
  </div>

  <div class="two">
    <div class="card" style="overflow-x:auto">
      <h2>Pipeline Stage Queues</h2>
      <table>
        <thead><tr><th>Stage</th><th class="num">Pending</th><th class="num">Active</th><th class="num">Recent</th></tr></thead>
        <tbody id="tblStages"></tbody>
      </table>
    </div>
    <div class="card" style="overflow-x:auto">
      <h2>Fleet Workers</h2>
      <table>
        <thead><tr><th>Worker</th><th>Hardware</th><th>State</th><th>Stage</th><th class="num">Jobs</th><th class="num">Layouts</th><th class="num">Rate</th></tr></thead>
        <tbody id="tblWorkers"></tbody>
      </table>
    </div>
  </div>

  <div class="card" style="overflow-x:auto">
    <div class="card-head">
      <h2>Best Current Results</h2>
      <div id="bestSummary" class="best-meta">-</div>
    </div>
    <table>
      <thead>
        <tr>
          <th>n</th>
          <th class="num">Best L</th>
          <th class="num">Baseline L</th>
          <th class="num">&Delta;L (mm)</th>
          <th class="num">&Delta;Score</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody id="tblBest"></tbody>
    </table>
  </div>

<script>
function fmtUptime(s) {
  s = Math.max(0, Number(s||0));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  if (d > 0) return d + 'd ' + h + 'h ' + m + 'm';
  if (h > 0) return h + 'h ' + m + 'm ' + sec + 's';
  return m + 'm ' + sec + 's';
}
function fmtInt(n) { return Number(n||0).toLocaleString(); }
function fmtRate(r) {
  r = Number(r||0);
  if (r <= 0) return '0 /s';
  if (r >= 1000) return (r/1000).toFixed(1) + 'k /s';
  return Math.round(r) + ' /s';
}
function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
async function poll() {
  try {
    const r = await fetch('/api/public/stats', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    const pill = document.getElementById('statusPill');
    pill.textContent = d.status || 'online';
    pill.className = 'pill on';
    document.getElementById('updatedAt').textContent = 'Updated ' + (d.server_time || '').replace('T',' ').replace('Z',' UTC');

    document.getElementById('kWorkers').textContent = fmtInt(d.fleet.online_workers) + ' online';
    document.getElementById('kWorkersSub').textContent =
      fmtInt(d.fleet.active_gpus) + ' GPUs · ' + fmtInt(d.fleet.active_cpus) + ' CPU workers';

    document.getElementById('kRate').textContent = fmtRate(d.fleet.live_throughput_layouts_per_sec || d.fleet.live_throughput_per_sec);
    document.getElementById('kLayouts').textContent = fmtInt(d.fleet.total_layouts_evaluated) + ' layouts evaluated';

    document.getElementById('kJobs').textContent = fmtInt(d.jobs.total_completed);
    document.getElementById('kJobsSub').textContent =
      fmtInt(d.jobs.active_leases) + ' active · ' + fmtInt(d.jobs.pending_queue) + ' queued · refine ' + fmtInt(d.jobs.refine_buffer_items) +
      ' layouts · ' + fmtInt(d.jobs.refine_ready_groups) + ' groups ready / ' + fmtInt(d.jobs.refine_waiting_groups) +
      ' waiting · oldest ' + fmtInt(d.jobs.refine_oldest_sec) + 's';

    document.getElementById('kUptime').textContent = fmtUptime(d.uptime_sec);
    document.getElementById('kDedup').textContent =
      fmtInt(d.jobs.dedup_saved) + ' duplicate evaluations skipped';

    const order = ['family_search','squeeze_broad','squeeze_refine','close_certify'];
    const st = d.jobs.stages || {};
    document.getElementById('tblStages').innerHTML = order.map(k => {
      const x = st[k] || {pending:0,leased:0,completed:0};
      const prepared = x.prepared ? ' (' + fmtInt(x.prepared) + ' prepared)' : '';
      return '<tr><td><b>' + esc(k) + '</b></td><td class="num">' + fmtInt(x.pending) + prepared + '</td><td class="num">' + fmtInt(x.leased) + '</td><td class="num">' + fmtInt(x.completed) + '</td></tr>';
    }).join('');

    const ws = d.fleet.workers || [];
    document.getElementById('tblWorkers').innerHTML = ws.length ? ws.map(w =>
      '<tr><td>' + esc(w.worker_id) + '</td><td>' + esc(w.device_type || '-') + '</td>' +
      '<td><span class="pill ' + (w.online ? 'on' : 'off') + '">' + (w.online ? 'online' : 'idle') + '</span></td>' +
      '<td>' + esc(w.active_stage || '-') + '</td>' +
      '<td class="num">' + fmtInt(w.jobs_completed) + '</td>' +
      '<td class="num">' + fmtInt(w.total_layouts) + '</td>' +
      '<td class="num">' + (w.online && w.throughput_per_sec > 0 ? fmtRate(w.throughput_per_sec) : '-') + '</td></tr>'
    ).join('') : '<tr><td colspan="7" style="color:var(--muted)">No active workers in the last 10 minutes</td></tr>';

    const bc = d.best_current || {};
    const bs = bc.summary || {};
    const br = bc.results || [];
    const hasScore = Number.isFinite(bs.current_score);
    const wins = bs.certified_wins || 0;
    document.getElementById('kScore').textContent = hasScore ? bs.current_score.toFixed(8) : '-';
    document.getElementById('kScoreSub').textContent = !hasScore ? 'Awaiting baseline'
      : wins ? 'Main + ' + fmtInt(wins) + ' certified ' + (wins === 1 ? 'win' : 'wins') : 'Main baseline';

    const deltaScore = Number(bs.targets_score_delta || 0);
    const baseTag = (Number(bs.baseline_score || 0) > 0)
      ? (' &middot; baseline ' + Number(bs.baseline_score).toFixed(8))
      : '';
    document.getElementById('bestSummary').innerHTML =
      '<span class="win">' + fmtInt(bs.strict_wins) + ' strict wins</span> (' + fmtInt(bs.certified_wins) + ' certified) &middot; ' +
      fmtInt(bs.exact_ties) + ' ties &middot; ' +
      fmtInt(bs.evaluated_targets) + '/' + fmtInt(bs.total_targets) + ' targets evaluated &middot; ' +
      '&Delta;score ' + (deltaScore <= 0 ? '<span class="win">' + deltaScore.toFixed(9) + '</span>' : '+' + deltaScore.toFixed(9)) + baseTag;
    document.getElementById('tblBest').innerHTML = br.length ? br.map(x => {
      const gap = Number(x.gap_mm || 0);
      const sd = Number(x.score_delta || 0);
      const cls = gap <= -1e-3 ? 'win' : (Math.abs(gap) < 1e-3 ? 'near' : '');
      const stCls = x.status === 'certified' ? 'pill on' : 'pill off';
      return '<tr>' +
        '<td><b>' + fmtInt(x.n) + '</b></td>' +
        '<td class="num">' + Number(x.best_L || 0).toFixed(9) + '</td>' +
        '<td class="num">' + Number(x.main_L || 0).toFixed(9) + '</td>' +
        '<td class="num ' + cls + '">' + (gap >= 0 ? '+' : '') + gap.toFixed(6) + '</td>' +
        '<td class="num ' + cls + '">' + (sd >= 0 ? '+' : '') + sd.toFixed(9) + '</td>' +
        '<td><span class="' + stCls + '">' + esc(x.status || 'closed') + '</span></td>' +
      '</tr>';
    }).join('') : '<tr><td colspan="6" style="color:var(--muted)">No results recorded yet</td></tr>';
  } catch (e) {
    const pill = document.getElementById('statusPill');
    pill.textContent = 'offline';
    pill.className = 'pill off';
  }
}
poll();
setInterval(poll, 5000);
</script>
</body>
</html>`

const dashboardHTML = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FamilyForge v3 — Admin Dashboard</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --green:#3fb950; --blue:#58a6ff; --amber:#d29922; --red:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; padding:18px 24px; background:var(--bg); color:var(--fg); font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
  h1 { font-size:18px; margin:0 0 4px; display:flex; align-items:center; gap:10px; }
  .sub { color:var(--muted); margin-bottom:16px; }
  .bar { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:16px; }
  input, button { background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font:inherit; }
  button { cursor:pointer; }
  button:hover { border-color:var(--blue); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px 14px; }
  .card h2 { font-size:12px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); margin:0 0 8px; }
  .kpi { font-size:22px; font-weight:700; }
  .pill { display:inline-block; padding:1px 7px; border-radius:99px; font-size:11px; border:1px solid var(--border); }
  .on { color:var(--green); border-color:var(--green); }
  .off { color:var(--muted); }
  .win { color:var(--green); font-weight:700; }
  .near { color:var(--amber); }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:5px 8px; border-bottom:1px solid var(--border); white-space:nowrap; }
  th { color:var(--muted); font-weight:600; }
  .two { display:grid; grid-template-columns:1.25fr 1fr; gap:12px; margin-bottom:16px; }
  @media (max-width:1000px) { .two { grid-template-columns:1fr; } }
  #feed { max-height:220px; overflow-y:auto; font-size:12px; }
  .ev { padding:3px 0; border-bottom:1px dashed #21262d; }
</style>
</head>
<body>
  <h1>FamilyForge v3 Admin <span id="statusPill" class="pill off">disconnected</span></h1>
  <div class="sub">GPUs squeeze (Stage 1 BF16/FP32 + Stage 2 FP64) &middot; CPUs search families &amp; exact-close/certify &middot; Live shared elites &amp; basin dedup</div>
  <div class="bar">
    <input id="tok" type="password" placeholder="Bearer AUTH_TOKEN" style="width:280px">
    <button onclick="saveTok()">Connect</button>
    <button onclick="refreshStats()">Refresh</button>
    <button onclick="downloadCSV()">Download final.csv</button>
    <span id="meta" style="color:var(--muted)"></span>
  </div>

  <div class="grid">
    <div class="card"><h2>Online Fleet</h2><div class="kpi" id="kFleet">-</div><div id="kFleetSub" class="sub" style="margin:4px 0 0"></div></div>
    <div class="card"><h2>Certified Strict Wins</h2><div class="kpi win" id="kWins">-</div><div id="kElites" class="sub" style="margin:4px 0 0"></div></div>
    <div class="card"><h2>Stage Queues (pend / lease)</h2><div id="kQueues">-</div></div>
    <div class="card"><h2>Global Basin Dedup</h2><div class="kpi" id="kBasins">-</div><div id="kDedupSub" class="sub" style="margin:4px 0 0"></div></div>
  </div>

  <div class="two">
    <div class="card" style="overflow-x:auto">
      <h2>Active &amp; Recent Workers</h2>
      <table id="tblWorkers"><thead><tr><th>Worker</th><th>Device</th><th>Status</th><th>Active</th><th>Done</th><th>Layouts</th><th>Rate</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>Live Solver Event Stream</h2>
      <div id="feed"></div>
    </div>
  </div>

  <div class="two">
    <div class="card" style="overflow-x:auto">
      <h2>Closest to Main (Top 25 n)</h2>
      <table id="tblLeaders"><thead><tr><th>n</th><th>best_L</th><th>main_L</th><th>gap (mm)</th><th>Closed</th><th>Family</th><th>Worker</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card" style="overflow-x:auto">
      <h2>Adaptive UCB Bandit Rankings</h2>
      <table id="tblBandit"><thead><tr><th>Tier : Family</th><th>Pulls</th><th>Reward</th><th>Best Gap (mm)</th><th>Basins</th></tr></thead><tbody></tbody></table>
    </div>
  </div>

  <div class="card" style="overflow-x:auto;margin-bottom:16px">
    <h2>Personal Worker Tokens (Friends — Mint &amp; Revoke)</h2>
    <div class="bar" style="margin-bottom:10px">
      <input id="mintName" type="text" placeholder="Contributor name (e.g. alice-desktop)" style="width:260px">
      <button onclick="mintWorkerToken()">Mint Worker Token</button>
      <span id="mintOut" style="color:var(--green)"></span>
    </div>
    <table id="tblTokens">
      <thead>
        <tr>
          <th>Name</th>
          <th>Prefix</th>
          <th>Status</th>
          <th>Last Worker</th>
          <th>Last Seen</th>
          <th>Leased / Done</th>
          <th>Layouts</th>
          <th>Action</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

<script>
let seq = 0, syncing = false;
const tokInput = document.getElementById('tok');
tokInput.value = localStorage.getItem('ff_token') || '';

function headers() {
  return { 'Authorization': 'Bearer ' + (localStorage.getItem('ff_token') || '').trim() };
}
function saveTok() {
  localStorage.setItem('ff_token', tokInput.value.trim());
  seq = 0;
  refreshStats();
}
async function refreshStats() {
  const tok = (localStorage.getItem('ff_token') || '').trim();
  if (!tok) return;
  try {
    const r = await fetch('/api/v3/stats', { headers: headers() });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    const pill = document.getElementById('statusPill');
    pill.textContent = 'live seq=' + d.server_seq;
    pill.className = 'pill on';
    document.getElementById('kFleet').textContent = d.fleet.online_workers + ' online / ' + d.fleet.total_workers;
    document.getElementById('kFleetSub').textContent =
      'GPUs: ' + d.fleet.active_gpus + ' (FP64 A100+: ' + (d.fleet.high_fp64_online ? 'yes' : 'fallback') + ') | CPUs: ' + d.fleet.active_cpus;
    document.getElementById('kWins').textContent = (d.certified_wins || []).length;
    document.getElementById('kElites').textContent = d.elite_groups + ' n-groups with shared elites';

    const st = d.queues.stages;
    document.getElementById('kQueues').innerHTML =
      ['close_certify','squeeze_refine','squeeze_broad','family_search','legacy_v2'].map(k => {
        const s = st[k] || {pending:0,leased:0,completed:0};
        const extra = k === 'squeeze_refine' ? ' (' + d.queues.refine_buffer_items +
          ' layouts, ' + d.queues.refine_ready_groups + ' groups ready / ' + d.queues.refine_waiting_groups +
          ' waiting, oldest ' + d.queues.refine_oldest_sec + 's)' : s.prepared ? ' (' + s.prepared + ' prepared)' : '';
        return '<div><b>' + k + '</b>: ' + s.pending + ' / ' + s.leased + ' (done ' + s.completed + ')' + extra + '</div>';
      }).join('');

    document.getElementById('kBasins').textContent = d.dedup.closed_basins + ' closed / ' + d.dedup.total_basins;
    document.getElementById('kDedupSub').textContent =
      'Saved dups: ' + (d.dedup.skipped_refine_dups + d.dedup.skipped_close_dups) + ' | Canceled stale: ' + d.dedup.canceled_leases;

    const wb = document.querySelector('#tblWorkers tbody');
    wb.innerHTML = (d.fleet.workers || []).slice(0, 20).map(w =>
      '<tr><td>' + w.worker_id + '</td><td>' + (w.device_type||'-') + '</td>' +
      '<td><span class="pill ' + (w.online?'on':'off') + '">' + (w.online?'online':'idle') + '</span></td>' +
      '<td>' + (w.active_stage ? (w.active_stage + ' n=' + w.active_n) : '-') + '</td>' +
      '<td>' + w.jobs_completed + '</td><td>' + Number(w.total_layouts||0).toLocaleString() + '</td>' +
      '<td>' + (w.last_throughput ? w.last_throughput.toFixed(0)+'/s' : '-') + '</td></tr>'
    ).join('');

    const lb = document.querySelector('#tblLeaders tbody');
    lb.innerHTML = (d.closest_to_main || []).map(x => {
      const cls = x.gap_mm < 0 ? 'win' : (x.gap_mm < 15 ? 'near' : '');
      return '<tr><td><b>' + x.n + '</b></td><td>' + x.best_L.toFixed(7) + '</td><td>' + x.main_L.toFixed(7) + '</td>' +
        '<td class="' + cls + '">' + (x.gap_mm >= 0 ? '+' : '') + x.gap_mm.toFixed(4) + '</td>' +
        '<td>' + (x.closed ? 'yes' : 'gpu') + '</td><td>' + x.family + '</td><td>' + x.worker_id + '</td></tr>';
    }).join('');

    const bb = document.querySelector('#tblBandit tbody');
    bb.innerHTML = (d.bandit_top || []).map(b =>
      '<tr><td>' + b.key + '</td><td>' + b.pulls + '</td><td>' + b.mean_reward.toFixed(3) + '</td>' +
      '<td>' + (b.best_gap_mm < 90000 ? b.best_gap_mm.toFixed(3) : '-') + '</td><td>' + b.unique_basins + '</td></tr>'
    ).join('');

    if (!syncing) pollSync(d.server_seq);
    refreshTokens();
  } catch (e) {
    const pill = document.getElementById('statusPill');
    pill.textContent = e.message;
    pill.className = 'pill off';
  }
}
async function pollSync(startSeq) {
  syncing = true;
  seq = startSeq || seq;
  while ((localStorage.getItem('ff_token') || '').trim()) {
    try {
      const r = await fetch('/api/v3/sync?since=' + seq + '&wait=12', { headers: headers() });
      if (!r.ok) { await new Promise(res => setTimeout(res, 4000)); continue; }
      const d = await r.json();
      seq = d.server_seq || seq;
      const feed = document.getElementById('feed');
      (d.events || []).forEach(ev => {
        const div = document.createElement('div');
        div.className = 'ev';
        div.textContent = '[' + ev.ts.slice(11,19) + '] #' + ev.seq + ' ' + ev.kind + (ev.n ? ' n='+ev.n : '') + ' ' + JSON.stringify(ev.data||{});
        feed.prepend(div);
        while (feed.children.length > 60) feed.removeChild(feed.lastChild);
      });
      if ((d.events || []).length > 0) refreshStats();
    } catch (_) {
      await new Promise(res => setTimeout(res, 4000));
    }
  }
  syncing = false;
}
async function downloadCSV() {
  const r = await fetch('/api/v2/export/final.csv', { headers: headers() });
  if (!r.ok) { alert('Auth failed: ' + r.status); return; }
  const blob = await r.blob();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'final.csv';
  a.click();
}
function escHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
async function refreshTokens() {
  const tok = (localStorage.getItem('ff_token') || '').trim();
  if (!tok) return;
  try {
    const r = await fetch('/api/v3/admin/tokens', { headers: headers() });
    if (!r.ok) return;
    const d = await r.json();
    const tb = document.querySelector('#tblTokens tbody');
    const list = d.tokens || [];
    tb.innerHTML = list.length ? list.map(t =>
      '<tr><td><b>' + escHtml(t.name) + '</b></td>' +
      '<td><code>' + escHtml(t.token_prefix) + '...</code></td>' +
      '<td><span class="pill ' + (t.active ? 'on' : 'off') + '">' + (t.active ? 'active' : 'revoked') + '</span></td>' +
      '<td>' + escHtml(t.last_worker_id || '-') + '</td>' +
      '<td>' + escHtml(t.last_seen || '-') + '</td>' +
      '<td>' + Number(t.jobs_leased||0) + ' / ' + Number(t.jobs_completed||0) + '</td>' +
      '<td>' + Number(t.total_layouts||0).toLocaleString() + '</td>' +
      '<td>' + (t.active ? '<button onclick="revokeWorkerToken(\'' + escHtml(t.id) + '\',\'' + escHtml(t.name) + '\')" style="border-color:var(--red);color:var(--red);padding:3px 8px">Revoke</button>' : '-') + '</td></tr>'
    ).join('') : '<tr><td colspan="8" style="color:var(--muted)">No personal worker tokens minted yet</td></tr>';
  } catch (_) {}
}
async function mintWorkerToken() {
  const inp = document.getElementById('mintName');
  const name = (inp.value || '').trim();
  if (!name) { alert('Enter a contributor name first'); return; }
  const r = await fetch('/api/v3/admin/tokens', {
    method: 'POST',
    headers: Object.assign({ 'Content-Type': 'application/json' }, headers()),
    body: JSON.stringify({ name })
  });
  if (!r.ok) { alert('Mint failed: ' + await r.text()); return; }
  const d = await r.json();
  inp.value = '';
  const out = document.getElementById('mintOut');
  out.innerHTML = 'Minted for <b>' + escHtml(d.token_record.name) + '</b> (copy now — shown once): <input readonly value="' + escHtml(d.token) + '" style="width:360px;color:var(--green)" onclick="this.select()">';
  refreshTokens();
}
async function revokeWorkerToken(id, name) {
  if (!confirm('Revoke worker token for ' + name + '? Active WebSocket connections and leases for this token will terminate immediately.')) return;
  const r = await fetch('/api/v3/admin/tokens/revoke', {
    method: 'POST',
    headers: Object.assign({ 'Content-Type': 'application/json' }, headers()),
    body: JSON.stringify({ id })
  });
  if (!r.ok) { alert('Revoke failed: ' + await r.text()); return; }
  refreshTokens();
  refreshStats();
}
setInterval(refreshStats, 15000);
if (tokInput.value) refreshStats();
</script>
</body>
</html>`

func (s *State) handlePublicRoot(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(publicStatsHTML))
}

func (s *State) handleAdminDashboard(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/dashboard" && r.URL.Path != "/admin" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(dashboardHTML))
}
