package main

import "net/http"

const dashboardHTML = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FamilyForge v3 — Heterogeneous Distributed Solver</title>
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
  <h1>FamilyForge v3 <span id="statusPill" class="pill off">disconnected</span></h1>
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
        const extra = k === 'squeeze_refine' ? ' (buf ' + d.queues.refine_buffer_items + ')' : '';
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
setInterval(refreshStats, 15000);
if (tokInput.value) refreshStats();
</script>
</body>
</html>`

func (s *State) handleDashboard(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/dashboard" && r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(dashboardHTML))
}
