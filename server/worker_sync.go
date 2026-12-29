package main

import (
	"net/http"
	"strconv"
	"time"
)

// Compact worker replies carry only public state consumed by the live mirror.
// Admin and filtered feeds retain their ordered event streams.
type workerDelta struct {
	Epoch    int64            `json:"sync_epoch"`
	Seq      int64            `json:"server_seq"`
	Full     bool             `json:"full_resync"`
	Baseline string           `json:"baseline_sha,omitempty"`
	Best     map[int]float64  `json:"best_L,omitempty"`
	Closed   map[int][]string `json:"closed_basins,omitempty"`
	Reopened map[int][]string `json:"reopened_basins,omitempty"`
	Wins     int              `json:"wins,omitempty"`
}

func (s *State) workerSync(w http.ResponseWriter, r *http.Request, since int64, wait time.Duration) {
	epoch, _ := strconv.ParseInt(r.URL.Query().Get("epoch"), 10, 64)
	d := workerDelta{Epoch: s.Events.epoch}
	d.Full = epoch != d.Epoch || since < 0 || since > s.Events.CurrentSeq()
	if !d.Full {
		events, seq, gap := s.Events.WaitSince(since, 0, wait, r.Context().Done())
		d.Seq = seq
		// A matching epoch at zero already has the initial snapshot.
		d.Full = gap && (since != 0 || len(events) == 0 || events[0].Seq != 1)
		if !d.Full {
			d.fold(events)
		}
	}
	if d.Full {
		// Snapshot and cursor must describe the same state. Never replay
		// historical baseline changes on top of a current snapshot.
		s.Lock()
		d = workerDelta{Epoch: s.Events.epoch, Seq: s.Events.CurrentSeq(), Full: true,
			Baseline: s.BaselineSHA, Best: make(map[int]float64, len(s.BestL)), Closed: make(map[int][]string)}
		if len(d.Baseline) > 8 {
			d.Baseline = d.Baseline[:8]
		}
		for n, l := range s.BestL {
			d.Best[n] = l
		}
		for n := range s.Basins {
			if hashes := s.collectClosedBasinsLocked(n, 64); len(hashes) > 0 {
				d.Closed[n] = hashes
			}
		}
		s.Unlock()
	}
	writeJSON(w, http.StatusOK, d)
}

func (d *workerDelta) fold(events []SyncEvent) { d.foldFor(events, nil) }
func (d *workerDelta) foldFor(events []SyncEvent, watch watchSet) {
	type basin struct {
		n    int
		hash string
	}
	var status map[basin]bool
	for _, ev := range events {
		n := ev.N
		var best float64
		closed := false
		switch ev.Kind {
		case "baseline_updated":
			d.Full = true
			return
		case "best_updated":
			best, _ = ev.Data["best_L"].(float64)
		case "elite_improved":
			best, _ = ev.Data["L"].(float64)
			closed, _ = ev.Data["closed"].(bool)
		case "basin_closed":
			closed = true
		case "win_certified":
			d.Wins++
			closed = true
		}
		if n <= 0 {
			continue
		}
		if best > 0 && (d.Best[n] == 0 || best < d.Best[n]) {
			if d.Best == nil {
				d.Best = make(map[int]float64)
			}
			d.Best[n] = best
		}
		// The scoped feed uses explicit state transitions. An older elite
		// can remain in the pool after a better candidate reopens its basin.
		if watch != nil && (ev.Kind == "elite_improved" || ev.Kind == "win_certified") {
			continue
		}
		if rev, ok := watch[n]; watch != nil && (!ok || ev.Seq <= rev) {
			continue
		}
		if !closed && ev.Kind != "basin_reopened" && ev.Kind != "basin_removed" {
			continue
		}
		hash, _ := ev.Data["graph_hash"].(string)
		if hash == "" {
			continue
		}
		if status == nil {
			status = make(map[basin]bool)
		}
		// Only the last transition matters when a better candidate reopens a basin.
		status[basin{n, hash}] = closed
	}
	for b, closed := range status {
		if closed {
			if d.Closed == nil {
				d.Closed = make(map[int][]string)
			}
			d.Closed[b.n] = append(d.Closed[b.n], b.hash)
		} else {
			if d.Reopened == nil {
				d.Reopened = make(map[int][]string)
			}
			d.Reopened[b.n] = append(d.Reopened[b.n], b.hash)
		}
	}
}
