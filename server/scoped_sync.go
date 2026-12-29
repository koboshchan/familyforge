package main

import (
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const maxWatch = 32

// Each size has its own coverage cursor. A newly acquired size can be ahead
// of a concurrent global poll or behind it when a client changes subscriptions.
type watchSet map[int]int64

func parseWatch(raw string) (watchSet, bool) {
	w := watchSet{}
	if raw == "" {
		return w, true
	}
	if len(raw) > 1024 {
		return nil, false
	}
	for _, item := range strings.Split(raw, ",") {
		key, val, ok := strings.Cut(item, ".")
		n, e := strconv.Atoi(key)
		rev, f := strconv.ParseInt(val, 10, 64)
		if !ok || e != nil || f != nil || n < 1 || n > 1000 || rev < -1 || len(w) >= maxWatch {
			return nil, false
		}
		w[n] = rev
	}
	return w, true
}

type scopedReply struct {
	workerDelta
	Version    int   `json:"sync_version"`
	Generation int64 `json:"generation"`
	WinTotal   int64 `json:"win_total"`
	Covered    []int `json:"covered"`
	// An empty replacement removes every previous closure for that size.
	Replace map[int][]string `json:"replace,omitempty"`
}

type subscriber struct {
	worker string
	watch  watchSet
	ready  chan struct{}
}

func (bus *EventBus) removeLocked(sub *subscriber) {
	if !bus.subs[sub] {
		return
	}
	delete(bus.subs, sub)
	for n := range sub.watch {
		delete(bus.bySize[n], sub)
		if len(bus.bySize[n]) == 0 {
			delete(bus.bySize, n)
		}
	}
	close(sub.ready)
}

func (bus *EventBus) wakeLocked(n int) {
	for sub := range bus.bySize[n] {
		bus.removeLocked(sub)
	}
}

func (bus *EventBus) notifyLocked(ev SyncEvent) {
	if ev.Kind == "win_certified" {
		bus.winTotal++
	}
	if ev.Kind == "baseline_updated" {
		bus.generation = ev.Seq
	}
	switch ev.Kind {
	case "baseline_updated", "best_updated", "elite_improved", "win_certified":
		for sub := range bus.subs {
			bus.removeLocked(sub)
		}
	case "basin_closed", "basin_removed":
		if len(bus.bySize[ev.N]) == 0 {
			return
		}
		if bus.batchWindow <= 0 {
			bus.wakeLocked(ev.N)
			return
		}
		// One bounded window for a burst, not a new timer per worker or event.
		if bus.flush == nil {
			bus.dirty = map[int]bool{}
			bus.flush = time.AfterFunc(bus.batchWindow, func() {
				bus.mu.Lock()
				for n := range bus.dirty {
					bus.wakeLocked(n)
				}
				bus.dirty = nil
				bus.flush = nil
				bus.mu.Unlock()
			})
		}
		bus.dirty[ev.N] = true
	default:
		bus.wakeLocked(ev.N)
	}
}

func (bus *EventBus) stamp(worker string, n int) (int64, int64) {
	bus.mu.Lock()
	defer bus.mu.Unlock()
	// End a poll when a lease extends the worker's current subscription.
	if n == 0 {
		return bus.seq, bus.generation
	}
	for sub := range bus.subs {
		if _, ok := sub.watch[n]; !ok && sub.worker == worker {
			bus.removeLocked(sub)
		}
	}
	return bus.seq, bus.generation
}

// Scan the ring once, under its own mutex. Hold no state lock during
// a long poll or while encoding a reply.
func (bus *EventBus) scopedRead(since, epoch int64, worker string, watch watchSet, listen bool) (scopedReply, []SyncEvent, *subscriber) {
	bus.mu.Lock()
	defer bus.mu.Unlock()
	d := scopedReply{Version: 2, Generation: bus.generation, WinTotal: bus.winTotal}
	d.Epoch = bus.epoch
	d.Seq = bus.seq
	floor := bus.seq
	if len(bus.ring) > 0 {
		floor = bus.ring[0].Seq - 1
	}
	d.Full = epoch != bus.epoch || since < floor || since > bus.seq || since < bus.generation
	start := since
	for n, rev := range watch {
		d.Covered = append(d.Covered, n)
		if d.Full || rev < floor || rev > bus.seq || rev < bus.generation {
			if d.Replace == nil {
				d.Replace = map[int][]string{}
			}
			d.Replace[n] = nil
		} else if rev < start {
			start = rev
		}
	}
	var events []SyncEvent
	if !d.Full {
		for i := len(bus.ring) - 1; i >= 0; i-- {
			ev := bus.ring[i]
			if ev.Seq <= start {
				break
			}
			rev, ok := watch[ev.N]
			if ok && ev.Kind == "basins_invalidated" && ev.Seq > rev {
				if d.Replace == nil {
					d.Replace = map[int][]string{}
				}
				d.Replace[ev.N] = nil
			}
			_, reset := d.Replace[ev.N]
			global := ev.Kind == "best_updated" || ev.Kind == "elite_improved" || ev.Kind == "win_certified"
			if (global && ev.Seq > since) || (ok && !reset && ev.Seq > rev) {
				events = append(events, ev)
			}
		}
		for i, j := 0, len(events)-1; i < j; i, j = i+1, j-1 {
			events[i], events[j] = events[j], events[i]
		}
	}
	if listen && !d.Full && len(d.Replace) == 0 && len(events) == 0 {
		sub := &subscriber{worker, watch, make(chan struct{})}
		if bus.subs == nil {
			bus.subs = map[*subscriber]bool{}
		}
		bus.subs[sub] = true
		if bus.bySize == nil {
			bus.bySize = map[int]map[*subscriber]bool{}
		}
		for n := range watch {
			if bus.bySize[n] == nil {
				bus.bySize[n] = map[*subscriber]bool{}
			}
			bus.bySize[n][sub] = true
		}
		return d, nil, sub
	}
	return d, events, nil
}

func (s *State) scopedSync(w http.ResponseWriter, r *http.Request, p AuthPrincipal, since int64, wait time.Duration) {
	q := r.URL.Query()
	watch, ok := parseWatch(q.Get("watch"))
	if !ok {
		http.Error(w, "invalid watch", 400)
		return
	}
	epoch, _ := strconv.ParseInt(q.Get("epoch"), 10, 64)
	bus := s.Events
	d, events, sub := bus.scopedRead(since, epoch, p.WorkerID, watch, wait > 0)
	if sub != nil {
		timer := time.NewTimer(wait)
		select {
		case <-sub.ready:
		case <-timer.C:
		case <-r.Context().Done():
		}
		timer.Stop()
		bus.mu.Lock()
		bus.removeLocked(sub)
		bus.mu.Unlock()
		if r.Context().Err() != nil {
			return
		}
		d, events, _ = bus.scopedRead(since, epoch, p.WorkerID, watch, false)
	}
	if d.Full || len(d.Replace) > 0 {
		// Re-read the sequence under the publication lock before copying state.
		s.Lock()
		d, events, _ = bus.scopedRead(since, epoch, p.WorkerID, watch, false)
		if d.Full {
			d.Baseline = s.BaselineSHA
			if len(d.Baseline) > 8 {
				d.Baseline = d.Baseline[:8]
			}
			d.Best = make(map[int]float64, len(s.BestL))
			for n, l := range s.BestL {
				d.Best[n] = l
			}
		}
		for n := range d.Replace {
			d.Replace[n] = s.closedSnapshotLocked(n)
		}
		s.Unlock()
	}
	// Cache only this public projection. The authenticated handler has
	// already checked the role. Identical readers can reuse encoded bursts.
	key := replyKey{since, epoch, d.Seq, q.Get("watch"), r.Header.Get("Accept-Encoding") == "gzip"}
	cacheable := d.Full || len(d.Replace) > 0 || len(events) > 1
	var data []byte
	if cacheable {
		bus.mu.Lock()
		data = bus.replies[key]
		bus.mu.Unlock()
	}
	if data == nil {
		if len(d.Replace) > 0 {
			// An exact snapshot already contains all transitions through Seq.
			for n := range d.Replace {
				watch[n] = d.Seq
			}
		}
		d.workerDelta.foldFor(events, watch)
		d.Wins = 0
		var err error
		data, err = json.Marshal(d)
		if err != nil {
			http.Error(w, "encoding failed", 500)
			return
		}
		if key.compress && len(data) >= 1024 {
			if compressed, err := GzipBytes(data); err == nil && len(compressed) < len(data) {
				data = compressed
			}
		}
		if cacheable && len(data) <= 256<<10 {
			bus.mu.Lock()
			if bus.replies == nil || len(bus.replies) >= 32 {
				bus.replies = map[replyKey][]byte{}
			}
			bus.replies[key] = data
			bus.mu.Unlock()
		}
	}
	if len(data) > 0 && data[0] == 0x1f {
		w.Header().Set("Content-Encoding", "gzip")
	}
	w.Header().Set("Vary", "Accept-Encoding")
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(200)
	_, _ = w.Write(data)
}

func (s *State) closedSnapshotLocked(n int) []string {
	if s.closedSnapshots == nil {
		s.closedSnapshots = map[int][]string{}
	}
	if snap, ok := s.closedSnapshots[n]; ok {
		return snap
	}
	// Immutable slices can be shared by readers after releasing State.Lock.
	snap := s.collectClosedBasinsLocked(n, len(s.Basins[n])+1)
	if snap == nil {
		snap = []string{}
	}
	if len(s.closedSnapshots) >= 64 {
		s.closedSnapshots = map[int][]string{}
	}
	s.closedSnapshots[n] = snap
	return snap
}

type replyKey struct {
	since, epoch, seq int64
	watch             string
	compress          bool
}
