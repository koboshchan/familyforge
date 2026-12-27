package main

import (
	"context"
	"strings"
	"time"
)

const ephemeralTTL = 45
const minimumWorkerBuild = 17

// One owner per socket, never per credential: a fleet can share one token.
type sessionKey struct{}
type workerSession struct {
	// Under State.Lock. A hint only, workers can still GET evicted parents.
	sentParents map[string]bool
	closed      bool
	build       int
}

// Gate only new work. Keep the socket and any previously issued leases usable
// so an older worker can finish its uploads, renew, report, or release.
func needsUpdate(ctx context.Context, build int) bool {
	session, _ := ctx.Value(sessionKey{}).(*workerSession)
	return build < minimumWorkerBuild || (session != nil && session.build < minimumWorkerBuild)
}

func isVM(id string) bool {
	id = strings.ToLower(id)
	return strings.HasPrefix(id, "vm-") || strings.Contains(id, "-vm-")
}

func workerOnline(w *WorkerInfo, now time.Time) bool {
	if w.session != nil && w.session.closed {
		return false
	}
	if w.Capabilities != nil && (w.Capabilities.Ephemeral || (w.Capabilities.Backend == "cpu" && isVM(w.WorkerID))) {
		return now.Sub(w.LastSeen) <= ephemeralTTL*time.Second
	}
	return now.Sub(w.LastSeen) <= OnlineWindowSec*time.Second
}

func (s *State) disconnect(owner *workerSession) {
	s.Lock()
	defer s.Unlock()
	owner.closed = true
	now := s.now()
	n := 0
	for _, j := range s.V3Jobs {
		if j != nil && j.Status == "leased" && j.session == owner {
			j.ExpiresAt = now.Add(-time.Nanosecond)
			if parent := s.V2.Jobs[j.ParentV2ID]; parent != nil && parent.LeaseID == j.LeaseID {
				parent.ExpiresAt = j.ExpiresAt
			}
			n++
		}
	}
	if n > 0 {
		s.pipeline.DisconnectRequeues += n
		s.reclaimExpiredLocked(now)
	}
}

// Keep a bounded wait per request. The mutex protects queue membership and
// notification; it is never held while a handler sleeps.
type closeWaiter struct {
	worker   string
	lo, hi   int
	ready    chan struct{}
	notified bool
	job      string
}

func (s *State) waitCloseLocked(ctx context.Context, id string, caps WorkerCapabilities, deadline time.Time) string {
	w := &closeWaiter{worker: id, lo: caps.MinN, hi: caps.MaxN, ready: make(chan struct{})}
	s.waiters = append(s.waiters, w)
	s.Unlock()
	timer := time.NewTimer(time.Until(deadline))
	select {
	case <-w.ready:
	case <-ctx.Done():
	case <-timer.C:
	}
	timer.Stop()
	s.Lock()
	for i, p := range s.waiters {
		if p == w {
			s.waiters = append(s.waiters[:i], s.waiters[i+1:]...)
			break
		}
	}
	if w.notified {
		delete(s.reserved, w.job)
	}
	return w.job
}

// Signal one eligible slot per close job. Rotate that worker's other slots
// behind competing workers, so a wide hybrid cannot take the entire burst.
func (s *State) wakeCloseLocked(j *V3Job) bool {
	if j == nil || j.Stage != StageCloseCertify || j.Status != "pending" || s.reserved[j.ID] != nil {
		return false
	}
	n := j.N
	for _, w := range s.waiters {
		if w.notified || n < w.lo || n > w.hi {
			continue
		}
		w.notified = true
		w.job = j.ID
		if s.reserved == nil {
			s.reserved = make(map[string]*closeWaiter)
		}
		s.reserved[j.ID] = w
		close(w.ready)
		var tail []*closeWaiter
		head := s.waiters[:0]
		for _, p := range s.waiters {
			if p.worker == w.worker {
				tail = append(tail, p)
			} else {
				head = append(head, p)
			}
		}
		s.waiters = append(head, tail...)
		return true
	}
	return false
}

type timing struct {
	Samples int64   `json:"samples"`
	TotalMS float64 `json:"total_ms"`
	MaxMS   float64 `json:"max_ms"`
}

// Durations are milliseconds. Report time belongs to the preceding report
// on this slot; it cannot be known until that response arrives.
type clientTiming struct {
	Lease    float64 `json:"lease_ms"`
	Download float64 `json:"download_ms"`
	Solver   float64 `json:"solver_ms"`
	Upload   float64 `json:"upload_ms"`
	Report   float64 `json:"previous_report_ms"`
	Idle     float64 `json:"idle_ms"`
}

func (p *cpuTimings) record(stats *ReportStats) {
	if stats == nil || stats.Pipeline == nil {
		return
	}
	c := stats.Pipeline
	for _, m := range []struct {
		t  *timing
		ms float64
	}{
		{&p.ClientLease, c.Lease}, {&p.Download, c.Download}, {&p.Solver, c.Solver},
		{&p.Upload, c.Upload}, {&p.Report, c.Report}, {&p.Idle, c.Idle},
	} {
		if m.ms >= 0 && m.ms <= 7200000 {
			m.t.add(time.Duration(m.ms * 1e6))
		}
	}
}
func (t *timing) add(d time.Duration) {
	ms := float64(d) / 1e6
	t.Samples++
	t.TotalMS += ms
	t.MaxMS = max(t.MaxMS, ms)
}

type pipelineStats struct {
	PreparedGrants     int        `json:"prepared_grants"`
	OnDemandGrants     int        `json:"on_demand_grants"`
	UpdateRequired     int        `json:"update_required"`
	Family             cpuTimings `json:"family_search"`
	BroadGrants        int        `json:"broad_grants"`
	RefineGrants       int        `json:"refine_grants"`
	CloseGrants        int        `json:"close_grants"`
	FamilyGrants       int        `json:"family_grants"`
	ShortGrants        int        `json:"short_grants"`
	Requests           int        `json:"lease_requests"`
	Granted            int        `json:"granted"`
	Empty              int        `json:"empty"`
	DisconnectRequeues int        `json:"disconnect_requeues"`
	LockWait           timing     `json:"lease_lock_wait"`
	Scheduler          timing     `json:"scheduler"`
	Lease              timing     `json:"lease_including_wait"`
	Close              timing     `json:"close_lease_to_report"`
	RefineWait         timing     `json:"refine_queue_age"`
	cpuTimings
}

type cpuTimings struct {
	Download    timing `json:"client_download"`
	Solver      timing `json:"client_solver"`
	Upload      timing `json:"client_upload"`
	Report      timing `json:"client_report"`
	Idle        timing `json:"client_idle"`
	ClientLease timing `json:"client_lease"`
}
