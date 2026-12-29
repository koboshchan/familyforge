package main

import (
	"sort"
	"sync"
	"time"
)

// EventBus maintains a bounded ring buffer of monotonic SyncEvents and wakes long-poll / SSE listeners.
type EventBus struct {
	mu                   sync.Mutex
	seq                  int64
	ring                 []SyncEvent
	maxRing              int
	epoch                int64
	changed              chan struct{}
	generation, winTotal int64
	subs                 map[*subscriber]bool
	bySize               map[int]map[*subscriber]bool
	batchWindow          time.Duration
	flush                *time.Timer
	dirty                map[int]bool
	replies              map[replyKey][]byte
}

func NewEventBus(maxRing int) *EventBus {
	if maxRing <= 0 {
		maxRing = EventRingSize
	}
	return &EventBus{
		ring:        make([]SyncEvent, 0, maxRing),
		maxRing:     maxRing,
		epoch:       time.Now().UnixMicro(),
		batchWindow: 5 * time.Millisecond,
	}
}

func (eb *EventBus) CurrentSeq() int64 {
	eb.mu.Lock()
	defer eb.mu.Unlock()
	return eb.seq
}

func (eb *EventBus) ResetSeq(seq int64) {
	eb.mu.Lock()
	defer eb.mu.Unlock()
	if seq > eb.seq {
		eb.seq = seq
	}
}

func (eb *EventBus) Publish(now time.Time, kind string, n int, data map[string]any) SyncEvent {
	eb.mu.Lock()
	eb.seq++
	ev := SyncEvent{
		Seq:       eb.seq,
		Kind:      kind,
		N:         n,
		Timestamp: now.UTC().Format(time.RFC3339),
		Data:      data,
	}
	if len(eb.ring) >= eb.maxRing {
		// Drop oldest 25% in one shift to amortize copies
		drop := eb.maxRing / 4
		if drop < 1 {
			drop = 1
		}
		copy(eb.ring, eb.ring[drop:])
		eb.ring = eb.ring[:len(eb.ring)-drop]
	}
	eb.ring = append(eb.ring, ev)
	eb.notifyLocked(ev)

	if eb.changed != nil {
		close(eb.changed)
		eb.changed = nil
	}
	eb.mu.Unlock()
	return ev
}

// Since returns events with Seq > sinceSeq.
// If sinceSeq == 0 or sinceSeq precedes the oldest buffered event, fullResync is true.
func (eb *EventBus) Since(sinceSeq int64, filterN int) (events []SyncEvent, curSeq int64, fullResync bool) {
	eb.mu.Lock()
	defer eb.mu.Unlock()
	curSeq = eb.seq
	if sinceSeq >= curSeq {
		return nil, curSeq, false
	}
	if sinceSeq <= 0 {
		return eb.filterLocked(0, filterN), curSeq, true
	}
	if len(eb.ring) > 0 && sinceSeq < eb.ring[0].Seq-1 {
		return eb.filterLocked(0, filterN), curSeq, true
	}
	return eb.filterLocked(sinceSeq, filterN), curSeq, false
}

func (eb *EventBus) filterLocked(sinceSeq int64, filterN int) []SyncEvent {
	// ResetSeq can leave gaps, so locate the first unread event by sequence.
	start := sort.Search(len(eb.ring), func(i int) bool { return eb.ring[i].Seq > sinceSeq })
	unread := eb.ring[start:]
	if filterN <= 0 {
		out := make([]SyncEvent, len(unread))
		copy(out, unread)
		return out
	}
	out := make([]SyncEvent, 0, min(16, len(unread)))
	for _, ev := range unread {
		if ev.N != 0 && ev.N != filterN {
			continue
		}
		out = append(out, ev)
	}
	return out
}

// WaitSince blocks until an event with Seq > sinceSeq arrives, timeout elapses, or ctxDone closes.
func (eb *EventBus) WaitSince(sinceSeq int64, filterN int, wait time.Duration, ctxDone <-chan struct{}) ([]SyncEvent, int64, bool) {
	evs, curSeq, resync := eb.Since(sinceSeq, filterN)
	if len(evs) > 0 || resync || wait <= 0 {
		return evs, curSeq, resync
	}

	eb.mu.Lock()
	if eb.seq > sinceSeq {
		eb.mu.Unlock()
		return eb.Since(sinceSeq, filterN)
	}
	// All listeners wait for the same next publication. Cancelled polls
	// drop their own references without contending on the bus mutex.
	if eb.changed == nil {
		eb.changed = make(chan struct{})
	}
	ch := eb.changed
	eb.mu.Unlock()

	timer := time.NewTimer(wait)
	defer timer.Stop()

	select {
	case <-ch:
	case <-timer.C:
	case <-ctxDone:
	}
	return eb.Since(sinceSeq, filterN)
}
