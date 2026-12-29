package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestOfflineReplay(t *testing.T) {
	s := pipelineState(t)
	testGPUWorker(s)
	now := s.now()
	p := AuthPrincipal{Role: RoleWorker, TokenID: "gpu", WorkerID: "cpu"}
	parent, err := s.Blobs.Put(makeRawBlobF64(39, 1))
	if err != nil {
		t.Fatal(err)
	}
	job := &V3Job{N: 39, WorkerID: "cpu", InputItems: []CandidateItem{{BlobHash: parent}}}
	plan, recs := s.standbyLocked(p, job, 7, nil, now)
	if plan == nil || len(recs) != offlineSlots || s.queueCountsLocked("").pendingBroad != 0 {
		t.Fatal(plan)
	}
	if _, extra := s.standbyLocked(p, job, 7, nil, now); len(extra) != 0 {
		t.Fatal("unbounded reservations")
	}
	raw := makeRawBlobF32Batch(4, 39)
	post := func(worker string, i int, data []byte, hash string, want int) {
		t.Helper()
		r := httptest.NewRequest("POST", "/api/v3/offline-report?id="+plan.Tickets[i].ID+"&sha256="+hash, bytes.NewReader(data))
		r.Header.Set("Authorization", "Bearer offline")
		r.Header.Set("X-Worker-ID", worker)
		w := httptest.NewRecorder()
		s.handleOfflineReport(w, r)
		if w.Code != want {
			t.Fatalf("%d want %d: %s", w.Code, want, w.Body)
		}
	}
	h := fmt.Sprintf("%x", sha256.Sum256(raw))
	post("other", 0, raw, h, 403)
	post("cpu", 0, raw[1:], h, 400)
	post("cpu", 0, raw, h, 200)
	post("cpu", 0, raw, h, 200) // lost ACK
	post("cpu", 0, raw, strings.Repeat("a", 64), 409)
	if s.queueCountsLocked("").pendingBroad != 1 {
		t.Fatal("duplicate downstream work")
	}
	s.BaselineSHA = "new"
	post("cpu", 1, raw, h, 410)
	s.BaselineSHA = ""
	s.Now = func() time.Time { return now.Add(25 * time.Hour) }
	post("cpu", 1, raw, h, 410)
	s.reclaimExpiredLocked(s.now())
	if s.queueCountsLocked("").pendingFamily != 0 {
		t.Fatal("expired standby became live")
	}
}

func TestNativeOfflineRestart(t *testing.T) {
	testOfflineRestart(t, os.Getenv("FF_TEST_CPU_WORKER"), "native")
}
func TestPythonOfflineRestart(t *testing.T) {
	testOfflineRestart(t, os.Getenv("FF_TEST_PYTHON"), "python")
}
func TestGUIOfflineRestart(t *testing.T) {
	testOfflineRestart(t, os.Getenv("FF_TEST_GUI_PROBE"), "gui")
}
func TestGUIOfflineLive(t *testing.T) {
	testOfflineRestart(t, os.Getenv("FF_TEST_GUI_PROBE"), "gui-live")
}

type offlineLog struct {
	b          bytes.Buffer
	saved      chan struct{}
	monitoring chan struct{}
}

func (l *offlineLog) Write(p []byte) (int, error) {
	n, err := l.b.Write(p)
	if bytes.Contains(l.b.Bytes(), []byte("[gui] monitoring")) {
		select {
		case l.monitoring <- struct{}{}:
		default:
		}
	}
	if bytes.Contains(l.b.Bytes(), []byte("[offline] saved")) {
		select {
		case l.saved <- struct{}{}:
		default:
		}
	}
	return n, err
}

func testOfflineRestart(t *testing.T, bin, mode string) {
	python, gui, live := mode == "python", mode == "gui", mode == "gui-live"
	if bin == "" {
		t.Skip("set FF_TEST_CPU_WORKER, FF_TEST_GUI_PROBE or FF_TEST_PYTHON")
	}
	bin, err := filepath.Abs(bin)
	if err != nil {
		t.Fatal(err)
	}
	s := pipelineState(t)
	testGPUWorker(s)
	var buf bytes.Buffer
	for i := 0; i < 39; i++ {
		binary.Write(&buf, binary.LittleEndian, [3]float64{float64(i % 7), float64(i / 7), 0})
	}
	h, err := s.Blobs.Put(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	s.BaselineBlobs[39] = h
	s.BaselineMainL[39] = 7
	s.V3Jobs["a"] = &V3Job{ID: "a", Status: "pending", Stage: StageFamilySearch, N: 39, MainL: 7, Family: "mixed_all", BatchSize: 8}
	s.V3JobOrder = []string{"a"}
	dir := t.TempDir()
	srv := httptest.NewUnstartedServer(s.buildMux())
	connections := make(chan net.Conn, 4)
	if live {
		srv.Config.ConnState = func(c net.Conn, state http.ConnState) {
			if state == http.StateHijacked {
				connections <- c
			}
		}
	}
	srv.Start()
	addr, url := srv.Listener.Addr().String(), srv.URL
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Second)
	defer cancel()
	command := func(cache string) *exec.Cmd {
		args := []string{"--server-url", url, "--worker-id", "cpu", "--device", "cpu", "--role", "cpu", "--cpu-workers", "1", "--offline", "--checkpoint-dir", cache, "--max-jobs", "1", "--no-auto-wave"}
		if gui || live {
			args = []string{"--gui-probe", url, cache}
		} else if python {
			args = append([]string{"-m", "familyforge.worker"}, args...)
		} else {
			args = append(args, "--no-seed-targets")
		}
		c := exec.CommandContext(ctx, bin, args...)
		c.Env = append(os.Environ(), "FAMILYFORGE_TOKEN=offline")
		if python {
			root, _ := filepath.Abs("../python")
			c.Env = append(c.Env, "PYTHONPATH="+root)
		}
		c.Dir = dir
		return c
	}
	out, err := command(dir).CombinedOutput()
	if err != nil || !bytes.Contains(out, []byte("cache warmed")) {
		t.Fatalf("warm %v %s", err, out)
	}
	if gui {
		s.Lock()
		s.WorkerTokens["gpu"].RevokedAt = "revoked"
		s.Unlock()
		out, err = command(dir).CombinedOutput()
		if err == nil || !(bytes.Contains(out, []byte("401")) || bytes.Contains(out, []byte("403"))) {
			t.Fatalf("warm cache bypassed token rejection: %v %s", err, out)
		}
		s.Lock()
		s.WorkerTokens["gpu"].RevokedAt = ""
		s.Unlock()
	}
	cmd := command(dir)
	if live {
		cmd.Args[1] = "--gui-live"
		select {
		case <-connections: // The initial cache-warming process has already exited.
		default:
			t.Fatal("missing initial GUI connection")
		}
	} else {
		srv.Close()
		out, err = command(t.TempDir()).CombinedOutput()
		if err == nil || !bytes.Contains(out, []byte("requires a warm")) {
			t.Fatalf("cold %v %s", err, out)
		}
	}
	log := offlineLog{saved: make(chan struct{}, 1), monitoring: make(chan struct{}, 1)}
	cmd.Stdout = &log
	cmd.Stderr = &log
	if err = cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	if live {
		select {
		case err = <-done:
			t.Fatalf("GUI startup: %v %s", err, log.b.String())
		case <-log.monitoring:
			srv.Close()
			// Hijacked WebSockets survive httptest.Server.Close.
			select {
			case c := <-connections:
				c.Close()
			default:
				t.Fatal("missing active GUI connection")
			}
		}
	}
	// Let a disconnected process persist work, then restore the same endpoint.
	select {
	case err = <-done:
		t.Fatalf("offline start: %v %s", err, log.b.String())
	case <-log.saved:
	}
	srv2 := httptest.NewUnstartedServer(s.buildMux())
	srv2.Listener.Close()
	srv2.Listener, err = net.Listen("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	srv2.Start()
	defer srv2.Close()
	err = <-done
	t.Log(log.b.String())
	if gui && !strings.Contains(strings.Split(log.b.String(), "[offline] saved")[0], "[gui] starting searches") {
		t.Fatal("GUI ran a cached search while paused")
	}
	if err != nil || !strings.Contains(log.b.String(), "[offline] saved") || !strings.Contains(log.b.String(), "[offline] synchronized") {
		t.Fatalf("resume %v", err)
	}
	s.Lock()
	defer s.Unlock()
	for _, j := range s.V3Jobs {
		if j.Offline != nil && j.Status == "pending" && j.SeedCount > 0 && s.Blobs.Has(j.SeedBlobHash) {
			return
		}
	}
	t.Fatal("missing offline GPU pack")
}

func TestOfflineReceiptSurvivesCoordinatorRestart(t *testing.T) {
	dir := t.TempDir()
	start := func() *State {
		s := NewStateWithDir(nil, "shared", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 600, false)
		testGPUWorker(s)
		return s
	}
	s := start()
	principal := AuthPrincipal{Role: RoleWorker, TokenID: "gpu", WorkerID: "cpu"}
	job := &V3Job{N: 39, WorkerID: "cpu", InputItems: []CandidateItem{{BlobHash: "granted"}}}
	plan, recs := s.standbyLocked(principal, job, 7, nil, s.now())
	if err := s.writeWalBatchLocked(true, recs...); err != nil {
		t.Fatal(err)
	}
	pack := makeRawBlobF32Batch(4, 39)
	submit := func(s *State) {
		path := fmt.Sprintf("/api/v3/offline-report?id=%s&sha256=%x", plan.Tickets[0].ID, sha256.Sum256(pack))
		r := httptest.NewRequest("POST", path, bytes.NewReader(pack))
		r.Header.Set("Authorization", "Bearer offline")
		r.Header.Set("X-Worker-ID", "cpu")
		w := httptest.NewRecorder()
		s.handleOfflineReport(w, r)
		if w.Code != 200 || s.queueCountsLocked("").pendingBroad != 1 {
			t.Fatalf("replay %d %s", w.Code, w.Body)
		}
	}
	submit(s)
	s.Close()
	s.Blobs.Close()
	restored := start()
	defer restored.Blobs.Close()
	defer restored.Close()
	submit(restored)
}
