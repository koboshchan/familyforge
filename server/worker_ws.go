package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
)

// Each binary message is a one-line JSON header followed by LF and the
// unchanged body. IDs allow long polls and uploads to finish out of order.
const wsHeaderLimit = 4096

type workerRequest struct {
	ID     int64  `json:"id"`
	Method string `json:"method"`
	Path   string `json:"path"`
}

type workerReply struct {
	ID     int64 `json:"id"`
	Status int   `json:"status"`
	Gzip   bool  `json:"gzip,omitempty"`
}

type workerResponse struct {
	header http.Header
	status int
	bytes.Buffer
}

func (w *workerResponse) Header() http.Header  { return w.header }
func (w *workerResponse) WriteHeader(code int) { w.status = code }

func serveWorkerCall(ctx context.Context, mux http.Handler, handshake *http.Request, head workerRequest, body []byte) (out *workerResponse) {
	out = &workerResponse{header: make(http.Header), status: http.StatusOK}
	defer func() {
		// The WebSocket dispatch goroutine is outside net/http's panic guard.
		if recover() != nil {
			log.Print("worker WebSocket handler panicked")
			out.Reset()
			out.header = make(http.Header)
			http.Error(out, "worker operation failed", http.StatusInternalServerError)
		}
	}()
	u, err := url.ParseRequestURI(head.Path)
	if err != nil || u.IsAbs() || u.Host != "" || !strings.HasPrefix(head.Path, "/") || (head.Method != "GET" && head.Method != "POST") {
		http.Error(out, "invalid worker operation", http.StatusBadRequest)
		return
	}
	r, err := http.NewRequestWithContext(ctx, head.Method, head.Path, bytes.NewReader(body))
	if err != nil {
		http.Error(out, "bad request", http.StatusBadRequest)
		return
	}
	r.RemoteAddr = handshake.RemoteAddr
	r.Header.Set("Authorization", handshake.Header.Get("Authorization"))
	r.Header.Set("X-Worker-ID", handshake.Header.Get("X-Worker-ID"))
	if xff := handshake.Header.Get("X-Forwarded-For"); xff != "" {
		r.Header.Set("X-Forwarded-For", xff)
	}
	if xri := handshake.Header.Get("X-Real-IP"); xri != "" {
		r.Header.Set("X-Real-IP", xri)
	}
	if u.Path != "/api/v3/sync" || handshake.Header.Get("X-Worker-Gzip") == "1" {
		r.Header.Set("Accept-Encoding", "gzip")
	}
	mux.ServeHTTP(out, r)
	// Old clients only understand gzip on blob and baseline downloads.
	if handshake.Header.Get("X-Worker-Gzip") == "1" && out.status == http.StatusOK &&
		out.header.Get("Content-Type") == "application/json" && out.header.Get("Content-Encoding") == "" && out.Len() >= 1024 {
		if gz, err := GzipBytes(out.Bytes()); err == nil && len(gz) < out.Len() {
			out.Buffer = *bytes.NewBuffer(gz)
			out.header.Set("Content-Encoding", "gzip")
		}
	}
	return
}

func (s *State) workerSocket(mux http.Handler) http.HandlerFunc {
	upgrader := websocket.Upgrader{HandshakeTimeout: 10 * time.Second}
	return func(w http.ResponseWriter, r *http.Request) {
		principal, ok := s.authPrincipal(r)
		if !ok || !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		c, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		ctx, cancel := context.WithCancel(r.Context())
		build, _ := strconv.Atoi(r.Header.Get("X-Worker-Build"))
		session := &workerSession{build: build}
		ctx = context.WithValue(ctx, sessionKey{}, session)
		connID := s.registerWSConn(principal.TokenID, func() {
			cancel()
			_ = c.Close()
		})
		var calls sync.WaitGroup
		defer func() {
			s.unregisterWSConn(principal.TokenID, connID)
			cancel()
			c.Close()
			calls.Wait()
			s.disconnect(session)
		}()
		c.SetReadLimit(MaxV2BodyBytes + wsHeaderLimit + 1)
		refresh := func(string) error { return c.SetReadDeadline(time.Now().Add(90 * time.Second)) }
		c.SetPongHandler(refresh)
		var writer sync.Mutex
		writeControl := func(messageType int, data []byte, timeout time.Duration) error {
			writer.Lock()
			defer writer.Unlock()
			return c.WriteControl(messageType, data, time.Now().Add(timeout))
		}
		go func() {
			ticker := time.NewTicker(25 * time.Second)
			defer ticker.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-ticker.C:
					if writeControl(websocket.PingMessage, nil, 10*time.Second) != nil {
						c.Close()
						return
					}
				}
			}
		}()
		slots := make(chan struct{}, 64)
		var inFlight atomic.Int64
		for {
			_ = refresh("")
			kind, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if !s.isPrincipalActive(principal) {
				_ = writeControl(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.ClosePolicyViolation, "token revoked"), time.Second)
				return
			}
			line, body, found := bytes.Cut(data, []byte{'\n'})
			var head workerRequest
			if kind != websocket.BinaryMessage || !found || len(line) > wsHeaderLimit || json.Unmarshal(line, &head) != nil || head.ID <= 0 {
				_ = writeControl(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseProtocolError, "invalid worker frame"), time.Second)
				return
			}
			if inFlight.Add(int64(len(data))) > 2*MaxV2BodyBytes+2*wsHeaderLimit+2 {
				_ = writeControl(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseMessageTooBig, "too many bytes pending"), time.Second)
				return
			}
			slots <- struct{}{}
			calls.Add(1)
			go func() {
				defer calls.Done()
				defer func() { <-slots; inFlight.Add(-int64(len(data))) }()
				out := serveWorkerCall(ctx, mux, r, head, body)
				if ctx.Err() != nil {
					return
				}
				meta, _ := json.Marshal(workerReply{head.ID, out.status, out.header.Get("Content-Encoding") == "gzip"})
				writer.Lock()
				defer writer.Unlock()
				_ = c.SetWriteDeadline(time.Now().Add(30 * time.Second))
				msg, err := c.NextWriter(websocket.BinaryMessage)
				if err == nil {
					_, err = fmt.Fprintf(msg, "%s\n", meta)
				}
				if err == nil {
					_, err = msg.Write(out.Bytes())
				}
				if err == nil {
					err = msg.Close()
				}
				if err != nil {
					c.Close()
				}
			}()
		}
	}
}
