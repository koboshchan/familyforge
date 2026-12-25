package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func TestWorkerSocket(t *testing.T) {
	dir := t.TempDir()
	s := NewStateWithDir(map[string]string{"deviceSecret": "worker"}, "sharedTok", filepath.Join(dir, "hall.json"), filepath.Join(dir, "v2.json"), dir, 120, false)
	t.Cleanup(s.Blobs.Close)
	defer s.Close()
	server := httptest.NewServer(s.buildMux())
	defer server.Close()
	addr := "ws" + strings.TrimPrefix(server.URL, "http") + "/api/v3/ws"
	dial := func(auth string) (*websocket.Conn, *http.Response, error) {
		h := http.Header{}
		h.Set("Authorization", auth)
		h.Set("X-Worker-ID", "socket-worker")
		return websocket.DefaultDialer.Dial(addr, h)
	}
	for _, token := range []string{"", "sharedTok", "Bearer wrong"} {
		_, resp, err := dial(token)
		if err == nil || resp == nil || resp.StatusCode != 401 {
			t.Fatalf("expected 401: %v %v", resp, err)
		}
		resp.Body.Close()
	}
	dev, _, err := dial("Bearer deviceSecret")
	if err != nil {
		t.Fatal(err)
	}
	dev.Close()

	c, _, err := dial("Bearer sharedTok")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	send := func(id int64, method, path string, body []byte) {
		t.Helper()
		meta, _ := json.Marshal(workerRequest{id, method, path})
		if err := c.WriteMessage(websocket.BinaryMessage, append(append(meta, '\n'), body...)); err != nil {
			t.Fatal(err)
		}
	}
	receive := func(id int64, status int) []byte {
		t.Helper()
		c.SetReadDeadline(time.Now().Add(4 * time.Second))
		typ, msg, err := c.ReadMessage()
		if err != nil {
			t.Fatal(err)
		}
		line, body, ok := bytes.Cut(msg, []byte{'\n'})
		var h workerReply
		if typ != websocket.BinaryMessage || !ok || json.Unmarshal(line, &h) != nil || h.ID != id || h.Status != status {
			t.Fatalf("unexpected response %q", line)
		}
		if h.Gzip {
			body, err = MaybeGunzip(body)
			if err != nil {
				t.Fatal(err)
			}
		}
		return body
	}
	send(1, "GET", "/api/v3/sync?since=0&wait=20", nil)
	send(2, "GET", "/api/v3/stats", nil)
	if !json.Valid(receive(2, 200)) {
		t.Fatal("invalid stats")
	}
	send(3, "GET", "/api/public/stats", nil)
	receive(3, 404)
	send(4, "GET", "/api/v3/ws", nil)
	receive(4, 404)
	raw := makeRawBlobF64(912, 0.1)
	gz, err := GzipBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	send(5, "POST", uploadPath("n=912&dtype=f64", raw, true), gz)
	var blob map[string]any
	if err := json.Unmarshal(receive(5, 200), &blob); err != nil {
		t.Fatal(err)
	}
	send(6, "GET", "/api/v3/blobs/"+blob["blob_hash"].(string), nil)
	if !bytes.Equal(raw, receive(6, 200)) {
		t.Fatal("blob changed")
	}
	if err := c.WriteMessage(websocket.BinaryMessage, []byte("bad")); err != nil {
		t.Fatal(err)
	}
	if _, _, err := c.ReadMessage(); !websocket.IsCloseError(err, websocket.CloseProtocolError) {
		t.Fatalf("expected protocol error: %v", err)
	}
}
