package main

import (
	"fmt"
	"testing"
	"time"
)

func TestSharedTokenKeepsAllLiveBlobGrants(t *testing.T) {
	s := &State{WorkerTokens: map[string]*WorkerTokenRecord{"shared": {ID: "shared"}}}
	now := time.Unix(1700000000, 0)
	// Several devices lease batches under the same token, exceeding the old 1,024 limit.
	var batches [8][256]string
	for device := range batches {
		hashes := batches[device][:]
		for i := range hashes {
			hashes[i] = fmt.Sprintf("%064x", device*len(hashes)+i)
		}
		s.grantTokenBlobsLocked("shared", now, hashes...)
		now = now.Add(time.Minute)
	}
	for device, hashes := range batches {
		p := AuthPrincipal{Role: RoleWorker, TokenID: "shared", WorkerID: fmt.Sprintf("gpu-%d", device)}
		for _, hash := range hashes {
			if !s.canPrincipalReadBlobLocked(p, hash, now) {
				t.Fatalf("%s lost live grant for %s", p.WorkerID, hash)
			}
		}
	}
}

func TestBlobGrantCleanupAcrossTokens(t *testing.T) {
	s := &State{WorkerTokens: map[string]*WorkerTokenRecord{"shared": {ID: "shared"}}}
	start := time.Unix(1700000000, 0)
	s.grantTokenBlobsLocked("idle", start, "old")
	s.grantTokenBlobsLocked("shared", start, "expired", "renewed")
	s.grantTokenBlobsLocked("shared", start.Add(TokenBlobGrantTTL/2), "renewed")

	now := start.Add(TokenBlobGrantTTL + time.Second)
	s.grantTokenBlobsLocked("shared", now, "new")
	if _, ok := s.tokenBlobGrants["idle"]; ok {
		t.Fatal("empty grant map retained for idle token")
	}
	if _, ok := s.tokenBlobGrants["shared"]["expired"]; ok {
		t.Fatal("expired grant retained without a read")
	}
	p := AuthPrincipal{Role: RoleWorker, TokenID: "shared"}
	for _, hash := range []string{"renewed", "new"} {
		if !s.canPrincipalReadBlobLocked(p, hash, now) {
			t.Fatalf("lost live grant for %s", hash)
		}
	}
	if s.canPrincipalReadBlobLocked(p, "renewed", now.Add(TokenBlobGrantTTL/2)) {
		t.Fatal("read allowed after renewed grant expired")
	}
}
