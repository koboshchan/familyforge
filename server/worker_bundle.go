package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

type leaseParent struct {
	index, n int
	hash     string
}

// Match the native worker's first 14 distinct parents, exact before neighbors.
// Remember only hashes, never coordinates. Eviction or a missed reply is safe
// because the worker downloads any missing parent through the usual endpoint.
func (session *workerSession) newParentsLocked(exact, neighbors []EliteCandidate) []leaseParent {
	if session.sentParents == nil || len(session.sentParents) > 256-14 {
		session.sentParents = make(map[string]bool)
	}
	seen := make(map[string]bool)
	var parents []leaseParent
	index := -1
	for _, group := range [][]EliteCandidate{exact, neighbors} {
		for _, e := range group {
			index++
			if len(seen) >= 14 {
				return parents
			}
			if e.N < 1 || e.N > 1000 || e.BlobHash == "" || seen[e.BlobHash] {
				continue
			}
			seen[e.BlobHash] = true
			if !session.sentParents[e.BlobHash] {
				session.sentParents[e.BlobHash] = true
				parents = append(parents, leaseParent{index, e.N, e.BlobHash})
			}
		}
	}
	return parents
}

// A negotiated WebSocket bundle is one JSON line followed by packed little-
// endian coordinates in metadata order. No arbitrary blob IDs are requested.
func (s *State) leaseInputs(job V3Job) []byte {
	const maxInputBytes = 8 << 20
	if job.N < 1 || job.N > 1000 {
		return nil
	}
	if job.Stage == StageSqueezeBroad {
		if job.SeedBlobHash == "" {
			return nil
		}
		raw, err := s.Blobs.readBlob(job.SeedBlobHash)
		if err != nil || len(raw) > maxInputBytes || len(raw)%(job.N*12) != 0 {
			return nil
		}
		return raw
	}
	stride := job.N * 24
	if len(job.InputItems) > maxInputBytes/stride {
		return nil
	}
	pack := make([]byte, 0, len(job.InputItems)*stride)
	for _, it := range job.InputItems {
		raw, err := s.Blobs.readBlob(it.BlobHash)
		if err != nil || len(raw) != stride {
			return nil
		}
		pack = append(pack, raw...)
	}
	return pack
}

// Validate the entire batch before storing anything. The normal report
// handler checks the lease again after the transaction, under the state lock.
func (s *State) readBundledReport(w http.ResponseWriter, r *http.Request, p AuthPrincipal, req *V3ReportRequest) (string, bool) {
	cpu := r.URL.Path == "/api/v3/cpu-report"
	maxReportBytes := 1 << 20
	if cpu {
		maxReportBytes = 8 << 20 // up to 256 FP32 seeds plus certified FP64 results
	}
	defer r.Body.Close()
	body, err := io.ReadAll(io.LimitReader(r.Body, int64(maxReportBytes)+1))
	if err == nil && len(body) <= maxReportBytes {
		body, err = maybeGunzipLimit(body, maxReportBytes)
	}
	line, raw, ok := bytes.Cut(body, []byte{'\n'})
	if err != nil || len(body) > maxReportBytes || !ok || json.Unmarshal(line, req) != nil ||
		req.N < 1 || req.N > 1000 || !req.Complete || len(req.Candidates) > 16 ||
		!validBundleShape(cpu, req, len(raw)) {
		http.Error(w, "invalid report bundle", http.StatusBadRequest)
		return "", false
	}
	req.WorkerID = strings.TrimSpace(req.WorkerID)
	if req.WorkerID == "" {
		req.WorkerID = p.WorkerID
	}
	s.Lock()
	j := s.findLeasedV3JobLocked(req.LeaseID)
	if !matchesBundledReport(j, p, req) {
		s.Unlock()
		http.Error(w, "active matching lease required", http.StatusForbidden)
		return "", false
	}

	jobID := j.ID
	s.Unlock()

	writes := make([]blobWrite, 0, len(req.Candidates)+1)
	if req.Stage == StageFamilySearch {
		seed := raw[:req.SeedCount*req.N*12]
		raw = raw[len(seed):]
		sum := sha256.Sum256(seed)
		if req.SeedBlobHash != hex.EncodeToString(sum[:]) {
			http.Error(w, "invalid seed checksum", http.StatusBadRequest)
			return "", false
		}
		writes = append(writes, blobWrite{hash: req.SeedBlobHash, raw: seed})
	}
	for i := range req.Candidates {
		c := &req.Candidates[i]
		layout := raw[:req.N*24]
		raw = raw[len(layout):]
		sum := sha256.Sum256(layout)
		if c.BlobHash != hex.EncodeToString(sum[:]) || c.CoordsB64 != "" || validateCandidate(req.N, c) != nil {
			http.Error(w, "invalid candidate or checksum", http.StatusBadRequest)
			return "", false
		}
		writes = append(writes, blobWrite{hash: c.BlobHash, raw: layout})
	}
	if err := s.Blobs.putVerified(writes); err != nil {
		http.Error(w, "batch storage failed", http.StatusInternalServerError)
		return "", false
	}
	return jobID, true
}

func matchesBundledReport(j *V3Job, p AuthPrincipal, req *V3ReportRequest) bool {
	return j != nil && j.Status == "leased" && j.LeaseID == req.LeaseID &&
		j.TokenID == p.TokenID && j.N == req.N && j.Stage == req.Stage && j.WorkerID == req.WorkerID
}

// Check counts before multiplying any client-supplied lengths.
func validBundleShape(cpu bool, req *V3ReportRequest, size int) bool {
	layoutBytes := len(req.Candidates) * req.N * 24
	if cpu && req.Stage == StageFamilySearch {
		return req.SeedCount > 0 && req.SeedCount <= 256 && req.SeedBlobHash != "" &&
			size == req.SeedCount*req.N*12+layoutBytes
	}
	if cpu && req.Stage != StageCloseCertify || !cpu && req.Stage != StageSqueezeBroad && req.Stage != StageSqueezeRefine {
		return false
	}
	return req.SeedBlobHash == "" && req.SeedCount == 0 && layoutBytes > 0 && size == layoutBytes
}
