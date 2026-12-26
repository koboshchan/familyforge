package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestBuildGateOnlyLimitsNewWork(t *testing.T) {
	s := pipelineState(t)
	mux := s.buildMux()
	enqueueTestClose(s, "first")
	seq := s.WalSeq
	post := func(path string, body []byte) map[string]any {
		t.Helper()
		r := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(body))
		r.Header.Set("Authorization", "Bearer shared")
		r.Header.Set("X-Worker-ID", "legacy")
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, r)
		var v map[string]any
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &v) != nil {
			t.Fatalf("%s: %d %s", path, w.Code, w.Body.String())
		}
		return v
	}
	for _, path := range []string{"/api/v2/lease", "/api/v3/lease"} {
		for _, body := range []string{`{}`, `{"build":0}`, `{"build":16,"version":"v3-native-blob2"}`} {
			v := post(path, []byte(body))
			if job, present := v["job"]; !present || job != nil || v["queue_empty"] != true || v["update_required"] != true || v["minimum_build"] != float64(17) {
				t.Fatalf("gate response %+v", v)
			}
		}
	}
	if s.WalSeq != seq || s.V3Jobs["first"].Status != "pending" || s.pipeline.UpdateRequired != 6 {
		t.Fatal("gate modified queue or WAL")
	}
	got := post("/api/v3/lease", []byte(`{"build":17,"capabilities":{"backend":"cpu"}}`))
	lease, ok := got["lease_id"].(string)
	if !ok || lease == "" {
		t.Fatal("no current-build lease")
	}
	if v := post("/api/v3/lease", []byte(`{}`)); v["update_required"] != true {
		t.Fatal("missing build")
	}
	raw := makeRawBlobF64(700, 0.1)
	gz, err := GzipBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	upload := post(uploadPath("n=700&dtype=f64", raw, true), gz)
	if upload["blob_hash"] == nil {
		t.Fatal("upload blocked")
	}
	report, _ := json.Marshal(V3ReportRequest{WorkerID: "legacy", N: 700, LeaseID: lease, Stage: StageCloseCertify, Complete: true})
	post("/api/v3/report", report)
	if s.V3Jobs["first"].Status != "completed" {
		t.Fatal("in-flight report blocked")
	}
}
