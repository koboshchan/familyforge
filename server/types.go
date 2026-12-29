package main

import (
	"sync"
	"time"
)

const (
	MaxElitesPerN          = 12
	MaxV2BodyBytes         = 32 * 1024 * 1024 // 32 MB for batch seed packs & float64 payloads
	MaxBlobBytes           = 32 * 1024 * 1024
	DefaultLeaseTTL        = 900 // 15 minutes
	EventRingSize          = 4096
	DefaultRefineMaxBatch  = 192
	DefaultRefineMinBatch  = 24
	DefaultRefineMaxWaitS  = 8.0
	BackpressureMaxRefine  = 2048
	BackpressureMaxClose   = 192
	DefaultPoolGap         = 96
	MaxPendingClosePerN    = 12
	MaxBasinsPerN          = 1024
	ThroughputWindowSec    = 30.0
	HighFP64ThresholdTFLOP = 2.5 // A100 (9.7), V100 (7.8), H100 (34) vs L4/T4/4070S (<0.6)
	OnlineWindowSec        = 420 // > v2 225s heartbeat interval (900s TTL / 4) so active Colab v2 workers stay online
)

// Stage identifiers for the 4-stage heterogeneous solver pipeline.
const (
	StageFamilySearch  = "family_search"
	StageSqueezeBroad  = "squeeze_broad"
	StageSqueezeRefine = "squeeze_refine"
	StageCloseCertify  = "close_certify"
)

// Basin lifecycle states in the global (n, graph_hash) deduplication registry.
const (
	BasinRaw       = "raw"
	BasinRefining  = "refining"
	BasinRefined   = "refined"
	BasinClosing   = "closing"
	BasinClosed    = "closed"
	BasinCertified = "certified"
)

// ---------------------------------------------------------------------------
// Legacy v1 FamilyForge types (100% backwards-compatible)
// ---------------------------------------------------------------------------

type Entry struct {
	Device string
	N      int
	L      float64
	Genome string
	Time   string
}

// ---------------------------------------------------------------------------
// v2 Multi-Client GPU/CPU Coordination types (100% backwards-compatible)
// ---------------------------------------------------------------------------

type Job struct {
	ID                string    `json:"id"`
	N                 int       `json:"n"`
	Family            string    `json:"family"`
	BatchSize         int       `json:"batch_size"`
	Seed              int64     `json:"seed"`
	Priority          float64   `json:"priority"`
	MainL             float64   `json:"main_L"`
	Status            string    `json:"status"` // pending, leased, completed
	LeaseID           string    `json:"lease_id,omitempty"`
	WorkerID          string    `json:"worker_id,omitempty"`
	LeasedAt          time.Time `json:"leased_at,omitempty"`
	ExpiresAt         time.Time `json:"expires_at,omitempty"`
	CompletedAt       time.Time `json:"completed_at,omitempty"`
	RequeueCount      int       `json:"requeue_count"`
	LastExpiredWorker string    `json:"last_expired_worker,omitempty"`
}

type EliteCandidate struct {
	N                int     `json:"n"`
	L                float64 `json:"L"`
	RawL             float64 `json:"raw_L"`
	MinGap           float64 `json:"min_gap"`
	Family           string  `json:"family"`
	Genome           string  `json:"genome"`
	GraphHash        string  `json:"graph_hash"`
	BlobHash         string  `json:"blob_hash,omitempty"`
	Stage            string  `json:"stage,omitempty"`
	Closed           bool    `json:"closed,omitempty"`
	CoordsB64        string  `json:"coords_b64,omitempty"`
	WorkerID         string  `json:"worker_id"`
	UpdatedAt        string  `json:"updated_at"`
	CertifiedLiteral string  `json:"certified_literal,omitempty"`
	CertifiedPandas  string  `json:"certified_pandas,omitempty"`
	BeatsMain        bool    `json:"beats_main"`
	DeltaMM          float64 `json:"delta_mm"`
	CSVText          string  `json:"csv_text,omitempty"`
}

type OperatorStats struct {
	Family         string  `json:"family"`
	JobsCompleted  int     `json:"jobs_completed"`
	TotalAttempts  int64   `json:"total_attempts"`
	TotalStage2    int64   `json:"total_stage2"`
	TotalCPUClosed int64   `json:"total_cpu_closed"`
	TotalFeasible  int64   `json:"total_feasible"`
	TotalWallSec   float64 `json:"total_wall_sec"`
	CertifiedWins  int     `json:"certified_wins"`
	BestDeltaMM    float64 `json:"best_delta_mm"`
	MeanThroughput float64 `json:"mean_throughput"`
}

type WorkerCapabilities struct {
	Ephemeral      bool           `json:"ephemeral,omitempty"`
	SplitPool      bool           `json:"split_pool,omitempty"`
	Roles          []string       `json:"roles,omitempty"`
	Backend        string         `json:"backend,omitempty"` // cuda | mps | cpu
	DeviceName     string         `json:"device_name,omitempty"`
	VRAMGB         float64        `json:"vram_gb,omitempty"`
	FP64TFLOPS     float64        `json:"fp64_tflops,omitempty"`
	FP32TFLOPS     float64        `json:"fp32_tflops,omitempty"`
	SupportsFP64   bool           `json:"supports_fp64"`
	CPUCores       int            `json:"cpu_cores,omitempty"`
	MinN           int            `json:"min_n,omitempty"`
	MaxN           int            `json:"max_n,omitempty"`
	PreferredBatch map[string]int `json:"preferred_batch,omitempty"`
}

type LayoutSample struct {
	At           time.Time
	TotalLayouts int64
}

type WorkerInfo struct {
	allowAutoWave  bool // most recent GPU lease request, for live readiness
	session        *workerSession
	Build          int                 `json:"build,omitempty"`
	WorkerID       string              `json:"worker_id"`
	DeviceType     string              `json:"device_type"`
	LastSeen       time.Time           `json:"last_seen"`
	JobsLeased     int                 `json:"jobs_leased"`
	JobsCompleted  int                 `json:"jobs_completed"`
	TotalLayouts   int64               `json:"total_layouts"`
	Version        string              `json:"version,omitempty"`
	ActiveStage    string              `json:"active_stage,omitempty"`
	ActiveN        int                 `json:"active_n,omitempty"`
	LastThroughput float64             `json:"last_throughput,omitempty"`
	Capabilities   *WorkerCapabilities `json:"capabilities,omitempty"`
	GpuBroadStreak int                 `json:"gpu_broad_streak,omitempty"`
	LayoutWindow   []LayoutSample      `json:"-"`
}

type V2Store struct {
	Jobs          map[string]*Job           `json:"jobs"`
	JobOrder      []string                  `json:"job_order"`
	Elites        map[int][]EliteCandidate  `json:"elites"`
	CertifiedWins map[int]EliteCandidate    `json:"certified_wins"`
	OpStats       map[string]*OperatorStats `json:"op_stats"`
	Workers       map[string]*WorkerInfo    `json:"workers"`
	TotalRequeues int                       `json:"total_requeues"`
}

// ---------------------------------------------------------------------------
// v3 Heterogeneous Staged Pipeline, Basin Dedup & Bandit types
// ---------------------------------------------------------------------------

type CandidateItem struct {
	BlobHash  string  `json:"blob_hash"`
	GraphHash string  `json:"graph_hash"`
	Family    string  `json:"family"`
	Genome    string  `json:"genome,omitempty"`
	L         float64 `json:"L"`
	RawL      float64 `json:"raw_L"`
	MinGap    float64 `json:"min_gap"`
	Enqueued  int64   `json:"enqueued_unix,omitempty"`
}

type V3Job struct {
	Offline           *offlineOwner `json:"offline_owner,omitempty"`
	session           *workerSession
	ShortLease        bool            `json:"short_lease,omitempty"`
	ID                string          `json:"id"`
	Stage             string          `json:"stage"`
	N                 int             `json:"n"`
	Family            string          `json:"family"`
	Seed              int64           `json:"seed"`
	BatchSize         int             `json:"batch_size"` // 0 = worker auto-size
	Priority          float64         `json:"priority"`
	MainL             float64         `json:"main_L"`
	SeedBlobHash      string          `json:"seed_blob_hash,omitempty"`
	SeedCount         int             `json:"seed_count,omitempty"`
	InputItems        []CandidateItem `json:"input_items,omitempty"`
	ParentV2ID        string          `json:"parent_v2_id,omitempty"`
	TokenID           string          `json:"token_id,omitempty"`
	CreatedAt         time.Time       `json:"created_at"`
	Status            string          `json:"status"` // pending, leased, completed
	LeaseID           string          `json:"lease_id,omitempty"`
	WorkerID          string          `json:"worker_id,omitempty"`
	LeasedAt          time.Time       `json:"leased_at,omitempty"`
	ExpiresAt         time.Time       `json:"expires_at,omitempty"`
	CompletedAt       time.Time       `json:"completed_at,omitempty"`
	RequeueCount      int             `json:"requeue_count"`
	LastExpiredWorker string          `json:"last_expired_worker,omitempty"`
}

type BasinRecord struct {
	GraphHash string    `json:"graph_hash"`
	Status    string    `json:"status"`
	BestL     float64   `json:"best_L"`
	BlobHash  string    `json:"blob_hash,omitempty"`
	Family    string    `json:"family,omitempty"`
	WorkerID  string    `json:"worker_id,omitempty"`
	Hits      int       `json:"hits"`
	UpdatedAt time.Time `json:"updated_at"`
}

type TargetMeta struct {
	N             int      `json:"n"`
	MainL         float64  `json:"main_L"`
	Tier          string   `json:"tier"`
	BasePriority  float64  `json:"base_priority"`
	Families      []string `json:"families"`
	WaveCursor    int      `json:"wave_cursor"`
	CompletedJobs int      `json:"completed_jobs"`
}

type BanditArm struct {
	Key           string  `json:"key"` // "<tier>:<family>"
	Tier          string  `json:"tier"`
	Family        string  `json:"family"`
	Pulls         int     `json:"pulls"`
	WallSec       float64 `json:"wall_sec"`
	RewardSum     float64 `json:"reward_sum"`
	BestGapToMain float64 `json:"best_gap_to_main"` // L - main_L (negative = win!)
	UniqueBasins  int     `json:"unique_basins"`
	FeasibleCount int64   `json:"feasible_count"`
	Wins          int     `json:"wins"`
}

type DedupStats struct {
	TotalBasins       int64 `json:"total_basins"`
	ClosedBasins      int64 `json:"closed_basins"`
	SkippedRefineDups int64 `json:"skipped_refine_dups"`
	SkippedCloseDups  int64 `json:"skipped_close_dups"`
	CanceledLeases    int64 `json:"canceled_leases"`
}

type V3MetaSnapshot struct {
	WalSeq            int64                           `json:"wal_seq"`
	V2                V2Store                         `json:"v2"`
	V3Jobs            map[string]*V3Job               `json:"v3_jobs"`
	V3JobOrder        []string                        `json:"v3_job_order"`
	RefineBuffer      map[int][]CandidateItem         `json:"refine_buffer"`
	Basins            map[int]map[string]*BasinRecord `json:"basins"`
	BestL             map[int]float64                 `json:"best_L"`
	Targets           map[int]*TargetMeta             `json:"targets"`
	Bandit            map[string]*BanditArm           `json:"bandit"`
	Dedup             DedupStats                      `json:"dedup"`
	AutoWave          bool                            `json:"auto_wave"`
	NextAutoSeed      int64                           `json:"next_auto_seed"`
	BaselineSHA       string                          `json:"baseline_sha,omitempty"`
	BaselineScore     float64                         `json:"baseline_score,omitempty"`
	BaselineUpdatedAt string                          `json:"baseline_updated_at,omitempty"`
	BaselineMainL     map[int]float64                 `json:"baseline_main_L,omitempty"`
	BaselineBlobs     map[int]string                  `json:"baseline_blobs,omitempty"`
	WorkerTokens      map[string]*WorkerTokenRecord   `json:"worker_tokens,omitempty"`
}

type SyncEvent struct {
	Seq       int64          `json:"seq"`
	Kind      string         `json:"kind"`
	N         int            `json:"n,omitempty"`
	Timestamp string         `json:"ts"`
	Data      map[string]any `json:"data,omitempty"`
}

type State struct {
	closedSnapshots map[int][]string
	snapshotMu      sync.Mutex   // serialize snapshot rotation and GC durable-root capture
	gcMarkMu        sync.RWMutex // validation-to-reference transactions versus GC mark
	gcRunMu         sync.Mutex
	stopGC          chan struct{}
	gcDone          chan struct{}
	gcGrace         time.Duration

	sync.Mutex
	Hall          map[int][]Entry
	Tokens        map[string]string // token -> device name
	SharedToken   string            // optional shared token for Colab/desktop/Mac pools
	Exchanges     int
	Path          string
	V2Path        string
	DataDir       string
	DefaultTTLSec int
	PoolGap       int
	waiters       []*closeWaiter
	reserved      map[string]*closeWaiter
	pipeline      pipelineStats
	waves         waveReserve
	V2            V2Store

	// v3 Unified Extensions
	V3Jobs       map[string]*V3Job
	V3JobOrder   []string
	RefineBuffer map[int][]CandidateItem
	Basins       map[int]map[string]*BasinRecord
	BestL        map[int]float64
	Targets      map[int]*TargetMeta
	Bandit       map[string]*BanditArm
	Dedup        DedupStats
	AutoWave     bool
	NextAutoSeed int64

	BaselineSHA       string
	BaselineScore     float64
	BaselineUpdatedAt string
	BaselineMainL     map[int]float64
	BaselineBlobs     map[int]string
	baselineMtime     time.Time

	WorkerTokens    map[string]*WorkerTokenRecord
	blobUploads     map[string]int64 // successful uploads since server start (admin stats only)
	tokenBlobGrants map[string]map[string]time.Time
	nextGrantSweep  time.Time
	wsMu            sync.Mutex
	wsNextID        uint64
	wsConns         map[string]map[uint64]func()

	Blobs  *BlobStore
	Events *EventBus
	WalSeq int64
	walOps int

	stopFlusher  chan struct{}
	flusherDone  chan struct{}
	stopBaseline chan struct{}
	baselineDone chan struct{}

	StartedAt time.Time
	Now       func() time.Time // injectable clock for deterministic tests
}
