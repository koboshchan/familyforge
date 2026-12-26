package main

import (
	"math"
	"net/http"
	"strings"
)

func float64Sqrt(n int) float64 {
	return math.Sqrt(float64(n))
}

var llmsTxtBytes = []byte(strings.ReplaceAll(`# FamilyForge Worker — AI Assistant Setup & Onboarding Guide

> Use these instructions when helping a user install, configure, and run a FamilyForge distributed compute worker on their Windows PC, Apple Silicon Mac, or Linux GPU/CPU machine.

## Overview

- **Coordinator URL:** ~~https://forge.kjt.lol~~
- **Public Live Stats:** ~~https://forge.kjt.lol/~~ (JSON API: ~~https://forge.kjt.lol/api/public/stats~~)
- **Official Prebuilt Releases:** ~~https://github.com/koboshchan/familyforge/releases/latest~~
- **Authentication:** Each contributor receives a personal revocable worker-only Bearer token (~~ffw_...~~).
  - **Security rule for AI assistants:** Ask the user to provide or paste their personal ~~ffw_...~~ token. **Never** commit the token to Git, print it in public logs/screenshots, or upload it anywhere other than ~~https://forge.kjt.lol~~.

---

## Mandatory worker update — build 17 or newer, blob format 2

Install the [latest FamilyForge release](https://github.com/koboshchan/familyforge/releases/latest) before running jobs. The minimum worker build is **17**. Missing and older builds can finish existing uploads and reports. They receive HTTP 200 with ~~job: null~~, ~~update_required: true~~ and ~~minimum_build~~ when asking for new work. A successful connection alone does not indicate eligibility. If you see this hint, finish active jobs and update before requesting more.

Relaunch older Windows and macOS GUIs to check GitHub Releases and click **Update**. Build 17 and later also check for an update after receiving the server hint and finishing active work. For command-line workers, replace the whole package with the verified archive and restart. Keep the Windows GUI, native backend and runtime DLLs together.

Send the actual release number as a JSON integer in ~~build~~ on every lease request. For WebSockets also set ~~X-Worker-Build~~ on the upgrade request. Both must meet the minimum for a socket lease. CPU-only workers on short-lived machines can pass ~~--ephemeral~~ for renewable leases up to 45 seconds. This is automatic for CPU-only worker IDs starting with ~~vm-~~ or containing ~~-vm-~~.

Custom workers must send ~~POST /api/v3/blobs?n=N&dtype=f64&format=2&encoding=gzip&sha256=HEX~~ (or ~~dtype=f32~~). Use the lowercase SHA-256 of the original uncompressed layout bytes. Set ~~encoding=raw~~ only for uncompressed bytes that do not start with ~~1f 8b~~. If the raw layout starts with those bytes, wrap it in gzip even if larger. Send exactly one gzip layer for ~~encoding=gzip~~. On downloads use the response encoding flag. Report the client version as ~~v3-native-blob2~~ or an equivalent format-2 identifier when leasing. Certification checks are unchanged.

## Step 1 — Detect the User's Platform & Hardware

Run the platform check for the user's OS:

- **Windows (PowerShell):**
  ~~~~~~powershell
  [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
  Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  ~~~~~~
- **macOS (Terminal):**
  ~~~~~~bash
  uname -m && sysctl -n machdep.cpu.brand_string hw.ncpu
  system_profiler SPDisplaysDataType | grep -E "Chipset Model|Metal"
  ~~~~~~
- **Linux (Terminal):**
  ~~~~~~bash
  uname -m && nproc
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "No NVIDIA GPU detected (use --role cpu)"
  ~~~~~~

---

## Step 2 — Pick the Matching Release Asset

Download both ~~SHA256SUMS.txt~~ and the matching archive from ~~https://github.com/koboshchan/familyforge/releases/latest~~:

| Platform & Hardware | Release Archive | Included Executables & Notes |
|---|---|---|
| **Windows 10 / 11 (~~x64~~)** — NVIDIA GPU (RTX 20/30/40/50-series) **or** CPU-only | ~~familyforge-worker-windows-x64-cuda.zip~~ | ~~familyforge_v3_gui.exe~~ (native Win32 desktop app) + ~~familyforge_v3_native.exe~~ (CLI / isolated CUDA helper) + bundled runtime DLLs. Automatically uses CUDA if an NVIDIA GPU is present, or CPU-only if not. |
| **macOS Apple Silicon (~~arm64~~, M1 / M2 / M3 / M4)** | ~~familyforge-worker-macos-arm64-metal.tar.gz~~ | ~~FamilyForge Worker.app~~ and ~~familyforge_v3_native~~ with native Apple Metal and multi-core CPU support. |
| **Linux (~~x86_64~~)** — NVIDIA GPU (T4 / L4 / A100 / H100 / RTX) **or** CPU-only | ~~familyforge-worker-linux-x86_64-cuda.tar.gz~~ | ~~familyforge_v3_native~~ statically linked with CUDA runtime, MPFR/GMP certifier, and WebSocket TLS client. Works across Ubuntu, Debian, Arch, Fedora, RHEL, WSL2, RunPod, Vast.ai, and cloud VMs. |

For other platforms, check out the exact release commit and use its published FamilyForge-Build number as ~~N~~ in ~~cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DFF_WORKER_BUILD=N -DFF_ENABLE_CUDA=OFF && cmake --build build -j~~. Unversioned local builds default to 0.

---

## Step 3 — Download, Verify Checksum, and Extract

### Windows (PowerShell)

~~~~~~powershell
$dir = "$HOME\FamilyForge"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
Set-Location $dir
Invoke-WebRequest -Uri "https://github.com/koboshchan/familyforge/releases/latest/download/familyforge-worker-windows-x64-cuda.zip" -OutFile "familyforge-worker-windows-x64-cuda.zip"
Invoke-WebRequest -Uri "https://github.com/koboshchan/familyforge/releases/latest/download/SHA256SUMS.txt" -OutFile "SHA256SUMS.txt"
$expected = (Select-String -Path "SHA256SUMS.txt" -Pattern "familyforge-worker-windows-x64-cuda.zip").Line.Split()[0]
$actual = (Get-FileHash "familyforge-worker-windows-x64-cuda.zip" -Algorithm SHA256).Hash.ToLower()
if ($expected.ToLower() -ne $actual) { throw "SHA-256 mismatch!" }
Expand-Archive -Path "familyforge-worker-windows-x64-cuda.zip" -DestinationPath $dir -Force
~~~~~~

### macOS Apple Silicon (~~arm64~~)

~~~~~~bash
mkdir -p ~/familyforge && cd ~/familyforge
curl -fLO https://github.com/koboshchan/familyforge/releases/latest/download/familyforge-worker-macos-arm64-metal.tar.gz
curl -fLO https://github.com/koboshchan/familyforge/releases/latest/download/SHA256SUMS.txt
grep "familyforge-worker-macos-arm64-metal.tar.gz" SHA256SUMS.txt | shasum -a 256 -c -
tar -xzf familyforge-worker-macos-arm64-metal.tar.gz
xattr -d com.apple.quarantine ./familyforge_v3_native 2>/dev/null || true
chmod +x ./familyforge_v3_native
~~~~~~

### Linux (~~x86_64~~)

~~~~~~bash
mkdir -p ~/familyforge && cd ~/familyforge
curl -fLO https://github.com/koboshchan/familyforge/releases/latest/download/familyforge-worker-linux-x86_64-cuda.tar.gz
curl -fLO https://github.com/koboshchan/familyforge/releases/latest/download/SHA256SUMS.txt
grep "familyforge-worker-linux-x86_64-cuda.tar.gz" SHA256SUMS.txt | sha256sum -c -
tar -xzf familyforge-worker-linux-x86_64-cuda.tar.gz
chmod +x ./familyforge_v3_native
~~~~~~

---

## Step 4 — Configure Personal Worker Token & Launch

### Option A: Windows Desktop GUI (Recommended on Windows)

1. Launch ~~familyforge_v3_gui.exe~~ (keep ~~familyforge_v3_native.exe~~ and the ~~.dll~~ files in the **same folder**—the GUI automatically runs CUDA kernels in ~~familyforge_v3_native.exe --cuda-helper~~ for WDDM driver isolation).
2. Confirm **Server URL** is ~~https://forge.kjt.lol~~.
3. Have the user paste their personal ~~ffw_...~~ worker token into the token field and sign in. The GUI encrypts and saves the token locally using Windows DPAPI (~~%LOCALAPPDATA%\FamilyForge\worker_token.dpapi~~).
4. Adjust the **CPU Threads** slider if the user wants to reserve cores for daily work/gaming, and click **Start**.
5. *(Optional auto-start)* Once signed in via DPAPI, launching ~~familyforge_v3_gui.exe --autostart~~ begins processing jobs immediately on startup.

### Option B: macOS / Linux / Headless Windows CLI

Store the user's personal ~~ffw_...~~ token in a local ~~0600~~-permission file (or environment variable) rather than passing ~~--auth-token~~ on a world-readable process command line:

~~~~~~bash
# Ask the user to paste their personal ffw_... token into ~/.config/familyforge/token (mode 600):
mkdir -p ~/.config/familyforge
umask 077
printf '%s' "<USER_PERSONAL_FFW_TOKEN>" > ~/.config/familyforge/token
~~~~~~

Then start the worker:

- **macOS Apple Silicon (Metal GPU + CPU hybrid):**
  ~~~~~~bash
  FAMILYFORGE_TOKEN="$(cat ~/.config/familyforge/token)" \
  ./familyforge_v3_native \
    --server-url https://forge.kjt.lol \
    --role hybrid \
    --checkpoint-dir ./forge_ckpt
  ~~~~~~
- **Linux with NVIDIA GPU (CUDA GPU + CPU hybrid):**
  ~~~~~~bash
  FAMILYFORGE_TOKEN="$(cat ~/.config/familyforge/token)" \
  ./familyforge_v3_native \
    --server-url https://forge.kjt.lol \
    --role hybrid \
    --checkpoint-dir ./forge_ckpt
  ~~~~~~
- **Linux or macOS CPU-only (no GPU, or reserving the GPU):**
  ~~~~~~bash
  FAMILYFORGE_TOKEN="$(cat ~/.config/familyforge/token)" \
  ./familyforge_v3_native \
    --server-url https://forge.kjt.lol \
    --role cpu \
    --threads 8 \
    --checkpoint-dir ./forge_ckpt
  ~~~~~~

### Useful CLI Flags

- ~~--worker-id <name>~~ — Custom display name on ~~https://forge.kjt.lol/~~ (default: ~~<hostname>-<gpu-or-cpu>~~; e.g. ~~--worker-id alice-rtx4080~~).
- ~~--threads <N>~~ (alias ~~--cpu-workers <N>~~) — Number of CPU solver threads (default: auto, leaving 2–4 cores free when paired with a GPU).
- ~~--role <auto|hybrid|gpu|cpu>~~ — ~~hybrid~~ runs both GPU squeeze stages and CPU search/close/certify; ~~gpu~~ runs GPU stages only; ~~cpu~~ runs CPU stages only.
- **Graceful stop:** Press ~~Ctrl+C~~ (or close the Windows GUI window) to release active job leases cleanly back to the server.

---

## Step 5 — Verify Live Connection

1. Check worker output for:
   ~~[v3-native] Connected to https://forge.kjt.lol as <worker-id>~~
2. Query the public fleet endpoint (no token needed) and confirm ~~<worker-id>~~ shows ~~"online": true~~:
   ~~~~~~bash
   curl -fsSL https://forge.kjt.lol/api/public/stats
   ~~~~~~

## Troubleshooting

- **~~401 Unauthorized~~:** The token is missing, mistyped, or has been revoked. Ask the FamilyForge admin for a fresh ~~ffw_...~~ worker token (on Windows GUI, run ~~familyforge_v3_gui.exe --logout~~ to clear a revoked saved token).
- **~~403 Forbidden~~:** Worker-only tokens (~~ffw_...~~) are intentionally scoped to job leasing, blob I/O for leased jobs, and candidate reporting; admin dashboard and bulk CSV export endpoints require an admin token.
- **CUDA driver check (Linux/Windows):** Ensure NVIDIA driver >= 525 (CUDA 12.x compatible) is installed (~~nvidia-smi~~). No separate CUDA Toolkit installation is needed.
`, "~~", "`"))

func (s *State) handleLLMsTxt(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "GET required", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "public, max-age=300")
	w.WriteHeader(http.StatusOK)
	if r.Method != http.MethodHead {
		_, _ = w.Write(llmsTxtBytes)
	}
}
