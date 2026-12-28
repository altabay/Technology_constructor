#!/usr/bin/env bash
# =============================================================================
# BitNet track of the independent ZVD-120D benchmark.
#
# Checks Vladimir's "BitNet b1.58 duel" (13.12_zvd_bitnet_158_duel.cpp) on the same model,
# microsoft/bitnet-b1.58-2B-4T, but against Microsoft's official x86 setup and on the whole
# model instead of 90 of its 210 matrices:
#   1. official bitnet.cpp built exactly as its setup_env.py does for x86 (clang, I2_S, TL2 OFF)
#   2. Microsoft's own GGUF (ggml-model-i2_s.gguf): llama-bench and
#      llama-batched-bench with 64 parallel sequences (the "64 agents", end to end)
#   3. all 210 real ternary matrices, ZVD polar kernel vs ggml I2_S / TQ2_0 / TQ1_0,
#      batch 1 (one user), 64 (Vladimir's setting), 512 (prompt), 1 thread and all threads
#   4. the same kernel test on only the 90 MLP matrices (Vladimir's selection)
#
# Run from the root of a Technology_constructor checkout:
#   bash zvd_independent_bench/run_bitnet.sh
#
# Settings (environment variables):
#   THREADS     threads for the multi-thread runs   (default: all cores)
#   BITNET_REF  microsoft/BitNet commit or branch    (default 0b341e5, the one we tested)
#   LAYERS      quick smoke test: use only the first N of 30 layers (default 0 = all)
#   WORK        working directory                    (default ./zvd_bench_work)
# =============================================================================
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZVD_DIR="$(pwd)"
THREADS="${THREADS:-$(nproc)}"
BITNET_REF="${BITNET_REF:-0b341e582afbf9e1011f24744b554c96a3477eb5}"
WORK="${WORK:-$ZVD_DIR/zvd_bench_work}"
LAYERS="${LAYERS:-0}"
RES="$WORK/results_bitnet"
BN="$WORK/BitNet"
BIN="$BN/build/bin"
MODELS="$WORK/models"
GGUF="$MODELS/bitnet-b1.58-2B-4T-gguf/ggml-model-i2_s.gguf"
ST="$MODELS/bitnet-b1.58-2B-4T/model.safetensors"
BANK="$WORK/bitnet_bank.bin"

mkdir -p "$RES" "$MODELS"
log() { printf '\n=== %s | %s\n' "$(date +%H:%M:%S)" "$*"; }

if [ ! -f "$ZVD_DIR/13.12_zvd_120_accelerator.hpp" ]; then
  echo "Run this script from the root of the Technology_constructor repository." >&2
  exit 1
fi

FLAGS="$(grep -m1 '^flags' /proc/cpuinfo || true)"
has() { case " $FLAGS " in *" $1 "*) echo yes ;; *) echo no ;; esac; }
{
  echo "track=bitnet"
  echo "model=microsoft/bitnet-b1.58-2B-4T"
  echo "zvd_commit=$(git -C "$ZVD_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "threads=$THREADS"
  echo "layers=$LAYERS"
  echo "cpu=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
  echo "avx2=$(has avx2) avx512f=$(has avx512f) avx512_vnni=$(has avx512_vnni)"
  echo "date=$(date -u +%Y-%m-%dT%H:%MZ)"
} > "$RES/env.txt"
cat "$RES/env.txt"
if [ "$(has avx512_vnni)" != yes ]; then
  echo "WARNING: this CPU has no AVX-512 VNNI. ZVD's polar kernel only has a scalar fallback here," \
       "so its speed will be far below what it can do. Re-run the job to get a runner with AVX-512." | tee "$RES/WARNING_no_avx512.txt"
fi

# ---------------------------------------------------------------------------
log "1/6 Official Microsoft bitnet.cpp ($BITNET_REF), built like setup_env.py for x86: clang, I2_S, TL2 OFF"
if [ ! -x "$BIN/llama-bench" ]; then
  command -v clang >/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq clang; }
  if [ ! -d "$BN/.git" ]; then
    git clone https://github.com/microsoft/BitNet.git "$BN"
  fi
  git -C "$BN" checkout -q "$BITNET_REF"
  git -C "$BN" submodule update --init --recursive --depth 1 || git -C "$BN" submodule update --init --recursive
  cmake -S "$BN" -B "$BN/build" -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release \
        -DBITNET_X86_TL2=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_SERVER=OFF > "$RES/cmake.log" 2>&1
  cmake --build "$BN/build" -j"$(nproc)" --target llama-bench llama-batched-bench ggml \
        > "$RES/build.log" 2>&1
fi
echo "bitnet_commit=$(git -C "$BN" rev-parse --short HEAD)" >> "$RES/env.txt"
echo "bitnet_llama_commit=$(git -C "$BN/3rdparty/llama.cpp" rev-parse --short HEAD)" >> "$RES/env.txt"

# ---------------------------------------------------------------------------
log "2/6 Download microsoft/bitnet-b1.58-2B-4T (ternary safetensors) and Microsoft's own I2_S GGUF"
python3 -c "import numpy, huggingface_hub" 2>/dev/null || \
  python3 -m pip install -q --disable-pip-version-check numpy huggingface_hub
python3 - "$MODELS" <<'EOF'
import sys, os
from huggingface_hub import hf_hub_download
d = sys.argv[1]
for f in ["config.json", "model.safetensors"]:
    hf_hub_download("microsoft/bitnet-b1.58-2B-4T", f, local_dir=os.path.join(d, "bitnet-b1.58-2B-4T"))
hf_hub_download("microsoft/bitnet-b1.58-2B-4T-gguf", "ggml-model-i2_s.gguf",
                local_dir=os.path.join(d, "bitnet-b1.58-2B-4T-gguf"))
EOF
ls -la "$GGUF" "$ST"

# ---------------------------------------------------------------------------
log "3/6 Extract all 210 ternary matrices from the checkpoint"
[ -f "$BANK" ] || python3 "$BENCH_DIR/bitnet_extract.py" --safetensors "$ST" --out "$BANK" | tee "$RES/extract.json"

# ---------------------------------------------------------------------------
log "4/6 Build the kernel harness against the official BitNet ggml"
GGML_LIBS="$(find "$BN/build" -name 'libggml*.a' | sort | tr '\n' ' ')"
g++ -std=c++20 -O3 -march=native -fopenmp \
    -I "$ZVD_DIR" -I "$BN/3rdparty/llama.cpp/ggml/include" \
    "$BENCH_DIR/zvd_bitnet_vs_ggml.cpp" \
    -Wl,--start-group $GGML_LIBS -Wl,--end-group -lpthread -lm -ldl \
    -o "$WORK/zvd_bitnet_vs_ggml" 2> "$RES/harness_build.log"

KT="1"; [ "$THREADS" -gt 1 ] && KT="1,$THREADS"

# ---------------------------------------------------------------------------
log "5/6 Kernels on all 210 matrices: ZVD vs I2_S / TQ2_0 / TQ1_0 (batch 1, 64, 512)"
"$WORK/zvd_bitnet_vs_ggml" --bank "$BANK" --layers "$LAYERS" --threads "$KT" --batches 1,64,512 \
    --json "$RES/kernels_all210.jsonl" 2>&1 | tee "$RES/kernels_all210.log"

log "5b/6 Kernels on the 90 MLP matrices only (Vladimir's selection), all threads"
"$WORK/zvd_bitnet_vs_ggml" --bank "$BANK" --layers "$LAYERS" --only gate_proj,up_proj,down_proj --threads "$THREADS" \
    --batches 1,64 --formats I2_S --json "$RES/kernels_mlp90.jsonl" 2>&1 | tee "$RES/kernels_mlp90.log"

# ---------------------------------------------------------------------------
log "6/6 End to end with Microsoft's GGUF: llama-bench and 64 parallel sequences"
"$BIN/llama-bench" -m "$GGUF" -p 512 -n 128 -t "$THREADS" -r 3 -o json \
    > "$RES/llama_bench.json" 2> "$RES/llama_bench.log" || echo "llama-bench failed, see $RES/llama_bench.log"
# 64 sequences x (128 prompt + 64 generated) tokens = the "64 agents" through the whole model
"$BIN/llama-batched-bench" -m "$GGUF" -c 16384 -b 2048 -ub 512 -npp 128 -ntg 64 -npl 1,64 -t "$THREADS" \
    > "$RES/batched_bench.log" 2>&1 || echo "llama-batched-bench failed, see $RES/batched_bench.log"

# ---------------------------------------------------------------------------
log "Summary"
python3 "$BENCH_DIR/summarize_bitnet.py" --results "$RES" --out "$RES/RESULTS_BITNET.md"
cat "$RES/RESULTS_BITNET.md"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat "$RES/RESULTS_BITNET.md" >> "$GITHUB_STEP_SUMMARY"; fi
