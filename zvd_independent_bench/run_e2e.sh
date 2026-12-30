#!/usr/bin/env bash
# =============================================================================
# E2E track: checks Vladimir's end-to-end duel 13.12_zvd_e2e_inference.cpp
# (his own 30-layer BitNet b1.58 2B-4T forward pass on ZVD kernels vs Microsoft bitnet.cpp).
#
#   1. Microsoft bitnet.cpp built the way his zvd-e2e-real-duel.yml builds it (gcc, OpenMP,
#      I2_S, TL2 off, his -march flags); the duel and Microsoft's own tools use these same libraries
#   2. his prompt file (ZVDP v2) from his generator; his BoolQ URLs are dead, so BoolQ comes from
#      the same dataset on Hugging Face
#   3. his duel, unchanged, on the same pinned cores and thread count as in his workflow,
#      printing every answer (--show-samples)
#   4. the same duel with one fix (the real I2_S scale), as a diagnostic
#   5. Microsoft bitnet.cpp and Microsoft's model in Hugging Face transformers answer the same prompts
#      the same way (raw question, greedy, 32 tokens); all are graded with a port of his grader and the
#      answers are compared one by one
#   5. Microsoft's speed at batch 1 and at 64 parallel sequences (llama-batched-bench), because his
#      duel compares ZVD at 64 sequences with Microsoft at 1
#
# Run from the root of a Technology_constructor checkout:  bash zvd_independent_bench/run_e2e.sh
# Settings: E2E_THREADS (default 2, as in his workflow), E2E_CHUNKS (64-prompt chunks, default 2,
#           as in his workflow), WORK (default ./zvd_bench_work), BITNET_REF (default 0b341e5),
#           E2E_SEQCAP (only for machines with < 12 GB RAM: lowers his kSeqCap; marked in the results)
# Needs about 12 GB of RAM (his duel allocates a 5 GB KV cache).
# =============================================================================
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZVD_DIR="$(pwd)"
E2E_THREADS="${E2E_THREADS:-2}"
E2E_CHUNKS="${E2E_CHUNKS:-2}"
BITNET_REF="${BITNET_REF:-0b341e582afbf9e1011f24744b554c96a3477eb5}"
E2E_SEQCAP="${E2E_SEQCAP:-}"
WORK="${WORK:-$ZVD_DIR/zvd_bench_work}"
RES="$WORK/results_e2e"
BN="$WORK/BitNet_e2e"
GGUF="$WORK/models/bitnet-b1.58-2B-4T-gguf/ggml-model-i2_s.gguf"
mkdir -p "$RES" "$WORK/models"
log() { printf '\n=== %s | %s\n' "$(date +%H:%M:%S)" "$*"; }

if [ ! -f "$ZVD_DIR/13.12_zvd_e2e_inference.cpp" ]; then
  echo "Run this script from the root of the Technology_constructor repository (with 13.12_zvd_e2e_inference.cpp)." >&2
  exit 1
fi

FLAGS="$(grep -m1 '^flags' /proc/cpuinfo || true)"
has() { case " $FLAGS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
# same ISA choice as his workflow
if has avx512f && has avx512bw && has avx512vl && has avx512_vnni; then ARCH="-march=x86-64-v4 -mavx512vnni"
elif has avx512f && has avx512bw && has avx512vl; then ARCH="-march=x86-64-v4"
else ARCH="-march=x86-64-v3"; fi
# same core choice as his workflow: the first E2E_THREADS physical cores
CORES="$(lscpu -p=CORE,CPU | grep -v '^#' | sort -t, -k1,1n -k2,2n | awk -F, '!seen[$1]++ {print $2}' \
         | head -n "$E2E_THREADS" | paste -sd, -)"
[ -n "$CORES" ] || CORES="0,1"
{
  echo "track=e2e"
  echo "zvd_commit=$(git -C "$ZVD_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "threads=$E2E_THREADS"
  echo "cores=$CORES"
  echo "chunks=$E2E_CHUNKS"
  echo "arch=$ARCH"
  echo "cpu=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
  echo "ram_gb=$(awk '/MemTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)"
  echo "date=$(date -u +%Y-%m-%dT%H:%MZ)"
} > "$RES/env.txt"
cat "$RES/env.txt"

log "1/6 Microsoft bitnet.cpp ($BITNET_REF) built like his workflow (gcc, OpenMP, I2_S, TL2 off, $ARCH)"
if [ ! -f "$BN/build/3rdparty/llama.cpp/src/libllama.a" ] || [ ! -x "$BN/build/bin/llama-completion" ]; then
  [ -d "$BN/.git" ] || git clone https://github.com/microsoft/BitNet.git "$BN"
  git -C "$BN" checkout -q "$BITNET_REF"
  git -C "$BN" submodule update --init --recursive --depth 1 || git -C "$BN" submodule update --init --recursive
  cmake -S "$BN" -B "$BN/build" -DGGML_NATIVE=OFF -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=OFF \
        -DGGML_BITNET_X86_I2_S=ON -DGGML_BITNET_X86_TL2=OFF -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="$ARCH" -DCMAKE_CXX_FLAGS="$ARCH" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_SERVER=OFF > "$RES/cmake.log" 2>&1
  cmake --build "$BN/build" -j"$(nproc)" --target llama llama-completion llama-batched-bench > "$RES/build.log" 2>&1
fi
echo "bitnet_commit=$(git -C "$BN" rev-parse --short HEAD)" >> "$RES/env.txt"

log "2/6 Model and prompts"
python3 -c "import numpy, huggingface_hub, pyarrow" 2>/dev/null || \
  python3 -m pip install -q --disable-pip-version-check numpy huggingface_hub pyarrow
python3 - "$WORK/models" <<'EOF'
import os, sys
from huggingface_hub import hf_hub_download
hf_hub_download("microsoft/bitnet-b1.58-2B-4T-gguf", "ggml-model-i2_s.gguf",
                local_dir=os.path.join(sys.argv[1], "bitnet-b1.58-2B-4T-gguf"))
EOF
python3 "$BENCH_DIR/e2e_prompts.py" --out-dir "$RES"

log "3/6 Build his duel unchanged against these libraries, plus a one-line diagnostic copy"
STATIC_LIBS=$(find "$BN/build" \( -name "libggml*.a" -o -name "libllama.a" \) | sort -u | tr '\n' ' ')
SRC="$ZVD_DIR/13.12_zvd_e2e_inference.cpp"
if [ -n "$E2E_SEQCAP" ]; then   # low-RAM machines only; recorded in env.txt
  python3 "$BENCH_DIR/e2e_scalefix.py" "$SRC" "$WORK/e2e_asis.cpp" --no-scalefix --seqcap "$E2E_SEQCAP"
  SRC="$WORK/e2e_asis.cpp"
  echo "modified_seqcap=$E2E_SEQCAP" >> "$RES/env.txt"
fi
python3 "$BENCH_DIR/e2e_scalefix.py" "$ZVD_DIR/13.12_zvd_e2e_inference.cpp" "$WORK/e2e_scalefix.cpp" \
    ${E2E_SEQCAP:+--seqcap "$E2E_SEQCAP"}
build_duel() {  # his flags, without -Werror (gcc versions differ in warnings)
  g++ -O3 $ARCH -fopenmp -std=c++20 -DGGML_BITNET_X86_I2_S -DZVDP_V2_MAGIC=0x5A564432 \
      -DKV_STRIDE_LOGICAL=640 -DKV_STRIDE_ALIGNED=768 -I"$ZVD_DIR" \
      -isystem "$BN/include" -isystem "$BN/3rdparty/llama.cpp/include" \
      -isystem "$BN/3rdparty/llama.cpp/ggml/include" -isystem "$BN/3rdparty/llama.cpp/ggml/src" \
      "$1" -Wl,--start-group $STATIC_LIBS -Wl,--end-group -lm -ldl -pthread -o "$2"
}
build_duel "$SRC" "$WORK/zvd_e2e_duel" 2> "$RES/duel_build.log"
build_duel "$WORK/e2e_scalefix.cpp" "$WORK/zvd_e2e_duel_scalefix" 2> "$RES/duel_scalefix_build.log"

NREC=$((E2E_CHUNKS * 64))
run_duel() {  # $1 binary, $2 log prefix
  set +e
  OMP_NUM_THREADS="$E2E_THREADS" OMP_PROC_BIND=close OMP_PLACES=cores timeout 7200 \
    taskset -c "$CORES" "$1" --gguf "$GGUF" --prompts "$RES/cognitive_prompts_1024.bin" \
    --gen-tokens 128 --threads "$E2E_THREADS" --max-chunks "$E2E_CHUNKS" --show-samples "$NREC" \
    > "$RES/$2_stdout.log" 2> "$RES/$2_stderr.log"
  echo "$2_exit_code=$?" >> "$RES/env.txt"
  set -e
  grep -v '^\[SAMPLE' "$RES/$2_stdout.log" | tail -12 || true
}

log "4/6 His duel, unchanged: $E2E_CHUNKS x 64 prompts, $E2E_THREADS threads on cores $CORES"
run_duel "$WORK/zvd_e2e_duel" duel_e2e
log "4b/6 The same duel with the real I2_S scale passed to dequantize_row_i2_s (diagnostic)"
run_duel "$WORK/zvd_e2e_duel_scalefix" duel_scalefix

log "5/6 Reference answers from Microsoft's model in Hugging Face transformers, and Microsoft bitnet.cpp answers"
if ! python3 -c "import torch, transformers, accelerate" 2>/dev/null; then
  python3 -m pip install -q --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu \
    || python3 -m pip install -q --disable-pip-version-check torch
  python3 -m pip install -q --disable-pip-version-check "transformers==4.57.6" accelerate
fi
python3 "$BENCH_DIR/e2e_hfref.py" --prompts "$RES/e2e_prompts.json" --n "$NREC" \
  --model-dir "$WORK/models/bitnet-b1.58-2B-4T" --out "$RES/hf_answers.json" || echo "transformers reference failed"
for v in duel_e2e duel_scalefix; do
  python3 "$BENCH_DIR/e2e_eval.py" --prompts "$RES/e2e_prompts.json" --duel-log "$RES/${v}_stdout.log" \
    --completion "$BN/build/bin/llama-completion" --model "$GGUF" --threads "$E2E_THREADS" --cores "$CORES" \
    --ms-cache "$RES/ms_answers.json" --ref "$RES/hf_answers.json" --out "$RES/${v}_answers.jsonl" --metrics-out "$RES/${v}_metrics.json"
done

log "6/6 Microsoft speed at 1 and 64 parallel sequences (64 prompt + 32 generated tokens each)"
OMP_NUM_THREADS="$E2E_THREADS" taskset -c "$CORES" "$BN/build/bin/llama-batched-bench" -m "$GGUF" \
  -c 8192 -b 2048 -ub 512 -npp 64 -ntg 32 -npl 1,64 -t "$E2E_THREADS" > "$RES/batched_bench.log" 2>&1 \
  || echo "llama-batched-bench failed, see batched_bench.log"

python3 "$BENCH_DIR/summarize_e2e.py" --results "$RES" --out "$RES/RESULTS_E2E.md"
cat "$RES/RESULTS_E2E.md"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat "$RES/RESULTS_E2E.md" >> "$GITHUB_STEP_SUMMARY"; fi
