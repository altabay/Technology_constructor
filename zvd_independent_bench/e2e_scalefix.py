#!/usr/bin/env python3
"""Diagnostic copy of 13.12_zvd_e2e_inference.cpp with ONE change, used only for the second run of
the e2e track: the I2_S weights are dequantized with their real per-tensor scale.

Why: the duel calls traits->to_float(data, out, n) through ggml's 3-argument to_float pointer, but in
Microsoft's ggml that pointer is dequantize_row_i2_s(x, y, n, i2_scale), which takes a FOURTH argument,
the tensor's scale. The scale is therefore whatever happens to be in the register (undefined
behaviour): every weight is multiplied by a random number, which can be 0, negative or NaN.
Optionally (--seqcap N) also lowers kSeqCap for machines with less than 12 GB of RAM.

Usage: e2e_scalefix.py SRC DST [--seqcap N] [--no-scalefix]
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
s = open(src).read()
if "--no-scalefix" not in args:
    old = "    traits->to_float(t->data, f32.data(), static_cast<int64_t>(total_elems));"
    if old not in s:
        sys.exit("pattern for the to_float call not found; the duel changed")
    s = s.replace(old, """    {   // [independent bench] pass the tensor's real I2_S scale as dequantize_row_i2_s's 4th argument
        float i2_scale = 0.0f;
        std::memcpy(&i2_scale, static_cast<const uint8_t*>(t->data) + total_elems / 4, sizeof(float));
        dequantize_row_i2_s(static_cast<const uint8_t*>(t->data), f32.data(),
                            static_cast<int64_t>(total_elems), i2_scale);
    }""")
    s = s.replace("namespace zvd_e2e {", 'extern "C" void dequantize_row_i2_s(const uint8_t * x, float * y, '
                  'int64_t n, const float i2_scale);\nnamespace zvd_e2e {', 1)
if "--seqcap" in args:
    n = args[args.index("--seqcap") + 1]
    old = "constexpr uint32_t kSeqCap = 512u;"
    if old not in s:
        sys.exit("pattern for kSeqCap not found")
    s = s.replace(old, f"constexpr uint32_t kSeqCap = {int(n)}u;")
open(dst, "w").write(s)
