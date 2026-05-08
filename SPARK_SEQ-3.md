# DGX Spark (sm_121) seq-3 — FlashInfer 0.6.11 cu129 cubin verification

This branch (`seq-3`) is a follow-up to `seq-2` — same FlashInfer **v0.6.11**
source — with verification that the prebuilt `flashinfer_jit_cache-0.6.11+cu129`
aarch64 wheel **already contains native `sm_120f` SASS** for the FP4 hot path,
so no source changes to FlashInfer were needed in this iteration either.

## Verification

On the DGX Spark host (sm_121, GB10), inside the seq-3 docker image:

```
$ strings .../flashinfer_jit_cache/jit_cache/fp4_gemm_cutlass_sm120/fp4_gemm_cutlass_sm120.so \
   | grep -E "sm_1[012][0-9][af]" | head
-arch sm_120f -m 64
-arch sm_120f -m 64
...

$ ls .../flashinfer_jit_cache/jit_cache/ | grep -i 120
fp4_gemm_cutlass_sm120
fp4_quantization_120
fp4_quantization_120f       # <- sm_120f variant present
fused_moe_120
gemm_sm120
mxfp8_gemm_cutlass_sm120
```

The SASS is compiled with `-arch sm_120f`, which is the family target that
covers both `sm_120` (RTX 5090 etc.) and `sm_121` (DGX Spark / GB10) and
makes the native FP4 PTX instruction `cvt.rn.satfinite.e2m1x2.f32` available.

## Conclusion

- Upstream v0.6.11 + cu129 aarch64 wheel is sufficient for sm_121.
- No FlashInfer source patch is needed for seq-3 either.
- The performance gap between seq-2 (63 tok/s) and the seq-3 target (≥80 tok/s)
  is **not** in the GEMM tactic selection (kernel side), it is in
  spec-decode + attention backend + cudagraph mode interaction in vLLM.

## Open upstream items

For a clean DGX Spark experience, the remaining upstream work would be:

1. Add cu130 prebuilt aarch64 wheel of `flashinfer_jit_cache` so users do not
   need to side-load `nvidia-cuda-runtime-cu12`.
2. Add `sm_120f` cubin to flashinfer's `trtllm_batched_gemm` and
   `trtllm_gen_fused_moe`. These are currently `sm_100f`-only and that's why
   `vllm --moe-backend flashinfer_trtllm` still crashes on GB10 even when
   vLLM's `is_device_capability_family(100)` gate is relaxed.
3. Add `UNIFORM_BATCH` cudagraph support to FlashInfer's non-trtllm prefill
   wrapper for spec-decode (or document why qo_indptr-driven planning is
   intrinsically incompatible with vLLM's persistent-buffer cudagraph).
