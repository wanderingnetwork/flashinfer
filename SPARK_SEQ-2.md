# DGX Spark (sm_121) seq-2 — FlashInfer baseline

This branch (`seq-2`) is a clean snapshot of FlashInfer **v0.6.11** used by the
`spark-vllm-nvfp4` project's seq-2 iteration to benchmark
RedHatAI Qwen3.6-35B-A3B-NVFP4 inference on the DGX Spark (NVIDIA GB10, sm_121).

## Why this branch exists

In seq-1 we found that the NVIDIA-internal nightly container shipped FlashInfer
0.6.7 whose AOT-compiled NVFP4 grouped GEMM `.so` was built with `code=sm_120(a)`
and failed to initialize the CUTLASS TMA Warp-Specialized BlockScaled kernels on
`sm_121` (GB10), forcing the autotuner to skip the BlockScaled tactics.

Upstream v0.6.11 already contains all the SM12x fixes we wanted:

- PR #2650 — enable `sm_120f` family compilation target (≥ 0.6.8)
- PR #3175 — align `is_sm120f_supported` with SM12x family semantics
- PR #3173 — add `sm_121` to TMEM column fallback map
- PR #3152 — Integrate CUTLASS Small Tile N Blockscaled GEMMs/Grouped GEMMs for SM120 and SM121
- PR #3027 — Trtllm-gen Per-token Nvfp4 MoE (added new SM100 path; SM12x not yet covered at the kernel level)

So **no source patch on FlashInfer was required for seq-2** — we just need the
prebuilt aarch64 `flashinfer_jit_cache-0.6.11+cu129` wheel from the v0.6.11 release.

## Wheels used

```
flashinfer_python-0.6.11-py3-none-any.whl
flashinfer_cubin-0.6.11-py3-none-any.whl
flashinfer_jit_cache-0.6.11+cu129-cp39-abi3-manylinux_2_28_aarch64.whl
```

These are downloaded from
<https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.6.11>.

## Caveat

The cu129 jit-cache wheel was built against CUDA 12.9 (`libcudart.so.12`),
but the `dsv4-official-vllm:local` runtime container is on CUDA 13.2
(`libcudart.so.13`). To make the wheel load, we install
`nvidia-cuda-runtime-cu12` (and friends) **side-by-side** with the existing cu13
runtime; see `forks/flashinfer-patch/seq-2.md` in `spark-vllm-nvfp4` for the
exact `LD_LIBRARY_PATH` ordering.

## TODO for upstream

- A native CUDA 13 build of `flashinfer_jit_cache` with
  `FLASHINFER_CUDA_ARCH_LIST` including `12.0f` would remove the cu12-runtime
  side-load.
- Extend the trtllm batched GEMM and per-token NVFP4 MoE kernels (`sm_100f`)
  with `sm_120f` / `sm_121f` cubins so vLLM's `flashinfer_trtllm` MoE backend
  can be used on GB10.
