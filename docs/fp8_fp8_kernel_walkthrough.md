# FP8 QK + FP8 PV Kernel Walkthrough

This document is a source-reading guide for the experimental FP8 QK + FP8 PV attention path in SageAttention.

The implementation combines Triton preprocessing with a CUDA attention kernel:

- Triton quantizes Q and K to E4M3 and creates the optional smooth-Q correction.
- CUDA preprocesses V to E4M3.
- The CUDA attention kernel performs E4M3 QK, online softmax, and E4M3 PV with FP32 accumulation.

Low-level source names use `sv` for softmax-value multiplication. Here, SV and PV mean the same operation.

## 1. Scope and fixed configuration

Start with one configuration and ignore the other template branches:

| Option | Value |
| --- | --- |
| GPU | SM120 |
| Input/output | BF16 |
| Layout | HND |
| Head dimension | 128 |
| Attention | Non-causal |
| Q/K quantization | Per-thread E4M3 |
| QK computation | E4M3 x E4M3 -> FP32 |
| PV computation | E4M3 x E4M3 -> FP32 |
| PV accumulation | FP32 |
| Default smoothing | K on, Q/V off |

```python
from sageattention import sageattn_qk_fp8_pv_fp8_cuda

output = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v,
    tensor_layout="HND",
    is_causal=False,
    qk_quant_gran="per_thread",
    pv_accum_dtype="fp32",
    smooth_k=True,
    smooth_q=False,
    smooth_v=False,
)
```

This is an explicit experimental API. The generic `sageattn(...)` dispatcher does not select it automatically.

## 2. End-to-end data flow

```text
BF16 Q -- optional smooth-Q centering
       -- Triton grouped quantization --> E4M3 Q + FP32 q_scale

BF16 K -- optional smooth-K centering
       -- Triton grouped quantization --> E4M3 K + FP32 k_scale

smooth-Q only:
q_mean + dequantized K -- Triton dot --> FP32 score bias

BF16 V -- optional smooth-V centering
       -- CUDA transpose/pad/quantize --> E4M3 V + FP32 v_scale

CUDA attention:
E4M3 Q x E4M3 K^T
  -> FP32 score fragments
  -> restore q_scale x k_scale
  -> add optional smooth-Q bias
  -> scale, mask, and online softmax
  -> convert probabilities to E4M3
  -> E4M3 P x E4M3 V with FP32 accumulation
  -> normalize, restore v_scale, add optional v_mean
  -> BF16 output
```

The target remains:

```text
S = Q K^T / sqrt(D)
P = softmax(S)
O = P V
```

## 3. Source map

Read the files in this order:

| Step | File | Important symbol |
| ---: | --- | --- |
| 1 | `sageattention/core.py` | `sageattn_qk_fp8_pv_fp8_cuda` |
| 2 | `sageattention/triton/quant_per_warp_fp8.py` | `per_thread_fp8` |
| 3 | same file | `_quant_query_per_thread_fp8`, `_quant_key_per_thread_fp8` |
| 4 | same file | `q_mean_k_bias` |
| 5 | `sageattention/quant.py` | `per_channel_fp8` |
| 6 | `csrc/fused/fused.cu` | V transpose/mean/scale/quantization |
| 7 | `sageattention/sm89_compile.py` | four FP8 custom ops |
| 8 | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn.cu` | base/smooth-Q launcher |
| 9 | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn.cu` | smooth-V launcher |
| 10 | `csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh` | `qk_int_sv_f8_attn_kernel` |
| 11 | `csrc/qattn/attn_utils.cuh` | QK, bias, softmax, and PV helpers |
| 12 | `csrc/mma.cuh` | E4M3 MMA wrappers |
| 13 | `csrc/qattn/pybind_sm89.cpp` | extension bindings |
| 14 | `setup.py` | sources and SM120 code generation |

The CUDA filenames retain `qk_int` because INT8 and FP8 share templates. FP8 wrappers instantiate `DTypeQK = DataType::kE4M3`; they do not execute INT8 QK.

## 4. Python entry

Start at `sageattn_qk_fp8_pv_fp8_cuda` in `sageattention/core.py`. It:

1. validates device, dtype, layout, head dimension, and options;
2. pads the head dimension to 64 or 128;
3. optionally computes the K mean;
4. calls Triton `per_thread_fp8` for Q/K;
5. creates `q_mean_k_bias` when smooth-Q is enabled;
6. calls `per_channel_fp8` for V;
7. selects one of four CUDA custom ops;
8. slices the padded output;
9. corrects LSE for smooth-K when requested.

Current restrictions:

- `qk_quant_gran` must be `"per_thread"` (encoded as `QuantGranularity::kPerThread`, value `3`).
- `pv_accum_dtype` must be `"fp32"`.
- Q and K use E4M3, not INT8.
- `smooth_k=True` is the default.
- Smooth flags are runtime options, not build options.

## 5. Triton Q/K FP8 quantization

Open `sageattention/triton/quant_per_warp_fp8.py`, then read `per_thread_fp8`, `_quant_query_per_thread_fp8`, and `_quant_key_per_thread_fp8`. The filename is historical; the current FP8-QK high-level path is per-thread.

```text
BLKQ  = 128
WARPQ = 32
BLKK  = 64
WARPK = 64
```

Q has eight strided scale groups per 32-row warp block and four warp blocks per 128-row CTA block. K has four strided scale groups per 64-row block. For HND:

```text
Q:       [B, Hq, Nq, D]
K:       [B, Hk, Nk, D]
q_scale: [B, Hq, ceil(Nq / 128) * 4 * 8]
k_scale: [B, Hk, ceil(Nk / 64) * 4]
```

Each group conceptually performs:

```text
absmax = max(abs(x))
scale  = absmax / 448
x_fp8  = cast_e4m3(x / scale)
x      ~= x_fp8 * scale
```

`448` is the E4M3 maximum finite magnitude used here. Scales remain FP32. This is grouped quantization, not one global Q or K scale.

While reading, locate program-ID mapping, Q/K group sizes, boundary masks, optional mean subtraction, absmax reduction, E4M3 conversion, and scale storage.

## 6. Smooth-K: why no score bias is needed

```text
k_mean = mean(K, sequence_dimension)
Kc     = K - k_mean
Q K^T  = Q Kc^T + Q k_mean^T
```

For one query row, `Q k_mean^T` is constant across every key. Therefore:

```text
softmax(x + c) = softmax(x)
```

The CUDA kernel may use centered K without restoring this term for the output. LSE is different:

```text
logsumexp(x + c) = logsumexp(x) + c
```

So `core.py` restores the omitted row constant only when returning LSE.

## 7. Smooth-Q: why a score bias is required

```text
q_mean = mean(Q, sequence_dimension)
Qc     = Q - q_mean
Q K^T  = Qc K^T + q_mean K^T
```

This correction varies by key and cannot be dropped before softmax. Triton `query_mean` computes `q_mean`; `q_mean_k_bias` computes:

```text
K_dequant     = K_fp8 * k_scale
query_bias    = q_mean @ K_dequant^T
score         = Qc_dequant @ K_dequant^T + query_bias
query_bias shape = [B, Hq, Nk]
```

For GQA, each query head maps to its KV head. The restoration is exact relative to dequantized FP8 K, not original BF16 K.

## 8. V preprocessing and smooth-V

`per_channel_fp8` is declared in `sageattention/quant.py`; the CUDA implementation is in `csrc/fused/fused.cu`.

For HND:

```text
V input:       [B, Hk, Nk, D]
V kernel view: [B, Hk, D, padded_Nk]
v_scale:       [B, Hk, D]
```

Thus V uses per-channel scale, not a global scale.

Without smoothing:

```text
scale = max_n(abs(V[n, d])) / 448
V_fp8 = cast_e4m3(V / scale)
```

With smooth-V:

```text
v_mean = mean_n(V[n, d])
Vc     = V - v_mean
scale  = max_n(abs(Vc[n, d])) / 448
V_fp8  = cast_e4m3(Vc / scale)
```

The epilogue adds the mean back because softmax rows sum to one:

```text
P V = P(Vc + v_mean) = P Vc + v_mean
```

The centered absmax is clamped before division. Constant V would otherwise give a zero scale after centering.

## 9. Four runtime dispatches

| `smooth_q` | `smooth_v` | Custom op |
| --- | --- | --- |
| False | False | `qk_fp8_pv_fp8` |
| True | False | `qk_fp8_pv_fp8_fuse_q_mean` |
| False | True | `qk_fp8_pv_fp8_fuse_v_mean` |
| True | True | `qk_fp8_pv_fp8_fuse_q_mean_fuse_v_mean` |

They are registered in `sageattention/sm89_compile.py` and bound through `csrc/qattn/pybind_sm89.cpp`.

Smooth-K creates no extra CUDA variant: centering occurs in Triton and optional LSE correction occurs in Python.

## 10. CUDA launcher specialization

The base/smooth-Q launcher is:

```text
csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn.cu
```

Smooth-V variants use:

```text
csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn.cu
```

Follow the `DTypeQK` template argument rather than the historical filename. The launcher specializes datatype, head dimension, mask, output dtype, LSE, V-mean fusion, and Q-bias fusion, then validates tensors and launches the shared kernel.

## 11. Main CUDA kernel

Open `qk_int_sv_f8_cuda_sm89.cuh` and find `qk_int_sv_f8_attn_kernel`.

```text
CTA_Q  = 128 query rows
CTA_K  = 64 key rows
WARP_Q = 32 query rows
WARP_K = 64 key rows
```

One CTA:

1. loads an FP8 Q tile and its scales;
2. iterates through K/V tiles;
3. computes FP8 QK into FP32 registers;
4. dequantizes scores and optionally adds smooth-Q bias;
5. applies masks and updates online softmax;
6. converts probability fragments to E4M3;
7. multiplies E4M3 P by E4M3 V;
8. retains the output accumulator in FP32;
9. normalizes, restores V scale, optionally adds V mean, and writes output.

Read this loop once without expanding layout helpers. On the second pass, follow only helpers reached by the E4M3/FP32 branch.

## 12. FP8 QK MMA

The FP8 QK overload in `csrc/qattn/attn_utils.cuh` calls:

```cpp
mma::mma_sync_m16n16k32_row_col_f8f8f32(...)
```

The wrapper in `csrc/mma.cuh` uses:

```text
mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
```

Two m16n8 operations form m16n16. Q and K are E4M3; accumulation is FP32. Real score scaling contains:

```text
q_scale * k_scale * softmax_scale
```

where the usual softmax scale is `1 / sqrt(D)`.

## 13. Smooth-Q correction inside CUDA

Find `add_q_mean_bias` in `csrc/qattn/attn_utils.cuh`. It maps each accumulator register to its logical key index and loads `query_bias[B, Hq, Nk]`.

The correction is applied after scores reach the same real-value scale as the bias, but before masks and online softmax. Track the first K-loop iteration separately: later fragments may already be in dequantized form, which explains differences in scale/bias ordering.

## 14. Masks and online softmax

The full score matrix is never stored. Each row retains:

```text
m_old = running maximum
d_old = running exponential sum
o_old = running weighted-value numerator
```

For each tile:

```text
m_new = max(m_old, m_tile)
alpha = exp(m_old - m_new)
p     = exp(score - m_new)
d_new = alpha * d_old + sum(p)
o_new = alpha * o_old + p @ V
```

Finally `output = o_new / d_new`. Boundary/causal masks are applied before exponentiation. See masking helpers and `update_mdo` in `attn_utils.cuh`.

## 15. FP8 probability and PV MMA

Online-softmax probabilities are converted/rescaled to E4M3 with helpers such as `RS_32_to_8`. Then `compute_fp8_sv` performs:

```text
P_fp8 x V_fp8 -> FP32 output fragments
```

Read it for probability scaling, transposed V loads, MMA initialization/update, and rescaling after an online-softmax maximum change.

Unlike the common INT8+FP8 `fp32+fp16` path, this FP8-only public wrapper currently supports direct FP32 PV accumulation only.

## 16. Epilogue and LSE

The epilogue:

1. divides FP32 output fragments by the softmax denominator;
2. restores per-channel V scale;
3. adds `v_mean` for smooth-V;
4. converts to output dtype and stores valid dimensions.

LSE is derived from the final maximum and denominator. Python then adds the smooth-K constant. Smooth-Q needs no later correction because its key-dependent bias was included before softmax.

## 17. SM89 source versus SM120 code

The implementation is under SM89-named files because it reuses the Ada-organized FP8 path. On SM120, `setup.py` compiles it with an SM120 target such as:

```text
-gencode arch=compute_120a,code=sm_120a
```

Therefore:

```text
source organization: SM89-named shared implementation
compiled target:     SM120 machine code on an SM120 build
```

Compile once after source changes. Smooth flags are selected at runtime and do not require separate builds. The first high-level FP8 call JIT-compiles the per-thread Q/K quantizers; the first smooth-Q call may additionally compile `q_mean_k_bias`. Q mean itself is computed by `torch.mean`. Exclude these first-use costs from steady-state timing.

## 18. Recommended reading passes

First, understand tensor flow by reading `core.py`, `per_thread_fp8`, `per_channel_fp8`, and the dispatch table. Record every tensor's shape, dtype, and scale granularity.

Second, trace the CUDA base path: launcher, main loop, FP8 QK, masks, `update_mdo`, `compute_fp8_sv`, and normalization.

Third, trace smoothing independently:

```text
smooth-K: K mean -> Triton centered quantization -> Python LSE correction
smooth-Q: Q mean -> Triton centered quantization -> Triton bias -> CUDA score add
smooth-V: V mean -> CUDA centered quantization -> CUDA epilogue add
```

Finally enable smooth-Q and smooth-V together and confirm both arguments reach the combined launcher.

## 19. Navigation commands

```bash
rg -n "def sageattn_qk_fp8_pv_fp8_cuda" sageattention/core.py
rg -n "def (per_thread_fp8|_quant_query_per_thread_fp8|_quant_key_per_thread_fp8|q_mean_k_bias)" sageattention/triton/quant_per_warp_fp8.py
rg -n "def per_channel_fp8" sageattention/quant.py
rg -n "qk_fp8_pv_fp8" sageattention/sm89_compile.py csrc/qattn
rg -n "qk_int_sv_f8_attn_kernel" csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh
rg -n "add_q_mean_bias|compute_int_qk|compute_fp8_sv|update_mdo" csrc/qattn/attn_utils.cuh
rg -n "mma_sync_m16n16k32_row_col_f8f8f32" csrc/mma.cuh csrc/qattn
rg -n "compute_120a|sm_120a" setup.py
```

Search by exported symbol and template datatype rather than by filename alone.

## 20. Build, run, and compare

Build instructions, API examples, and benchmark commands are in `docs/qk_fp8_pv_fp8.md`.

```bash
# End-to-end plain/smooth-Q/smooth-V/smooth-QV comparison
python bench/bench_qk_fp8_smooth.py --seq-len 1024 --q-offset 3 --v-offset 3
```

The kernel-focused `bench/bench_qk_fp8_pv_fp8.py` currently mixes per-thread smooth-Q scales with the low-level per-warp granularity value. Consult the limitation in `docs/qk_fp8_pv_fp8.md` before using it; the end-to-end script above matches the current high-level per-thread API.

Report complementary accuracy metrics:

```text
relative L2 = ||output - reference||_2 / ||reference||_2
mean abs    = mean(abs(output - reference))
max abs     = max(abs(output - reference))
```

Relative L2 is a relative error. Mean/max absolute errors expose typical and worst elementwise deviations.

Correctness coverage should include HND/NHD, causal/non-causal, D=64/128, MHA/GQA, smooth-Q and smooth-V off/on, LSE off/on, non-multiple sequence lengths, and constant V.

## 21. Compact mental model

```text
Triton:
  Q/K mean handling + grouped E4M3 quantization
  optional smooth-Q correction tensor

CUDA preprocessing:
  V transpose + per-channel E4M3 quantization + optional V mean

CUDA attention:
  E4M3 QK -> FP32 scores -> optional Q bias -> online softmax
  -> E4M3 probabilities -> E4M3 PV with FP32 accumulation
  -> V scale + optional V mean

Python postprocessing:
  output slicing + optional smooth-K LSE correction
```

The central fact is the split of responsibility: Triton handles Q/K preprocessing, while the compiled CUDA kernel performs the fused attention computation.
