# FP8 QK / FP8 PV Attention Kernel

## Status

`qk_fp8_pv_fp8` is an experimental low-level CUDA operator for SM89 and newer GPUs. It performs E4M3 QK matrix multiplication, online softmax, and E4M3 PV matrix multiplication with FP32 accumulation.

The generic `sageattn` dispatcher does not select this experimental path automatically. Use `sageattn_qk_fp8_pv_fp8_cuda` for automatic Triton Q/K quantization, or call the low-level operator with pre-quantized tensors.

## Quick start

For an RTX 50-series GPU, first verify the device and compute capability:

```bash
python - <<'PY'
import torch
print("GPU:", torch.cuda.get_device_name())
print("compute capability:", torch.cuda.get_device_capability())
print("PyTorch CUDA:", torch.version.cuda)
PY
```

A compute capability of `(12, 0)` is SM120. Build the extension, then call the explicit FP8 API; the generic `sageattn(...)` dispatcher does not select it automatically.

> **Build first, choose smooth options at runtime.** `smooth_q`, `smooth_k`, and `smooth_v` are Python function arguments, not build flags. Do not configure them before compilation. One compiled extension supports every smooth combination.

## Build

Requirements are PyTorch with Triton, a supported NVIDIA GPU, and CUDA Toolkit 12.4+ for SM89 or CUDA Toolkit 12.8+ for SM120. RTX 5070-series Blackwell devices with compute capability 12.0 are built as `sm_120a`; use the verification command above rather than relying only on the product name.

From the repository root, use the same Python environment in which PyTorch is installed:

```bash
cd /path/to/SageAttention
python setup.py build_ext --inplace
```

For SM120, the recommended explicit command is:

```bash
TORCH_CUDA_ARCH_LIST=12.0 python setup.py build_ext --inplace
```

If `TORCH_CUDA_ARCH_LIST` is omitted, `setup.py` detects visible GPUs. Setting it explicitly is preferable when building for a known deployment target or when multiple GPU generations are visible.

If CUDA headers installed in the Python environment are not discovered, add their include directory. The development environment used:

```bash
CPATH=/venv/main/lib/python3.12/site-packages/nvidia/cu13/include \
TORCH_CUDA_ARCH_LIST=12.0 \
python setup.py build_ext --inplace
```

`CPATH` is environment-dependent and should be omitted when headers are already discoverable. A successful SM120 build reports `Target compute capabilities: {'12.0'}` and `arch=compute_120a,code=sm_120a`.

Verify the build and exported API:

```bash
python -c "import torch; from sageattention import sageattn_qk_fp8_pv_fp8_cuda; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
```

After changing any file under `csrc/`, rebuild with the same command. After changing only Python or Markdown files, a CUDA rebuild is not required. The first call with `smooth_q=True` also triggers Triton JIT compilation; this is separate from `setup.py build_ext`.

The required order is:

1. Compile the CUDA extension once.
2. Import `sageattn_qk_fp8_pv_fp8_cuda`.
3. Select smooth options in each function call.

For example, no rebuild is needed between these calls:

```python
baseline = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, smooth_q=False, smooth_k=True, smooth_v=False,
)

smooth_q_output = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, smooth_q=True, smooth_k=True, smooth_v=False,
)

smooth_qv_output = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, smooth_q=True, smooth_k=True, smooth_v=True,
)
```

Changing smooth values does not rebuild CUDA. On the first `smooth_q=True` call, Triton automatically JIT-compiles the Q-mean and correction kernels; later calls reuse the Triton cache. This runtime JIT step is not the same as rebuilding the CUDA extension.

Common build failures:

- `No target compute capabilities`: set `TORCH_CUDA_ARCH_LIST=12.0`.
- CUDA headers not found: set the environment-specific `CPATH` shown above.
- SM120 rejected by NVCC: use CUDA Toolkit 12.8 or newer.
- Import resolves to an installed package instead of this checkout: run commands from the repository root or install this checkout in the active environment.

## Supported configurations

- CUDA compute capability: SM89+
- High-level API input Q, K, V dtype: `torch.float16` or `torch.bfloat16`
- Low-level operator Q, K, V dtype: `torch.float8_e4m3fn`
- Output dtype: `torch.float16` or `torch.bfloat16`
- Head dimension: 64 or 128
- Tensor layouts: NHD and HND
- Attention modes: non-causal and causal
- Optional log-sum-exp output
- QK quantization granularity: per-warp or per-thread

## Tensor layouts

Q and K use the regular attention layout:

| Layout | Q shape | K shape |
| --- | --- | --- |
| NHD | `[batch, qo_len, qo_heads, head_dim]` | `[batch, kv_len, kv_heads, head_dim]` |
| HND | `[batch, qo_heads, qo_len, head_dim]` | `[batch, kv_heads, kv_len, head_dim]` |

V must be transposed and padded using `per_channel_fp8`:

| Layout | Quantized V shape |
| --- | --- |
| NHD | `[batch, head_dim, kv_heads, padded_kv_len]` |
| HND | `[batch, kv_heads, head_dim, padded_kv_len]` |

`padded_kv_len` is `kv_len` rounded up to a multiple of 64.

## Scale layouts

All scales use FP32.

For per-warp quantization (`qk_quant_gran=2`):

- Q uses one scale per 32 query tokens.
- K uses one scale per 64 key tokens.
- `query_scale`: `[batch, qo_heads, ceil(qo_len / 128) * 4]`
- `key_scale`: `[batch, kv_heads, ceil(kv_len / 64)]`
- `value_scale`: `[batch, kv_heads, head_dim]`

For per-thread quantization (`qk_quant_gran=3`):

- `query_scale`: `[batch, qo_heads, ceil(qo_len / 128) * 4 * 8]`
- `key_scale`: `[batch, kv_heads, ceil(kv_len / 64) * 4]`
- `value_scale`: `[batch, kv_heads, head_dim]`

The dequantization convention is `original = quantized * scale`. E4M3 quantization therefore commonly uses `scale = absmax / 448`.

## High-level interface

The recommended interface accepts ordinary FP16 or BF16 tensors and invokes Triton Q/K quantization plus the CUDA attention kernel internally:

```python
sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v,
    tensor_layout="HND",
    is_causal=False,
    qk_quant_gran="per_warp",
    sm_scale=None,
    pv_accum_dtype="fp32",
    smooth_k=True,
    smooth_q=False,
    smooth_v=False,
    return_lse=False,
)
```

```python
import torch
from sageattention import sageattn_qk_fp8_pv_fp8_cuda

q = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)

out = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v,
    tensor_layout="HND",
    qk_quant_gran="per_warp",
    pv_accum_dtype="fp32",
    smooth_q=True,
    smooth_k=True,
    smooth_v=True,
)

print(out.shape, out.dtype)
```

Q is quantized per 32 rows and K per 64 rows by Triton. `smooth_q=True` subtracts the per-head sequence mean from Q and generates a `[batch, q_heads, kv_len]` Triton correction vector. The CUDA kernel adds `q_mean @ dequant(K).T` to the QK logits before masking and softmax, preserving the quantized-K attention expression. `smooth_k=True` fuses K mean subtraction into that Triton kernel. V continues to use the existing per-channel CUDA FP8 quantizer; `smooth_v=True` subtracts the V mean during quantization and restores it in the attention CUDA kernel. The initial high-level implementation supports only `qk_quant_gran="per_warp"` and `pv_accum_dtype="fp32"`.

Use `tensor_layout="NHD"` for `[batch, sequence, heads, head_dim]`, `is_causal=True` for causal self-attention, and `return_lse=True` to return `(output, lse)`. The generic `sageattn(...)` dispatcher does not select this experimental path automatically.

`smooth_q` can be combined independently with `smooth_k` and `smooth_v`. It uses additional FP32 workspace of `batch * q_heads * kv_len` elements and adds one Triton correction kernel plus correction-vector reads in the CUDA attention kernel. It does not allocate an `Nq * Nk` matrix.

### Smooth options

| Option | Default | Operation | Correction point | Recommended use |
| :--- | :---: | :--- | :--- | :--- |
| `smooth_q` | `False` | Subtract per-head Q sequence mean before FP8 quantization | Add `q_mean @ dequant(K).T` to logits before mask and softmax | Enable when Q has a significant channel-wise offset |
| `smooth_k` | `True` | Subtract per-head K sequence mean before FP8 quantization | Output needs no correction because softmax is unchanged; returned LSE is corrected | Generally keep enabled |
| `smooth_v` | `False` | Subtract per-channel V sequence mean before FP8 quantization | Add `v_mean` to the attention output after V scale restoration | Enable when V has a significant channel-wise offset |

Common configurations:

```python
# Recommended baseline
out = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, smooth_q=False, smooth_k=True, smooth_v=False,
    pv_accum_dtype="fp32",
)

# Q has a large offset
out = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, smooth_q=True, smooth_k=True, smooth_v=False,
    pv_accum_dtype="fp32",
)

# V has a large offset
out = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, smooth_q=False, smooth_k=True, smooth_v=True,
    pv_accum_dtype="fp32",
)

# Both Q and V have large offsets
out = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, smooth_q=True, smooth_k=True, smooth_v=True,
    pv_accum_dtype="fp32",
)
```

All four combinations use `qk_quant_gran="per_warp"`; the current high-level FP8 path rejects other granularities and accumulation modes. `smooth_q` and `smooth_v` are data-dependent accuracy options, so enabling both is not automatically more accurate for zero-centered inputs.

## Operator interface

The registered custom operator is:

`sageattention.sm89_compile.qk_fp8_pv_fp8`

It accepts:

```python
qk_fp8_pv_fp8(
    query, key, value, output,
    query_scale, key_scale, value_scale,
    tensor_layout, is_causal, qk_quant_gran,
    sm_scale, return_lse,
)
```

Integer options:

- `tensor_layout=0`: NHD
- `tensor_layout=1`: HND
- `is_causal=0/1`
- `qk_quant_gran=2`: per-warp
- `qk_quant_gran=3`: per-thread
- `return_lse=0/1`

The operator writes attention output into `output` and returns an empty tensor unless `return_lse=1`.

## Correctness test against BF16 SDPA

This smoke test covers Triton FP8 Q/K quantization, `smooth_q`, `smooth_k`, `smooth_v`, and the CUDA kernel:

```bash
python - <<'PY'
import torch
import torch.nn.functional as F
from sageattention import sageattn_qk_fp8_pv_fp8_cuda

torch.manual_seed(1234)
q = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
reference = F.scaled_dot_product_attention(q, k, v)
output = sageattn_qk_fp8_pv_fp8_cuda(
    q, k, v, tensor_layout="HND", pv_accum_dtype="fp32",
    smooth_q=True, smooth_k=True, smooth_v=True,
)
relative_l2 = (output.float() - reference.float()).norm() / reference.float().norm()
print(f"relative L2: {relative_l2.item():.6%}")
assert torch.isfinite(output).all()
assert relative_l2 < 0.10
PY
```

The 10% assertion is a broad smoke-test threshold, not an accuracy guarantee; error varies with input distribution and shape.

To test smooth-Q on a distribution where it is useful, add a channel bias to Q and compare both modes:

```python
q = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16) + 3
plain = sageattn_qk_fp8_pv_fp8_cuda(q, k, v, smooth_q=False)
smoothed = sageattn_qk_fp8_pv_fp8_cuda(q, k, v, smooth_q=True)
```

On tested D64 biased-Q inputs (`Q = random + 3`), smooth-Q reduced relative L2 from approximately 7.9--9.4% to 5.8--7.2%. On D128 causal GQA with smooth-Q, smooth-K, and smooth-V, relative L2 was approximately 2.08%; HND and NHD results matched.

## End-to-end smooth comparison

Use the dedicated script to compare all runtime smooth configurations through the high-level API:

```bash
# Zero-centered Q and V
python bench/bench_qk_fp8_smooth.py --seq-len 1024 2048 4096

# Q and V with channel-wise offsets, where smoothing is expected to help
python bench/bench_qk_fp8_smooth.py \
    --seq-len 1024 2048 4096 \
    --q-offset 3 \
    --v-offset 3

# Causal comparison
python bench/bench_qk_fp8_smooth.py \
    --seq-len 1024 2048 \
    --causal \
    --q-offset 3 \
    --v-offset 3
```

The script compares four paths:

- `fp8`: `smooth_q=False`, `smooth_k=True`, `smooth_v=False`
- `fp8_smooth_q`: `smooth_q=True`, `smooth_k=True`, `smooth_v=False`
- `fp8_smooth_v`: `smooth_q=False`, `smooth_k=True`, `smooth_v=True`
- `fp8_smooth_qv`: `smooth_q=True`, `smooth_k=True`, `smooth_v=True`

Its CSV output is:

```text
seq_len,path,e2e_ms,relative_l2,mean_relative,max_relative
```

`e2e_ms` times the complete high-level call, including Q/K/V quantization, Q-mean reduction, correction generation, temporary output/workspace allocation, and the CUDA attention kernel. Input creation and BF16 reference computation are outside the timed region. Triton JIT compilation occurs during warmup and is excluded from measured repetitions.

Use `--warmup` and `--repeats` to control timing stability. Use `--q-offset` and `--v-offset` to test whether smoothing helps distributions resembling the target model; zero-centered random inputs often show little benefit.

## Kernel-only benchmark

Run the BF16 reference, INT8-QK/FP8-PV, and FP8-QK/FP8-PV kernel-only comparison from the repository root:

```bash
python bench/bench_qk_fp8_pv_fp8.py --seq-len 1024 2048 4096
```

Additional examples:

```bash
python bench/bench_qk_fp8_pv_fp8.py --seq-len 1024 2048 --head-dim 128 --causal
python bench/bench_qk_fp8_pv_fp8.py --seq-len 4096 --warmup 50 --repeats 200
```

The benchmark reports kernel latency and three global relative error statistics:

```text
relative_l2 = ||output - reference||_2 / ||reference||_2
mean_relative_error = mean(|output - reference|) / mean(|reference|)
max_relative_error = max(|output - reference|) / max(|reference|)
```

The globally normalized mean and max definitions avoid unstable element-wise division when a reference element is close to zero.

CSV columns `bf16_ms`, `int8_fp8_ms`, `fp8_fp8_ms`, and `fp8_fp8_smooth_v_ms` are the BF16 SDPA, INT8-QK/FP8-PV, FP8-QK/FP8-PV, and FP8-QK/FP8-PV + smooth-V latencies. Each path reports `_rel_l2`, `_mean_rel`, and `_max_rel` columns relative to BF16 SDPA.

Quantization is performed before timing and is excluded. This compares the attention kernels themselves, not end-to-end high-level API latency. Close other GPU workloads and keep warmup enabled for stable results.

The current CSV benchmark covers plain FP8 and FP8 + smooth-V attention kernels. It does not yet report smooth-Q end-to-end latency. Because smooth-Q adds a Triton Q-mean reduction, a Triton correction kernel, FP32 workspace allocation, and correction reads inside attention, its cost must be measured around the complete high-level API call rather than inferred from the plain FP8 kernel timing.

For an end-to-end comparison including quantization and smoothing, time complete high-level calls with CUDA events. Warm them up first because the first FP8 call includes Triton JIT compilation.

Measured on the runtime-reported `NVIDIA GeForce RTX 5070` with `batch=1`, `heads=8`, `head_dim=128`, BF16 output, non-causal attention, and per-warp scales:

| Sequence length | BF16 SDPA | INT8 QK / FP8 PV | FP8 QK / FP8 PV | FP8 QK / FP8 PV + smooth-V |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.1072 ms | 0.0408 ms | 0.0521 ms | 0.0522 ms |
| 2048 | 0.3135 ms | 0.1169 ms | 0.1533 ms | 0.1534 ms |
| 4096 | 1.2513 ms | 0.4530 ms | 0.5927 ms | 0.5928 ms |

| Sequence length | Path | Relative L2 | Mean relative | Max relative |
| ---: | :--- | ---: | ---: | ---: |
| 1024 | INT8 QK / FP8 PV | 3.74% | 3.73% | 4.65% |
| 1024 | FP8 QK / FP8 PV | 5.19% | 5.15% | 5.81% |
| 1024 | FP8 QK / FP8 PV + smooth-V | 5.21% | 5.16% | 5.81% |
| 2048 | INT8 QK / FP8 PV | 3.88% | 3.87% | 3.85% |
| 2048 | FP8 QK / FP8 PV | 5.37% | 5.33% | 7.69% |
| 2048 | FP8 QK / FP8 PV + smooth-V | 5.40% | 5.37% | 8.56% |
| 4096 | INT8 QK / FP8 PV | 3.84% | 3.83% | 4.17% |
| 4096 | FP8 QK / FP8 PV | 5.30% | 5.27% | 9.62% |
| 4096 | FP8 QK / FP8 PV + smooth-V | 5.35% | 5.32% | 9.62% |

For these zero-centered random inputs, smooth-V has no accuracy advantage because V already has a near-zero per-channel mean. Its purpose is to reduce FP8 quantization error when V contains a significant channel-wise offset. A separate biased-V correctness test (`v = torch.randn_like(q) + 3`) reduced relative L2 from approximately 0.47--0.53% to 0.20--0.29% in the tested D64 configurations.

A constant-V edge test with sequence lengths 193 and 256 verified mean restoration directly: for V equal to +3 or -2, the smooth-V output was finite and both mean and max absolute errors were exactly 0. The FP8 quantizer clamps a zero centered `absmax` to a small positive value to avoid division by zero.

## Known limitations

- The FP8 QK path currently reuses the SM89 `mma.sync` pipeline and tile configuration.
- It is not yet tuned for SM120.
- FP32 QK accumulators increase register pressure and may spill for some configurations.
- In the tested RTX 5070 shapes, FP8 QK was 27–32% slower than INT8 QK.
- The generic `sageattn` dispatcher does not select this path automatically.
- The high-level FP8-QK API currently supports only per-warp QK quantization and FP32 PV accumulation.
- smooth-Q correction is mathematically exact relative to the dequantized FP8 K used by the kernel, not relative to the original unquantized K.
