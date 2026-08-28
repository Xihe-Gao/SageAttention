# FP8 QK / FP8 PV Attention Kernel

## Status

`qk_fp8_pv_fp8` is an experimental low-level CUDA operator for SM89 and newer GPUs. It performs E4M3 QK matrix multiplication, online softmax, and E4M3 PV matrix multiplication with FP32 accumulation.

For a source-level reading guide, see [`fp8_fp8_kernel_walkthrough.md`](fp8_fp8_kernel_walkthrough.md).

The generic `sageattn` dispatcher does not select this experimental path automatically. Use `sageattn_qk_fp8_pv_fp8_cuda` for automatic Triton Q/K quantization, or call the low-level operator with pre-quantized tensors.

## Changed and added files

The feature branch changes the following areas relative to `main`:

| Area | File | Change |
| :--- | :--- | :--- |
| Public API | `sageattention/core.py` | Adds the high-level FP8-QK/FP8-PV entry, padding, smoothing, four-way dispatch, and LSE correction. |
| Public API | `sageattention/__init__.py` | Exports `sageattn_qk_fp8_pv_fp8_cuda`. |
| Triton | `sageattention/triton/quant_per_warp_fp8.py` | Per-thread E4M3 Q/K quantizers and the smooth-Q score-correction kernel. The filename is historical. |
| Python bindings | `sageattention/sm89_compile.py` | Registers base, smooth-Q, smooth-V, and smooth-QV custom operators and fake implementations. |
| V preprocessing | `csrc/fused/fused.cu` | Extends per-channel FP8 quantization with correct mean restoration data and safe zero-range scaling. |
| CUDA declarations | `csrc/qattn/attn_cuda_sm89.h` | Declares the FP8-QK launcher variants. |
| CUDA bindings | `csrc/qattn/pybind_sm89.cpp` | Exposes the new launcher variants to Python. |
| CUDA main loop | `csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh` | Enables E4M3 QK in the shared attention template and threads optional Q bias/V mean through the kernel. |
| CUDA helpers | `csrc/qattn/attn_utils.cuh` | Adds FP8 QK MMA/dequantization and smooth-Q bias restoration before mask/softmax. |
| CUDA launchers | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn.cu` | Instantiates FP8 QK with FP32 PV accumulation, with optional smooth-Q. |
| CUDA launchers | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn.cu` | Adds the smooth-V and combined smooth-QV launch variants. |
| Shared launchers | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.cu` | Updates the shared kernel call signature. |
| Shared launchers | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu` | Updates the shared kernel call signature. |
| Shared launchers | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.cu` | Updates the shared kernel call signature. |
| Shared launchers | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn_inst_buf.cu` | Updates the shared kernel call signature. |
| Shared launchers | `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf.cu` | Updates the shared kernel call signature. |
| Benchmark | `bench/bench_qk_fp8_pv_fp8.py` | Adds kernel-only BF16, INT8+FP8, FP8, and FP8+smooth-V comparison. |
| Benchmark | `bench/bench_qk_fp8_smooth.py` | Adds end-to-end FP8, smooth-Q, smooth-V, and smooth-QV comparison. |
| Benchmark docs | `bench/README.md` | Documents the new benchmark commands. |
| Main docs | `README.md` | Adds the experimental FP8 kernel entry. |
| Usage docs | `docs/qk_fp8_pv_fp8.md` | Documents build, API, smoothing, validation, and results. |
| Source guide | `docs/int8_fp8_kernel_walkthrough.md` | Adds the INT8-QK/FP8-PV source-reading reference. |
| Source guide | `docs/fp8_fp8_kernel_walkthrough.md` | Adds the complete FP8-QK/FP8-PV source-reading path. |

Files named `qk_int` are shared template implementation files. The new FP8 wrappers select `DataType::kE4M3`; the historical filename does not mean that the FP8-only path performs INT8 QK.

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

Requirements:

- Python 3.9 or newer;
- PyTorch 2.3 or newer and Triton 3.0 or newer;
- a C++17-capable host compiler;
- a supported NVIDIA GPU and driver compatible with the installed PyTorch CUDA build;
- CUDA Toolkit 12.4+ for SM89, CUDA Toolkit 12.3+ for SM90, or CUDA Toolkit 12.8+ for SM120.

RTX 5070-series Blackwell devices with compute capability 12.0 are built as `sm_120a`; use the verification command above rather than relying only on the product name. `torch.version.cuda` reports the CUDA version used to build PyTorch, while `nvcc --version` reports the toolkit that compiles this extension. Both the toolkit and driver must be usable.

Before building, verify the active environment:

```bash
which python
which nvcc
nvcc --version
python - <<'PY'
import torch
import triton
from torch.utils.cpp_extension import CUDA_HOME

print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("Triton:", triton.__version__)
print("CUDA_HOME:", CUDA_HOME)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name())
    print("compute capability:", torch.cuda.get_device_capability())
PY
```

`CUDA_HOME` must point to a toolkit containing `bin/nvcc`. If `torch.cuda.is_available()` is false, fix the PyTorch/driver installation before attempting runtime validation. A cross-build without a visible GPU is possible by setting `TORCH_CUDA_ARCH_LIST`, but it still requires a working CUDA Toolkit.

From the repository root, use the same Python environment in which PyTorch is installed:

```bash
cd /path/to/SageAttention
python setup.py build_ext --inplace
```

This builds extensions directly into the checkout. To install the checkout in editable mode instead, use:

```bash
TORCH_CUDA_ARCH_LIST=12.0 pip install -v -e . --no-build-isolation
```

`--no-build-isolation` is required because `setup.py` imports PyTorch to configure CUDA extensions, while PyTorch is intentionally not listed as a build-system dependency in `pyproject.toml`. Omit or change `TORCH_CUDA_ARCH_LIST` for a different target architecture.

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

Verify that both required extensions were built and that the exported API imports:

```bash
python - <<'PY'
import torch
from sageattention import _fused, _qattn_sm89
from sageattention import sageattn_qk_fp8_pv_fp8_cuda

print("_fused:", _fused.__file__)
print("_qattn_sm89:", _qattn_sm89.__file__)
print("API:", sageattn_qk_fp8_pv_fp8_cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name())
    print("compute capability:", torch.cuda.get_device_capability())
PY
```

For an in-place build, the printed extension paths should resolve inside this checkout. Import success verifies that the shared libraries load, but only the smoke test below verifies actual kernel execution.

After changing any file under `csrc/`, rebuild with the same command. After changing only Python or Markdown files, a CUDA rebuild is not required. The first high-level FP8-QK call JIT-compiles the Triton Q/K quantizers. The first call with `smooth_q=True` may additionally compile the smooth-Q correction kernel. This is separate from `setup.py build_ext`.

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

Changing smooth values does not rebuild CUDA. Q mean is currently computed by `torch.mean`; it is not a custom Triton reduction kernel. Triton JIT-compiles the per-thread Q/K quantizers on their first use and additionally compiles `q_mean_k_bias` when smooth-Q first needs it. Later compatible calls reuse the Triton cache. Runtime JIT is not the same as rebuilding the CUDA extension.

Common build failures:

- `No target compute capabilities`: set `TORCH_CUDA_ARCH_LIST=12.0`.
- CUDA headers not found: set the environment-specific `CPATH` shown above.
- SM120 rejected by NVCC: use CUDA Toolkit 12.8 or newer.
- Import resolves to an installed package instead of this checkout: run commands from the repository root or install this checkout in the active environment.
- `nvcc: command not found` or `CUDA_HOME` is empty: install/select a CUDA Toolkit and export the correct `CUDA_HOME` and `PATH`.
- PyTorch reports that the NVIDIA driver is too old: update the driver or use a PyTorch CUDA build supported by the installed driver.

## Supported configurations

- CUDA compute capability: SM89+
- High-level API input Q, K, V dtype: `torch.float16` or `torch.bfloat16`
- Low-level operator Q, K, V dtype: `torch.float8_e4m3fn`
- Output dtype: `torch.float16` or `torch.bfloat16`
- Head dimension: 64 or 128
- Tensor layouts: NHD and HND
- Attention modes: non-causal and causal
- Optional log-sum-exp output
- High-level FP8-QK quantization granularity: per-thread only
- Low-level CUDA operator granularity: per-warp (`2`) or per-thread (`3`), provided tensors and scale layouts already match

High-level input constraints:

- Q, K, and V must be CUDA tensors on the same device and have the same FP16 or BF16 dtype.
- Their last dimension must be contiguous.
- The number of query heads must be divisible by the number of KV heads.
- Head dimensions below 64 are padded to 64; dimensions between 65 and 127 are padded to 128; dimensions above 128 are rejected.
- The current FP8-QK high-level path accepts only `qk_quant_gran="per_thread"` and `pv_accum_dtype="fp32"`.
- `return_lse=False` returns only the output; `return_lse=True` returns `(output, lse)`.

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

The shared low-level CUDA operator still accepts per-warp quantization (`qk_quant_gran=2`) for callers that provide already-quantized tensors and matching scales:

- Q uses one scale per 32 query tokens.
- K uses one scale per 64 key tokens.
- `query_scale`: `[batch, qo_heads, ceil(qo_len / 128) * 4]`
- `key_scale`: `[batch, kv_heads, ceil(kv_len / 64)]`
- `value_scale`: `[batch, kv_heads, head_dim]`

The high-level `sageattn_qk_fp8_pv_fp8_cuda` path uses per-thread quantization (`qk_quant_gran=3`):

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
    qk_quant_gran="per_thread",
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
    qk_quant_gran="per_thread",
    pv_accum_dtype="fp32",
    smooth_q=True,
    smooth_k=True,
    smooth_v=True,
)

print(out.shape, out.dtype)
```

Q uses eight strided scale groups per 32-row warp block, while K uses four strided scale groups per 64-row block. `smooth_q=True` subtracts the per-head sequence mean from Q and generates a `[batch, q_heads, kv_len]` Triton correction vector. The CUDA kernel adds `q_mean @ dequant(K).T` to the QK logits before masking and softmax, preserving the quantized-K attention expression. `smooth_k=True` subtracts the K mean before the Triton quantizer runs. V continues to use the existing per-channel CUDA FP8 quantizer; `smooth_v=True` subtracts the V mean during quantization and restores it in the attention CUDA kernel. The current high-level implementation supports only `qk_quant_gran="per_thread"` and `pv_accum_dtype="fp32"`.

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

All four combinations use `qk_quant_gran="per_thread"`; the current high-level FP8 path rejects other granularities and accumulation modes. `smooth_q` and `smooth_v` are data-dependent accuracy options, so enabling both is not automatically more accurate for zero-centered inputs.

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

### Final smooth-Q comparison

The following end-to-end results were measured on the runtime-reported `NVIDIA GeForce RTX 5070` with `batch=1`, `heads=8`, `head_dim=128`, BF16 input/output, HND layout, non-causal attention, per-thread Q/K scales, `smooth_k=True`, and biased inputs `Q = random + 3`, `V = random + 3`:

```bash
python bench/bench_qk_fp8_smooth.py \
    --seq-len 1024 2048 4096 \
    --q-offset 3 --v-offset 3 \
    --warmup 20 --repeats 100
```

| Sequence | Path | End-to-end | Relative L2 | Mean relative | Max relative |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1024 | FP8 | 0.2756 ms | 1.6536% | 1.2609% | 6.9519% |
| 1024 | FP8 + smooth-Q | 0.3613 ms | 1.4895% | 1.1359% | 5.8824% |
| 1024 | FP8 + smooth-V | 0.2683 ms | 1.1111% | 0.7763% | 6.9519% |
| 1024 | FP8 + smooth-QV | 0.3566 ms | 0.8439% | 0.5795% | 4.2781% |
| 2048 | FP8 | 0.2762 ms | 1.4496% | 1.0738% | 6.6298% |
| 2048 | FP8 + smooth-Q | 0.3648 ms | 1.3078% | 0.9686% | 4.9724% |
| 2048 | FP8 + smooth-V | 0.2742 ms | 0.9918% | 0.6976% | 6.0773% |
| 2048 | FP8 + smooth-QV | 0.3618 ms | 0.7677% | 0.5380% | 4.5580% |
| 4096 | FP8 | 0.6753 ms | 1.2713% | 0.9437% | 7.0707% |
| 4096 | FP8 + smooth-Q | 0.7910 ms | 1.1381% | 0.8479% | 5.0505% |
| 4096 | FP8 + smooth-V | 0.6760 ms | 0.9188% | 0.6419% | 5.5556% |
| 4096 | FP8 + smooth-QV | 0.7965 ms | 0.7227% | 0.4999% | 5.4293% |

Compared with plain FP8, smooth-Q alone reduced relative L2 by approximately 9.8--10.5% and reduced max-relative error at all three sequence lengths. Its end-to-end latency increased by approximately 17--32% because it adds a Q-mean reduction, a Triton correction kernel, FP32 correction workspace, and correction reads in the CUDA attention loop.

With both Q and V offset in this test, smooth-QV produced the lowest relative L2 and mean-relative error: relative L2 improved by approximately 43--49% versus plain FP8. Smoothing is data-dependent; these gains should not be assumed for naturally zero-centered tensors.

These times include quantization, smoothing, temporary allocation, and attention. They are a separate measurement scope from the kernel-only table below. Small timing inversions such as smooth-V versus plain FP8 are within run-to-run measurement variation.

## Kernel-only benchmark

Run the BF16 reference, INT8-QK/FP8-PV, and FP8-QK/FP8-PV kernel-only comparison from the repository root:

> **Current script limitation:** `bench/bench_qk_fp8_pv_fp8.py` uses per-thread scales for its smooth-Q paths but passes the low-level per-warp granularity value (`2`). Those smooth-Q/smooth-QV cases can fail launcher scale-shape validation. Use `bench/bench_qk_fp8_smooth.py` for reliable high-level smooth comparisons until the kernel-only script uses matching scale layouts and granularity values. The plain per-warp low-level baselines remain conceptually separate from the current per-thread high-level API.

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

CSV columns report BF16 SDPA, INT8-QK/FP8-PV, plain FP8, FP8 + smooth-Q, FP8 + smooth-V, and FP8 + smooth-QV latency. Every quantized path also reports `_rel_l2`, `_mean_rel`, and `_max_rel` relative to BF16 SDPA.

Quantization and smoothing preprocessing are performed before timing and excluded. For smooth-Q this includes Q-mean reduction, centered quantization, and creation of `q_mean @ dequant(K).T`. The timed kernel still reads and adds that correction before softmax. This is kernel-only latency, not complete high-level API latency.

Use the end-to-end smooth table above to measure preprocessing and allocation costs. Keep warmup enabled because the first FP8 call includes Triton JIT compilation. Do not treat the kernel-only smooth columns as current per-thread high-level results until the script limitation above is fixed.

The following table is retained as a historical result from the earlier low-level benchmark configuration. The plain INT8/FP8 baselines used per-warp scales, while the current script's smooth-Q scale/granularity mismatch means the smooth columns are not reproducible evidence for the current per-thread high-level API. Use the end-to-end table above for current comparisons.

| Sequence length | BF16 SDPA | INT8 QK / FP8 PV | FP8 QK / FP8 PV | FP8 + smooth-Q | FP8 + smooth-V | FP8 + smooth-QV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.1073 ms | 0.0410 ms | 0.0523 ms | 0.0592 ms | 0.0522 ms | 0.0594 ms |
| 2048 | 0.3135 ms | 0.1167 ms | 0.1533 ms | 0.1801 ms | 0.1532 ms | 0.1797 ms |
| 4096 | 1.2509 ms | 0.4529 ms | 0.5927 ms | 0.6675 ms | 0.5926 ms | 0.6723 ms |

| Sequence length | Path | Relative L2 | Mean relative | Max relative |
| ---: | :--- | ---: | ---: | ---: |
| 1024 | INT8 QK / FP8 PV | 3.74% | 3.73% | 4.65% |
| 1024 | FP8 QK / FP8 PV | 5.19% | 5.15% | 5.81% |
| 1024 | FP8 QK / FP8 PV + smooth-Q | 5.20% | 5.15% | 6.59% |
| 1024 | FP8 QK / FP8 PV + smooth-V | 5.21% | 5.16% | 5.81% |
| 1024 | FP8 QK / FP8 PV + smooth-QV | 5.21% | 5.17% | 5.81% |
| 2048 | INT8 QK / FP8 PV | 3.88% | 3.87% | 3.85% |
| 2048 | FP8 QK / FP8 PV | 5.37% | 5.33% | 7.69% |
| 2048 | FP8 QK / FP8 PV + smooth-Q | 5.37% | 5.33% | 6.92% |
| 2048 | FP8 QK / FP8 PV + smooth-V | 5.40% | 5.37% | 8.56% |
| 2048 | FP8 QK / FP8 PV + smooth-QV | 5.41% | 5.37% | 6.15% |
| 4096 | INT8 QK / FP8 PV | 3.84% | 3.83% | 4.17% |
| 4096 | FP8 QK / FP8 PV | 5.30% | 5.27% | 9.62% |
| 4096 | FP8 QK / FP8 PV + smooth-Q | 5.29% | 5.26% | 7.69% |
| 4096 | FP8 QK / FP8 PV + smooth-V | 5.35% | 5.32% | 9.62% |
| 4096 | FP8 QK / FP8 PV + smooth-QV | 5.35% | 5.32% | 7.69% |

For these zero-centered random inputs, smooth-Q and smooth-V do not materially improve relative L2 because Q and V already have near-zero means. Smooth-Q reduces max-relative error at sequence lengths 2048 and 4096, but slightly increases it at 1024. The biased-input end-to-end table above shows the intended use case.

A constant-V edge test with sequence lengths 193 and 256 verified mean restoration directly: for V equal to +3 or -2, the smooth-V output was finite and both mean and max absolute errors were exactly 0. The FP8 quantizer clamps a zero centered `absmax` to a small positive value to avoid division by zero.

## Known limitations

- The FP8 QK path currently reuses the SM89 `mma.sync` pipeline and tile configuration.
- It is not yet tuned for SM120.
- FP32 QK accumulators increase register pressure and may spill for some configurations.
- In the tested RTX 5070 shapes, FP8 QK was 27–32% slower than INT8 QK.
- The generic `sageattn` dispatcher does not select this path automatically.
- The high-level FP8-QK API currently supports only per-thread QK quantization and FP32 PV accumulation. The shared low-level launcher retains a per-warp branch for pre-quantized callers.
- smooth-Q correction is mathematically exact relative to the dequantized FP8 K used by the kernel, not relative to the original unquantized K.
