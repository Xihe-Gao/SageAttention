# FP8 QK / FP8 PV Attention Kernel

## Status

`qk_fp8_pv_fp8` is an experimental low-level CUDA operator for SM89 and newer GPUs. It performs E4M3 QK matrix multiplication, online softmax, and E4M3 PV matrix multiplication with FP32 accumulation.

This operator is not selected by the high-level `sageattn` API. Callers must quantize Q, K, and V and construct their scale tensors before invoking it.

## Supported configurations

- CUDA compute capability: SM89+
- Q, K, V dtype: `torch.float8_e4m3fn`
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

## Benchmark

Run the BF16 reference, INT8-QK/FP8-PV, and FP8-QK/FP8-PV comparison with:

```bash
python bench/bench_qk_fp8_pv_fp8.py --seq-len 1024 2048 4096
```

The benchmark reports kernel latency and relative L2 error:

```text
relative_l2 = ||output - bf16_reference||_2 / ||bf16_reference||_2
```

Quantization time is excluded.

Measured on an RTX 5070 with `batch=1`, `heads=8`, `head_dim=128`, BF16 output, non-causal attention, and per-warp scales:

| Sequence length | BF16 SDPA | INT8 QK / FP8 PV | FP8 QK / FP8 PV | INT8 relative L2 | FP8 relative L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.1079 ms | 0.0411 ms | 0.0522 ms | 3.74% | 5.19% |
| 2048 | 0.3134 ms | 0.1168 ms | 0.1510 ms | 3.88% | 5.37% |
| 4096 | 1.2495 ms | 0.4527 ms | 0.5953 ms | 3.84% | 5.30% |

## Known limitations

- The FP8 QK path currently reuses the SM89 `mma.sync` pipeline and tile configuration.
- It is not yet tuned for SM120.
- FP32 QK accumulators increase register pressure and may spill for some configurations.
- In the tested RTX 5070 shapes, FP8 QK was 27–32% slower than INT8 QK.
- The public high-level API does not yet quantize Q and K to FP8 automatically.
