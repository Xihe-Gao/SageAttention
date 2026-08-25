"""Per-warp E4M3 quantization for the FP8-QK CUDA attention kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quant_per_group_fp8(x, mean, out, scales, n_rows,
                         stride_xb, stride_xh, stride_xn, stride_mb, stride_mh,
                         stride_ob, stride_oh, stride_on, stride_sb, stride_sh,
                         HEAD_DIM: tl.constexpr, GROUP_ROWS: tl.constexpr,
                         HAS_MEAN: tl.constexpr):
    group = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    rows = group * GROUP_ROWS + tl.arange(0, GROUP_ROWS)
    cols = tl.arange(0, HEAD_DIM)
    mask = rows[:, None] < n_rows
    ptrs = x + batch * stride_xb + head * stride_xh + rows[:, None] * stride_xn + cols[None, :]
    values = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    if HAS_MEAN:
        mean_ptrs = mean + batch * stride_mb + head * stride_mh + cols
        values -= tl.load(mean_ptrs)[None, :].to(tl.float32)
        values = tl.where(mask, values, 0.0)
    scale = tl.maximum(tl.max(tl.abs(values)) / 448.0, 1.0e-12)
    quantized = tl.clamp(values / scale, -448.0, 448.0)
    out_ptrs = out + batch * stride_ob + head * stride_oh + rows[:, None] * stride_on + cols[None, :]
    tl.store(out_ptrs, quantized, mask=mask)
    tl.store(scales + batch * stride_sb + head * stride_sh + group, scale)


def per_warp_fp8(q, k, km=None, BLKQ=128, WARPQ=32, BLKK=64, tensor_layout="HND"):
    """Quantize Q per WARPQ rows and K per BLKK rows to E4M3."""
    if tensor_layout not in ("HND", "NHD"):
        raise ValueError(f"Unknown tensor layout: {tensor_layout}")
    if WARPQ != 32 or BLKQ != 128 or BLKK != 64:
        raise ValueError("FP8 QK currently supports BLKQ=128, WARPQ=32, BLKK=64")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype:
        raise TypeError("q and k must have the same float16 or bfloat16 dtype")

    q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    k_fp8 = torch.empty_like(k, dtype=torch.float8_e4m3fn)
    if tensor_layout == "HND":
        b, hq, nq, d = q.shape
        _, hk, nk, _ = k.shape
        q_strides = (q.stride(0), q.stride(1), q.stride(2))
        k_strides = (k.stride(0), k.stride(1), k.stride(2))
        qo_strides = (q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2))
        ko_strides = (k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2))
        mean = km.squeeze(2) if km is not None else q
    else:
        b, nq, hq, d = q.shape
        _, nk, hk, _ = k.shape
        q_strides = (q.stride(0), q.stride(2), q.stride(1))
        k_strides = (k.stride(0), k.stride(2), k.stride(1))
        qo_strides = (q_fp8.stride(0), q_fp8.stride(2), q_fp8.stride(1))
        ko_strides = (k_fp8.stride(0), k_fp8.stride(2), k_fp8.stride(1))
        mean = km.squeeze(1) if km is not None else q

    q_scale = torch.ones((b, hq, triton.cdiv(nq, BLKQ) * (BLKQ // WARPQ)), device=q.device, dtype=torch.float32)
    k_scale = torch.ones((b, hk, triton.cdiv(nk, BLKK)), device=k.device, dtype=torch.float32)
    no_mean_strides = (0, 0)
    _quant_per_group_fp8[(triton.cdiv(nq, WARPQ), hq, b)](
        q, q, q_fp8, q_scale, nq, *q_strides, *no_mean_strides, *qo_strides,
        q_scale.stride(0), q_scale.stride(1), HEAD_DIM=d, GROUP_ROWS=WARPQ,
        HAS_MEAN=False, num_warps=4)
    mean_strides = (mean.stride(0), mean.stride(1)) if km is not None else no_mean_strides
    _quant_per_group_fp8[(triton.cdiv(nk, BLKK), hk, b)](
        k, mean, k_fp8, k_scale, nk, *k_strides, *mean_strides, *ko_strides,
        k_scale.stride(0), k_scale.stride(1), HEAD_DIM=d, GROUP_ROWS=BLKK,
        HAS_MEAN=km is not None, num_warps=4)
    return q_fp8, q_scale, k_fp8, k_scale
