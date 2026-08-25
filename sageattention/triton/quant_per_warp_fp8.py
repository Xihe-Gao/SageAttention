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


@triton.jit
def _query_mean_kernel(q, q_mean, nq, stride_qb, stride_qh, stride_qn,
                       stride_mb, stride_mh, HEAD_DIM: tl.constexpr,
                       BLOCK_N: tl.constexpr):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    rows = chunk * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, HEAD_DIM)
    values = tl.load(q + batch * stride_qb + head * stride_qh +
                     rows[:, None] * stride_qn + cols[None, :],
                     mask=rows[:, None] < nq, other=0.0).to(tl.float32)
    partial = tl.sum(values, axis=0) / nq
    tl.atomic_add(q_mean + batch * stride_mb + head * stride_mh + cols, partial)


def query_mean(q, tensor_layout="HND"):
    if tensor_layout == "HND":
        b, h, n, d = q.shape
        strides = (q.stride(0), q.stride(1), q.stride(2))
    else:
        b, n, h, d = q.shape
        strides = (q.stride(0), q.stride(2), q.stride(1))
    result = torch.zeros((b, h, d), device=q.device, dtype=torch.float32)
    block_n = 256
    _query_mean_kernel[(triton.cdiv(n, block_n), h, b)](
        q, result, n, *strides, result.stride(0), result.stride(1),
        HEAD_DIM=d, BLOCK_N=block_n, num_warps=8)
    return result


@triton.jit
def _q_mean_k_bias_kernel(q_mean, key, key_scale, bias, nk, num_kv_groups,
                            stride_qb, stride_qh, stride_kb, stride_kh, stride_kn,
                            stride_sb, stride_sh, stride_bb, stride_bh,
                            HEAD_DIM: tl.constexpr):
    key_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    batch = tl.program_id(2)
    kv_head = q_head // num_kv_groups
    cols = tl.arange(0, HEAD_DIM)
    qv = tl.load(q_mean + batch * stride_qb + q_head * stride_qh + cols).to(tl.float32)
    kv = tl.load(key + batch * stride_kb + kv_head * stride_kh + key_idx * stride_kn + cols,
                 mask=key_idx < nk, other=0.0).to(tl.float32)
    scale = tl.load(key_scale + batch * stride_sb + kv_head * stride_sh + key_idx // 64)
    value = tl.sum(qv * kv, axis=0) * scale
    tl.store(bias + batch * stride_bb + q_head * stride_bh + key_idx, value, mask=key_idx < nk)


def q_mean_k_bias(q_mean, key_fp8, key_scale, tensor_layout="HND"):
    if tensor_layout == "HND":
        b, hk, nk, d = key_fp8.shape
        k_strides = (key_fp8.stride(0), key_fp8.stride(1), key_fp8.stride(2))
    else:
        b, nk, hk, d = key_fp8.shape
        k_strides = (key_fp8.stride(0), key_fp8.stride(2), key_fp8.stride(1))
    hq = q_mean.size(1)
    if hq % hk != 0:
        raise ValueError("number of Q heads must be divisible by number of KV heads")
    bias = torch.empty((b, hq, nk), device=key_fp8.device, dtype=torch.float32)
    _q_mean_k_bias_kernel[(nk, hq, b)](
        q_mean, key_fp8, key_scale, bias, nk, hq // hk,
        q_mean.stride(0), q_mean.stride(1), *k_strides,
        key_scale.stride(0), key_scale.stride(1), bias.stride(0), bias.stride(1),
        HEAD_DIM=d, num_warps=4)
    return bias


def per_warp_fp8(q, k, km=None, BLKQ=128, WARPQ=32, BLKK=64, tensor_layout="HND", smooth_q=False):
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
        q_mean = query_mean(q, tensor_layout) if smooth_q else q
    else:
        b, nq, hq, d = q.shape
        _, nk, hk, _ = k.shape
        q_strides = (q.stride(0), q.stride(2), q.stride(1))
        k_strides = (k.stride(0), k.stride(2), k.stride(1))
        qo_strides = (q_fp8.stride(0), q_fp8.stride(2), q_fp8.stride(1))
        ko_strides = (k_fp8.stride(0), k_fp8.stride(2), k_fp8.stride(1))
        mean = km.squeeze(1) if km is not None else q
        q_mean = query_mean(q, tensor_layout) if smooth_q else q

    q_scale = torch.ones((b, hq, triton.cdiv(nq, BLKQ) * (BLKQ // WARPQ)), device=q.device, dtype=torch.float32)
    k_scale = torch.ones((b, hk, triton.cdiv(nk, BLKK)), device=k.device, dtype=torch.float32)
    no_mean_strides = (0, 0)
    _quant_per_group_fp8[(triton.cdiv(nq, WARPQ), hq, b)](
        q, q_mean, q_fp8, q_scale, nq, *q_strides, *((q_mean.stride(0), q_mean.stride(1)) if smooth_q else no_mean_strides), *qo_strides,
        q_scale.stride(0), q_scale.stride(1), HEAD_DIM=d, GROUP_ROWS=WARPQ,
        HAS_MEAN=smooth_q, num_warps=4)
    mean_strides = (mean.stride(0), mean.stride(1)) if km is not None else no_mean_strides
    _quant_per_group_fp8[(triton.cdiv(nk, BLKK), hk, b)](
        k, mean, k_fp8, k_scale, nk, *k_strides, *mean_strides, *ko_strides,
        k_scale.stride(0), k_scale.stride(1), HEAD_DIM=d, GROUP_ROWS=BLKK,
        HAS_MEAN=km is not None, num_warps=4)
    return q_fp8, q_scale, k_fp8, k_scale, (q_mean if smooth_q else None)
