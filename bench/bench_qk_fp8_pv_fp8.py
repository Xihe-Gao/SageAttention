import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from sageattention import _qattn_sm89 as qattn
from sageattention.quant import per_channel_fp8, per_warp_int8
from sageattention.triton.quant_per_warp_fp8 import per_thread_fp8, q_mean_k_bias


def quantize_fp8_per_rows(x: torch.Tensor, rows: int):
    """Quantize NHD input to E4M3 with one scale per row group."""
    batch, seq_len, heads, head_dim = x.shape
    # The Q-scale ABI reserves four 32-row groups per 128-row CTA.
    # K reserves one 64-row group per 64-row CTA.
    tile_rows = 128 if rows == 32 else 64
    padded_len = (seq_len + tile_rows - 1) // tile_rows * tile_rows
    x_hnd = x.transpose(1, 2).contiguous().float()
    x_hnd = torch.nn.functional.pad(x_hnd, (0, 0, 0, padded_len - seq_len))
    blocks = x_hnd.reshape(batch, heads, padded_len // rows, rows, head_dim)
    scale = blocks.abs().amax(dim=(-1, -2)).clamp_min(1e-12) / 448.0
    quantized = (blocks / scale[..., None, None]).clamp(-448, 448)
    quantized = quantized.to(torch.float8_e4m3fn)
    quantized = quantized.reshape(batch, heads, padded_len, head_dim)[:, :, :seq_len]
    return quantized.transpose(1, 2).contiguous(), scale


def error_stats(output: torch.Tensor, reference: torch.Tensor):
    error = (output.float() - reference.float()).abs()
    reference = reference.float().abs()
    relative_l2 = error.norm() / reference.norm().clamp_min(1e-12)
    mean_relative = error.mean() / reference.mean().clamp_min(1e-12)
    max_relative = error.max() / reference.max().clamp_min(1e-12)
    return relative_l2.item(), mean_relative.item(), max_relative.item()


def benchmark(fn, args, warmup: int, repeats: int):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128, choices=[64, 128])
    parser.add_argument("--seq-len", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("seq_len,bf16_ms,int8_fp8_ms,fp8_fp8_ms,fp8_fp8_smooth_q_ms,"
          "fp8_fp8_smooth_v_ms,fp8_fp8_smooth_qv_ms,"
          "int8_rel_l2,int8_mean_rel,int8_max_rel,"
          "fp8_rel_l2,fp8_mean_rel,fp8_max_rel,"
          "fp8_smooth_q_rel_l2,fp8_smooth_q_mean_rel,fp8_smooth_q_max_rel,"
          "fp8_smooth_v_rel_l2,fp8_smooth_v_mean_rel,fp8_smooth_v_max_rel,"
          "fp8_smooth_qv_rel_l2,fp8_smooth_qv_mean_rel,fp8_smooth_qv_max_rel")

    for seq_len in args.seq_len:
        shape = (args.batch_size, seq_len, args.num_heads, args.head_dim)
        q = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        sm_scale = args.head_dim ** -0.5

        def bf16_attention():
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                is_causal=args.causal, scale=sm_scale,
            ).transpose(1, 2)

        reference = bf16_attention()
        q_int8, q_scale_i, k_int8, k_scale_i = per_warp_int8(
            q, k, tensor_layout="NHD", BLKQ=128, WARPQ=32, BLKK=64,
        )
        q_fp8, q_scale_f = quantize_fp8_per_rows(q, 32)
        k_fp8, k_scale_f = quantize_fp8_per_rows(k, 64)
        q_fp8_smooth, q_scale_smooth, k_fp8_smooth, k_scale_smooth, q_mean = per_thread_fp8(
            q, k, tensor_layout="NHD", smooth_q=True,
        )
        query_bias = q_mean_k_bias(q_mean, k_fp8_smooth, k_scale_smooth, "NHD")
        v_fp8, v_scale, _ = per_channel_fp8(
            v, tensor_layout="NHD", scale_max=448.0, smooth_v=False,
        )
        v_fp8_smooth, v_scale_smooth, v_mean = per_channel_fp8(
            v, tensor_layout="NHD", scale_max=448.0, smooth_v=True,
        )
        output_i = torch.empty_like(q)
        output_f = torch.empty_like(q)
        output_f_smooth_q = torch.empty_like(q)
        output_f_smooth = torch.empty_like(q)
        output_f_smooth_qv = torch.empty_like(q)
        common = (v_fp8, v_scale, 0, int(args.causal), 2, sm_scale, 0)
        int8_args = (
            q_int8, k_int8, common[0], output_i, q_scale_i, k_scale_i,
            common[1], *common[2:],
        )
        fp8_args = (
            q_fp8, k_fp8, common[0], output_f, q_scale_f, k_scale_f,
            common[1], *common[2:],
        )
        fp8_smooth_q_args = (
            q_fp8_smooth, k_fp8_smooth, v_fp8, output_f_smooth_q,
            q_scale_smooth, k_scale_smooth, v_scale, query_bias,
            0, int(args.causal), 2, sm_scale, 0,
        )
        fp8_smooth_args = (
            q_fp8, k_fp8, v_fp8_smooth, output_f_smooth,
            q_scale_f, k_scale_f, v_scale_smooth, v_mean,
            0, int(args.causal), 2, sm_scale, 0,
        )
        fp8_smooth_qv_args = (
            q_fp8_smooth, k_fp8_smooth, v_fp8_smooth, output_f_smooth_qv,
            q_scale_smooth, k_scale_smooth, v_scale_smooth, v_mean, query_bias,
            0, int(args.causal), 2, sm_scale, 0,
        )
        qattn.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn(*int8_args)
        qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_attn(*fp8_args)
        qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_fuse_q_mean_attn(*fp8_smooth_q_args)
        qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn(*fp8_smooth_args)
        qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_fuse_q_mean_attn(
            *fp8_smooth_qv_args)
        torch.cuda.synchronize()

        bf16_ms = benchmark(lambda: bf16_attention(), (), args.warmup, args.repeats)
        int8_ms = benchmark(
            qattn.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn,
            int8_args, args.warmup, args.repeats,
        )
        fp8_ms = benchmark(
            qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_attn,
            fp8_args, args.warmup, args.repeats,
        )
        fp8_smooth_q_ms = benchmark(
            qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_fuse_q_mean_attn,
            fp8_smooth_q_args, args.warmup, args.repeats,
        )
        fp8_smooth_ms = benchmark(
            qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn,
            fp8_smooth_args, args.warmup, args.repeats,
        )
        fp8_smooth_qv_ms = benchmark(
            qattn.qk_fp8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_fuse_q_mean_attn,
            fp8_smooth_qv_args, args.warmup, args.repeats,
        )
        int8_error = error_stats(output_i, reference)
        fp8_error = error_stats(output_f, reference)
        fp8_smooth_q_error = error_stats(output_f_smooth_q, reference)
        fp8_smooth_error = error_stats(output_f_smooth, reference)
        fp8_smooth_qv_error = error_stats(output_f_smooth_qv, reference)
        print(
            f"{seq_len},{bf16_ms:.6f},{int8_ms:.6f},{fp8_ms:.6f},"
            f"{fp8_smooth_q_ms:.6f},{fp8_smooth_ms:.6f},{fp8_smooth_qv_ms:.6f},"
            f"{int8_error[0]:.6f},{int8_error[1]:.6f},{int8_error[2]:.6f},"
            f"{fp8_error[0]:.6f},{fp8_error[1]:.6f},{fp8_error[2]:.6f},"
            f"{fp8_smooth_q_error[0]:.6f},{fp8_smooth_q_error[1]:.6f},"
            f"{fp8_smooth_q_error[2]:.6f},"
            f"{fp8_smooth_error[0]:.6f},{fp8_smooth_error[1]:.6f},"
            f"{fp8_smooth_error[2]:.6f},"
            f"{fp8_smooth_qv_error[0]:.6f},{fp8_smooth_qv_error[1]:.6f},"
            f"{fp8_smooth_qv_error[2]:.6f}"
        )


if __name__ == "__main__":
    main()
