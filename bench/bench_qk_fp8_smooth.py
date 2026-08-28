"""End-to-end benchmark for FP8 attention smoothing combinations."""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sageattention import sageattn_qk_fp8_pv_fp8_cuda


def error_stats(output, reference):
    error = (output.float() - reference.float()).abs()
    reference_abs = reference.float().abs()
    l2 = error.norm() / reference_abs.norm().clamp_min(1e-12)
    mean = error.mean() / reference_abs.mean().clamp_min(1e-12)
    maximum = error.max() / reference_abs.max().clamp_min(1e-12)
    return l2.item(), mean.item(), maximum.item()


def benchmark(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        output = fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128, choices=[64, 128])
    parser.add_argument("--seq-len", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--q-offset", type=float, default=0.0)
    parser.add_argument("--v-offset", type=float, default=0.0)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("seq_len,path,e2e_ms,relative_l2,mean_relative,max_relative")

    configurations = (
        ("fp8", False, False),
        ("fp8_smooth_q", True, False),
        ("fp8_smooth_v", False, True),
        ("fp8_smooth_qv", True, True),
    )
    for seq_len in args.seq_len:
        shape = (args.batch_size, args.num_heads, seq_len, args.head_dim)
        q = torch.randn(shape, dtype=torch.bfloat16, device="cuda") + args.q_offset
        k = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(shape, dtype=torch.bfloat16, device="cuda") + args.v_offset
        reference = F.scaled_dot_product_attention(q, k, v, is_causal=args.causal)

        for name, smooth_q, smooth_v in configurations:
            def run():
                return sageattn_qk_fp8_pv_fp8_cuda(
                    q, k, v, tensor_layout="HND", is_causal=args.causal,
                    qk_quant_gran="per_thread", pv_accum_dtype="fp32",
                    smooth_q=smooth_q, smooth_k=True, smooth_v=smooth_v,
                )

            elapsed, output = benchmark(run, args.warmup, args.repeats)
            l2, mean, maximum = error_stats(output, reference)
            print(f"{seq_len},{name},{elapsed:.6f},{l2:.6f},{mean:.6f},{maximum:.6f}")


if __name__ == "__main__":
    main()
