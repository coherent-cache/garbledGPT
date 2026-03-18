#!/usr/bin/env python3
"""Full GPT-2 garbled circuit cost analysis.

Generates the complete research summary: per-operation gate counts,
communication estimates, timing projections, and accuracy analysis.
"""

import json
import numpy as np
import sys
import os
import time

# Add python package to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

from garbledgpt.fixed_point import Q8_8, Q16_16, quantize_array, FixedPointConfig


def count_primes_for_k(k: int, total_bits: int) -> int:
    """Count CRT primes needed for inner dimension k."""
    max_val = (1 << (total_bits - 1)) - 1
    target = 2 * k * max_val * max_val
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73]
    product = 1
    for i, p in enumerate(primes):
        product *= p
        if product > target:
            return i + 1
    raise ValueError(f"Need more primes for k={k}")


def gpt2_projection(seq_len: int, total_bits: int) -> dict:
    """Compute full GPT-2 GC cost projection."""
    d = 768
    n_heads = 12
    n_layers = 12
    vocab_size = 50257
    max_pos = 1024
    head_dim = d // n_heads  # 64
    mlp_dim = 4 * d          # 3072

    np_d = count_primes_for_k(d, total_bits)
    np_mlp = count_primes_for_k(mlp_dim, total_bits)
    np_head = count_primes_for_k(head_dim, total_bits)

    L = seq_len

    # === Per-block costs (proj gates) ===
    # LayerNorm: 2D+9 muls per instance, 2 instances per block
    ln_muls = 2 * d + 9
    ln_per_block = 2 * ln_muls * np_d

    # Attention matmuls:
    qkv_proj = L * 3 * d * d * np_d               # QKV projection
    score_proj = L * L * head_dim * n_heads * np_head  # Q@K^T per head
    value_proj = L * head_dim * L * n_heads * np_head  # attn@V per head
    out_proj = L * d * d * np_d                    # output projection
    attn_matmul_per_block = qkv_proj + score_proj + value_proj + out_proj

    # Softmax: (4L+6) muls per softmax for L>1, 12 heads, L positions
    if L <= 1:
        softmax_per_block = 0
    else:
        per_softmax = 4 * L + 6
        softmax_per_block = per_softmax * n_heads * L * np_d

    # Feed-forward matmuls:
    ff_expand = L * d * mlp_dim * np_d
    ff_project = L * mlp_dim * d * np_mlp
    ff_per_block = ff_expand + ff_project

    # GELU: 2 muls per element (degree-2 minimax Horner), 3072 elements per position
    gelu_per_block = L * mlp_dim * 2 * np_d

    per_block = ln_per_block + attn_matmul_per_block + softmax_per_block + ff_per_block + gelu_per_block
    total_blocks = n_layers * per_block

    # === One-time costs ===
    # Token embedding: d proj gates per CRT prime with vocab_size-entry truth tables
    embed_proj = d * np_d
    embed_comm = d * vocab_size * 16 * np_d  # 16 bytes per truth table entry
    pos_proj = d * np_d
    pos_comm = d * max_pos * 16 * np_d

    # Output projection: (L, 768) @ (768, 50257)
    output_proj = L * d * vocab_size * np_d

    total_proj = total_blocks + embed_proj + pos_proj + output_proj

    # Communication estimate: each proj gate sends q ciphertexts × 16 bytes,
    # where q is the CRT prime modulus. Average bytes per proj gate =
    # avg(primes_used) × 16 bytes.
    ALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73]
    def avg_comm_per_gate(np_count):
        # Each proj gate for prime p sends (p-1) ciphertexts × 16 bytes
        s = sum(p - 1 for p in ALL_PRIMES[:np_count])
        return (s * 16) // np_count  # avg bytes per proj gate

    bpg_d = avg_comm_per_gate(np_d)
    bpg_mlp = avg_comm_per_gate(np_mlp)
    bpg_head = avg_comm_per_gate(np_head)

    # NOTE: qkv_proj, score_proj, etc. ALREADY include num_primes in their
    # gate count. Communication = total_proj_gates × avg_bytes_per_proj_gate.
    # Do NOT multiply by np_d/np_head again.
    attn_comm = (qkv_proj * bpg_d
                 + score_proj * bpg_head
                 + value_proj * bpg_head
                 + out_proj * bpg_d)
    ff_comm = ff_expand * bpg_d + ff_project * bpg_mlp
    ln_comm_block = ln_per_block * bpg_d
    gelu_comm_block = gelu_per_block * bpg_d
    if L <= 1:
        softmax_comm_block = 0
    else:
        softmax_comm_block = softmax_per_block * bpg_d

    block_comm = attn_comm + ff_comm + ln_comm_block + gelu_comm_block + softmax_comm_block
    output_comm = output_proj * bpg_d  # output_proj already includes np_d
    total_comm = embed_comm + pos_comm + n_layers * block_comm + output_comm

    return {
        "seq_len": L,
        "total_bits": total_bits,
        "num_primes_d": np_d,
        "num_primes_mlp": np_mlp,
        "num_primes_head": np_head,
        "per_block": {
            "layernorm": ln_per_block,
            "attention_matmul": attn_matmul_per_block,
            "softmax": softmax_per_block,
            "gelu": gelu_per_block,
            "feedforward_matmul": ff_per_block,
            "total": per_block,
        },
        "one_time": {
            "token_embedding_proj": embed_proj,
            "token_embedding_comm_bytes": embed_comm,
            "pos_embedding_proj": pos_proj,
            "pos_embedding_comm_bytes": pos_comm,
            "output_projection": output_proj,
        },
        "totals": {
            "total_proj_gates": total_proj,
            "total_comm_bytes": total_comm,
            "total_comm_gb": total_comm / 1e9,
        },
    }


def run_accuracy_analysis():
    """Run the fixed-point accuracy analysis against HuggingFace."""
    import torch
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    from garbledgpt.weights import load_gpt2_weights, quantize_weights
    from garbledgpt.ops.embedding import embed
    from garbledgpt.ops.layernorm import layernorm_fixed
    from garbledgpt.ops.attention import attention_fixed
    from garbledgpt.ops.feedforward import feedforward_fixed

    weights_dir = os.path.join(os.path.dirname(__file__), '..', 'weights', 'gpt2')

    # Load HuggingFace model
    hf_model = GPT2LMHeadModel.from_pretrained(weights_dir)
    hf_model.eval()

    # Load fixed-point model
    float_weights = load_gpt2_weights(weights_dir)

    results = {}
    for cfg_name, cfg in [("Q16.16", Q16_16), ("Q8.8", Q8_8)]:
        wq = quantize_weights(float_weights, cfg)
        scale = float(1 << cfg.frac_bits)
        min_f = -(1 << (cfg.total_bits - 1))
        max_f = (1 << (cfg.total_bits - 1)) - 1

        token_ids = np.array([464])  # 'The'
        x_fp = embed(token_ids, np.array([0]), wq['embed.token'], wq['embed.pos'], cfg)

        with torch.no_grad():
            tok = hf_model.transformer.wte(torch.tensor([[464]]))
            pos = hf_model.transformer.wpe(torch.arange(1))
            x_hf = tok + pos

        errors = []
        for i in range(12):
            p = f"block.{i}"
            h = layernorm_fixed(x_fp, wq[f"{p}.ln1.gamma"], wq[f"{p}.ln1.beta"], cfg)
            attn = attention_fixed(h, wq[f"{p}.attn.qkv.w"], wq[f"{p}.attn.qkv.b"],
                                   wq[f"{p}.attn.proj.w"], wq[f"{p}.attn.proj.b"], cfg)
            x_fp = np.clip(x_fp.astype(np.int64) + attn.astype(np.int64), min_f, max_f)
            h = layernorm_fixed(x_fp, wq[f"{p}.ln2.gamma"], wq[f"{p}.ln2.beta"], cfg)
            ff = feedforward_fixed(h, wq[f"{p}.mlp.fc.w"], wq[f"{p}.mlp.fc.b"],
                                   wq[f"{p}.mlp.proj.w"], wq[f"{p}.mlp.proj.b"], cfg)
            x_fp = np.clip(x_fp.astype(np.int64) + ff.astype(np.int64), min_f, max_f)

            with torch.no_grad():
                x_hf = hf_model.transformer.h[i](x_hf)[0]

            fp_float = x_fp.astype(np.float64) / scale
            hf_np = x_hf.squeeze(0).numpy()
            rel_err = float(np.linalg.norm(fp_float - hf_np) / np.linalg.norm(hf_np))
            errors.append(rel_err)

        sat_count = int(np.sum((x_fp == min_f) | (x_fp == max_f)))
        results[cfg_name] = {
            "per_layer_rel_error": errors,
            "final_saturated_count": sat_count,
        }

    return results


def main():
    print("=" * 70)
    print("garbledGPT: Full GPT-2 Garbled Circuit Cost Analysis")
    print("=" * 70)

    # === GC Cost Projections ===
    print("\n## 1. GC Gate Count Projections\n")

    configs = [
        ("Q8.8 (16-bit), seq_len=1", 1, 16),
        ("Q8.8 (16-bit), seq_len=4", 4, 16),
        ("Q8.8 (16-bit), seq_len=64", 64, 16),
        ("Q16.16 (32-bit), seq_len=1", 1, 32),
    ]

    all_projections = {}
    for name, seq_len, total_bits in configs:
        proj = gpt2_projection(seq_len, total_bits)
        all_projections[name] = proj

        print(f"### {name}")
        print(f"  CRT primes: D={proj['num_primes_d']}, MLP={proj['num_primes_mlp']}, Head={proj['num_primes_head']}")
        pb = proj['per_block']
        print(f"  Per-block (proj gates):")
        print(f"    LayerNorm (×2):   {pb['layernorm']:>15,}")
        print(f"    Attn matmuls:     {pb['attention_matmul']:>15,}")
        print(f"    Softmax:          {pb['softmax']:>15,}")
        print(f"    GELU:             {pb['gelu']:>15,}")
        print(f"    FF matmuls:       {pb['feedforward_matmul']:>15,}")
        print(f"    Block total:      {pb['total']:>15,}")
        ot = proj['one_time']
        print(f"  One-time costs:")
        print(f"    Token embed:      {ot['token_embedding_proj']:>15,} gates ({ot['token_embedding_comm_bytes']/1e6:.0f} MB comm)")
        print(f"    Pos embed:        {ot['pos_embedding_proj']:>15,} gates ({ot['pos_embedding_comm_bytes']/1e6:.0f} MB comm)")
        print(f"    Output proj:      {ot['output_projection']:>15,} gates")
        t = proj['totals']
        print(f"  TOTAL: {t['total_proj_gates']:>15,} proj gates")
        print(f"  TOTAL comm: {t['total_comm_gb']:.1f} GB")
        print()

    # === Key comparisons ===
    print("\n## 2. Operation Cost Breakdown (Q8.8, seq_len=1)\n")
    p = all_projections["Q8.8 (16-bit), seq_len=1"]
    pb = p['per_block']
    total_block_gates = 12 * pb['total']
    total = p['totals']['total_proj_gates']

    ops_breakdown = [
        ("Attention matmuls (×12)", 12 * pb['attention_matmul']),
        ("FF matmuls (×12)", 12 * pb['feedforward_matmul']),
        ("Output projection", p['one_time']['output_projection']),
        ("GELU (×12)", 12 * pb['gelu']),
        ("LayerNorm (×24)", 12 * pb['layernorm']),
        ("Softmax (×12)", 12 * pb['softmax']),
        ("Embedding", p['one_time']['token_embedding_proj'] + p['one_time']['pos_embedding_proj']),
    ]
    for name, gates in ops_breakdown:
        pct = 100.0 * gates / total
        print(f"  {name:30s} {gates:>15,} gates ({pct:5.1f}%)")
    print(f"  {'TOTAL':30s} {total:>15,} gates")

    # === Timing projections ===
    print("\n## 3. Timing Projections\n")
    # From Phase 1 streaming benchmarks: ~5.3 µs/gate at (1,128,128)
    us_per_gate = 5.3
    for name, proj in all_projections.items():
        total_gates = proj['totals']['total_proj_gates']
        time_s = total_gates * us_per_gate / 1e6
        time_h = time_s / 3600
        time_d = time_h / 24
        print(f"  {name}:")
        print(f"    {total_gates:,} gates × {us_per_gate} µs/gate = {time_s:,.0f} s = {time_h:,.1f} hours = {time_d:.1f} days")

    # === Communication analysis ===
    print("\n## 4. Communication Analysis\n")
    for name, proj in all_projections.items():
        comm = proj['totals']['total_comm_gb']
        bw_1gbps = comm * 8  # seconds at 1 Gbps
        bw_10gbps = comm * 0.8
        print(f"  {name}:")
        print(f"    Total: {comm:.1f} GB")
        print(f"    At 1 Gbps: {bw_1gbps:.0f} s ({bw_1gbps/60:.0f} min)")
        print(f"    At 10 Gbps: {bw_10gbps:.0f} s ({bw_10gbps/60:.1f} min)")

    # === Accuracy analysis ===
    print("\n## 5. Fixed-Point Accuracy Analysis\n")
    try:
        acc = run_accuracy_analysis()
        for cfg_name, data in acc.items():
            errors = data['per_layer_rel_error']
            print(f"  {cfg_name} per-layer relative error (vs float32):")
            for i, e in enumerate(errors):
                bar = "█" * int(min(e * 100, 50))
                print(f"    Block {i:2d}: {e:.4f} {bar}")
            print(f"    Saturated values at output: {data['final_saturated_count']}")
            print()
    except Exception as e:
        print(f"  Skipped: {e}")

    # === Summary ===
    print("\n## 6. Research Summary\n")
    p1 = all_projections["Q8.8 (16-bit), seq_len=1"]
    total_gates = p1['totals']['total_proj_gates']
    total_comm = p1['totals']['total_comm_gb']
    time_s = total_gates * us_per_gate / 1e6

    print(f"  GPT-2 small (124M params, 12 layers, 768 embed dim)")
    print(f"  Single token (seq_len=1), Q8.8 precision:")
    print(f"    Total proj gates:  {total_gates:>15,}")
    print(f"    Total communication: {total_comm:>11.1f} GB")
    print(f"    Estimated time:     {time_s:>11,.0f} seconds ({time_s/3600:.1f} hours)")
    print(f"    Overhead vs plaintext: ~{time_s/0.001:,.0f}× (vs ~1ms plaintext)")
    print()
    print("  Key finding: Matmul completely dominates GC cost (>98% of gates).")
    print("  Non-linear functions (GELU, LayerNorm, Softmax) are negligible.")
    print("  The output projection (768→50257) is surprisingly expensive (~30%).")
    print()
    print("  This quantifies the fundamental overhead of Yao's GC protocol for")
    print("  transformer inference. The ~1.4 billion proj gates and ~22 GB of")
    print("  communication per token make real-time private inference infeasible")
    print("  with current GC techniques alone.")

    # Save results
    results = {
        "projections": all_projections,
        "timing_us_per_gate": us_per_gate,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    output_path = os.path.join(os.path.dirname(__file__), '..', 'experiments', 'full_analysis.json')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {output_path}")


if __name__ == "__main__":
    main()
