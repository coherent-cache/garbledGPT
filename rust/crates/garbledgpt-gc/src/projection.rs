//! Full GPT-2 garbled circuit cost projection.
//!
//! Computes per-operation and total gate counts, communication bytes,
//! and estimated timing for a complete GPT-2 small forward pass.

/// Gate count breakdown for one GPT-2 forward pass (single token, seq_len=1).
#[derive(Debug, Clone)]
pub struct GPT2Projection {
    pub seq_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub vocab_size: usize,
    pub max_pos: usize,
    pub total_bits: u32,
    pub num_primes: usize,

    // Per-operation mul counts (each mul = num_primes proj gates)
    pub embedding_proj_gates: usize,  // Proj gates with large truth tables
    pub pos_embedding_proj_gates: usize,
    pub layernorm_muls_per_block: usize,
    pub attention_matmul_muls_per_block: usize,
    pub softmax_muls_per_block: usize,
    pub feedforward_muls_per_block: usize,
    pub gelu_muls_per_block: usize,
    pub output_proj_muls: usize,

    // Totals
    pub total_proj_gates: usize,
    pub total_comm_bytes: usize,
}

impl GPT2Projection {
    /// Compute the full cost projection for GPT-2 small.
    pub fn gpt2_small(seq_len: usize, total_bits: u32) -> Self {
        let d = 768;
        let n_heads = 12;
        let n_layers = 12;
        let vocab_size = 50257;
        let max_pos = 1024;
        let head_dim = d / n_heads; // 64
        let mlp_dim = 4 * d;       // 3072

        // CRT primes needed for each operation
        let num_primes_d = count_primes_for_k(d, total_bits);
        let num_primes_mlp = count_primes_for_k(mlp_dim, total_bits);
        let num_primes_head = count_primes_for_k(head_dim, total_bits);

        // === Embedding (Phase 2) ===
        // Token embedding: d proj gates, each with vocab_size-entry truth table
        // Each proj gate has truth table size = vocab_size × num_primes entries
        // Communication: d × vocab_size × 16 bytes per CRT prime
        let embedding_proj_gates = d * num_primes_d;
        let embedding_comm = d * vocab_size * 16 * num_primes_d;
        // Positional: d proj gates with max_pos-entry truth tables
        let pos_embedding_proj_gates = d * num_primes_d;
        let pos_comm = d * max_pos * 16 * num_primes_d;

        // === Per-block costs ===
        // LayerNorm (2 per block): 2D + 9 muls each (D variance + 9 rsqrt + D normalize)
        let ln_muls = 2 * d + 9; // per LayerNorm instance
        let layernorm_muls_per_block = 2 * ln_muls; // 2 LayerNorms per block

        // Attention matmuls (per block, seq_len=L):
        // QKV: L × D × 3D muls (but these are proj gates, not mul)
        // Actually matmul uses proj gates directly (weight * activation)
        // Each element of output = K proj gates
        // QKV: L * 3D outputs, each requiring D proj gates = L * 3D * D
        let qkv_proj = seq_len * 3 * d * d;  // proj gates for QKV matmul
        // Attention scores: L * L * head_dim per head, 12 heads
        // For L=1: 1 * 1 * 64 * 12 = 768 — trivial
        let score_proj = seq_len * seq_len * head_dim * n_heads;
        // Value aggregation: L * head_dim * L per head, 12 heads
        let value_proj = seq_len * head_dim * seq_len * n_heads;
        // Output projection: L * D * D
        let out_proj = seq_len * d * d;

        // These proj gates use different CRT primes based on inner dimension
        let attention_matmul_proj_gates = qkv_proj * num_primes_d
            + score_proj * num_primes_head
            + value_proj * num_primes_head  // Note: softmax output has limited range
            + out_proj * num_primes_d;

        // Softmax per head per position (L elements)
        // For L=1: no computation
        // For L>1: (4L + 6) muls per softmax, 12 heads, L positions
        let softmax_muls = if seq_len <= 1 {
            0
        } else {
            let per_softmax = 4 * seq_len + 6;
            per_softmax * n_heads * seq_len
        };

        // Feed-forward matmuls:
        // Expand: L * D * 4D proj gates
        let ff_expand_proj = seq_len * d * mlp_dim;
        // Project: L * 4D * D proj gates
        let ff_project_proj = seq_len * mlp_dim * d;
        let feedforward_proj_gates = ff_expand_proj * num_primes_d
            + ff_project_proj * num_primes_mlp;

        // GELU: 3072 elements × 2 muls (degree-2 minimax Horner) per position
        let gelu_muls = seq_len * mlp_dim * 2;

        // === Output projection (final) ===
        // (L, 768) @ (768, 50257) — but inner dim = 768
        let output_proj_gates = seq_len * d * vocab_size;
        let output_proj_proj_gates = output_proj_gates * num_primes_d;

        // === Total proj gates ===
        let per_block_proj = attention_matmul_proj_gates
            + (softmax_muls + layernorm_muls_per_block + gelu_muls) * num_primes_d
            + feedforward_proj_gates;
        let total_proj_gates = embedding_proj_gates
            + pos_embedding_proj_gates
            + n_layers * per_block_proj
            + output_proj_proj_gates;

        // Communication estimate: each proj gate sends a truth table of size q
        // (the CRT prime modulus) × 16 bytes per entry. Average bytes per proj gate =
        // avg(primes) × 16. For primes [3..37] (11 primes): sum=195, avg≈17.7 → ~283 bytes/gate.
        // For primes [3..41] (12 primes): sum=236, avg≈19.7 → ~315 bytes/gate.
        fn avg_comm_per_proj_gate(num_primes: usize) -> usize {
            const PRIMES: [usize; 21] = [
                2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31,
                37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
            ];
            // Each proj gate for prime p sends (p-1) ciphertexts × 16 bytes.
            // (Confirmed by inspecting swanky garbler.rs: gate = vec![Block::default(); q_in - 1])
            let sum_pm1: usize = PRIMES[..num_primes].iter().map(|&p| p - 1).sum();
            (sum_pm1 * 16) / num_primes
        }
        let bytes_per_gate_d = avg_comm_per_proj_gate(num_primes_d);
        let bytes_per_gate_mlp = avg_comm_per_proj_gate(num_primes_mlp);
        let bytes_per_gate_head = avg_comm_per_proj_gate(num_primes_head);

        // Per-block communication
        let attn_comm = qkv_proj * num_primes_d * bytes_per_gate_d
            + score_proj * num_primes_head * bytes_per_gate_head
            + value_proj * num_primes_head * bytes_per_gate_head
            + out_proj * num_primes_d * bytes_per_gate_d;
        let ln_comm = layernorm_muls_per_block * num_primes_d * bytes_per_gate_d;
        let sm_comm = softmax_muls * num_primes_d * bytes_per_gate_d;
        let gelu_comm = gelu_muls * num_primes_d * bytes_per_gate_d;
        let ff_comm = ff_expand_proj * num_primes_d * bytes_per_gate_d
            + ff_project_proj * num_primes_mlp * bytes_per_gate_mlp;
        let block_comm = attn_comm + ln_comm + sm_comm + gelu_comm + ff_comm;

        let output_comm = output_proj_proj_gates * bytes_per_gate_d;
        let total_comm = embedding_comm + pos_comm + n_layers * block_comm + output_comm;

        Self {
            seq_len,
            d_model: d,
            n_heads,
            n_layers,
            vocab_size,
            max_pos,
            total_bits,
            num_primes: num_primes_d,
            embedding_proj_gates,
            pos_embedding_proj_gates,
            layernorm_muls_per_block,
            attention_matmul_muls_per_block: attention_matmul_proj_gates / num_primes_d,
            softmax_muls_per_block: softmax_muls,
            feedforward_muls_per_block: feedforward_proj_gates / num_primes_d,
            gelu_muls_per_block: gelu_muls,
            output_proj_muls: output_proj_gates,
            total_proj_gates,
            total_comm_bytes: total_comm,
        }
    }

    pub fn print_summary(&self) {
        println!("=== GPT-2 Small GC Cost Projection ===");
        println!("seq_len={}, total_bits={}, num_primes={}", self.seq_len, self.total_bits, self.num_primes);
        println!();
        println!("Per-block costs (proj gates):");
        println!("  LayerNorm (×2):    {} muls → {} proj gates",
                 self.layernorm_muls_per_block, self.layernorm_muls_per_block * self.num_primes);
        println!("  Attention matmuls: {} proj gates", self.attention_matmul_muls_per_block * self.num_primes);
        println!("  Softmax:           {} muls → {} proj gates",
                 self.softmax_muls_per_block, self.softmax_muls_per_block * self.num_primes);
        println!("  GELU:              {} muls → {} proj gates",
                 self.gelu_muls_per_block, self.gelu_muls_per_block * self.num_primes);
        println!("  FF matmuls:        {} proj gates", self.feedforward_muls_per_block * self.num_primes);
        println!();
        println!("One-time costs:");
        println!("  Token embedding:   {} proj gates", self.embedding_proj_gates);
        println!("  Pos embedding:     {} proj gates", self.pos_embedding_proj_gates);
        println!("  Output projection: {} proj gates", self.output_proj_muls * self.num_primes);
        println!();
        println!("TOTAL: {} proj gates", self.total_proj_gates);
        println!("TOTAL communication: {:.2} GB", self.total_comm_bytes as f64 / 1e9);
    }
}

fn count_primes_for_k(k: usize, total_bits: u32) -> usize {
    let max_val = (1_u128 << (total_bits - 1)) - 1;
    let target = 2 * (k as u128) * max_val * max_val;

    const PRIMES: [u128; 21] = [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31,
        37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
    ];

    let mut product: u128 = 1;
    for (i, &p) in PRIMES.iter().enumerate() {
        product = product.saturating_mul(p);
        if product > target {
            return i + 1;
        }
    }
    panic!("need more primes for k={}, total_bits={}", k, total_bits);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_projection_q8_8() {
        let proj = GPT2Projection::gpt2_small(1, 16);
        assert!(proj.total_proj_gates > 0);
        assert!(proj.total_comm_bytes > 0);
        println!();
        proj.print_summary();
    }

    #[test]
    fn gpt2_projection_seq4() {
        let proj = GPT2Projection::gpt2_small(4, 16);
        // With seq_len=4, softmax should have non-zero cost
        assert!(proj.softmax_muls_per_block > 0);
        println!();
        proj.print_summary();
    }
}
