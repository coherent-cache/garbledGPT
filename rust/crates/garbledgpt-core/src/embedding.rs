use crate::fixed_point::FixedPointConfig;

/// Look up embeddings by index. embed_table is (V * D) row-major, returns D elements.
pub fn embedding_lookup(token_id: usize, embed_table: &[i64], d: usize) -> Vec<i64> {
    let start = token_id * d;
    embed_table[start..start + d].to_vec()
}

/// Add token + positional embeddings with saturation.
pub fn add_embeddings(tok: &[i64], pos: &[i64], config: &FixedPointConfig) -> Vec<i64> {
    assert_eq!(tok.len(), pos.len());
    let min_fixed = -(1_i64 << (config.total_bits - 1));
    let max_fixed = (1_i64 << (config.total_bits - 1)) - 1;
    tok.iter()
        .zip(pos.iter())
        .map(|(&t, &p)| (t as i128 + p as i128).clamp(min_fixed as i128, max_fixed as i128) as i64)
        .collect()
}

/// Full embedding: token lookup + positional lookup + saturating add.
pub fn embed(
    token_id: usize,
    position: usize,
    token_table: &[i64],
    pos_table: &[i64],
    d: usize,
    config: &FixedPointConfig,
) -> Vec<i64> {
    let tok = embedding_lookup(token_id, token_table, d);
    let pos = embedding_lookup(position, pos_table, d);
    add_embeddings(&tok, &pos, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{float_to_fixed, fixed_to_float, Q8_8};

    #[test]
    fn lookup_returns_correct_row() {
        let table: Vec<i64> = (0..12).collect(); // 3 rows x 4 cols
        assert_eq!(embedding_lookup(0, &table, 4), vec![0, 1, 2, 3]);
        assert_eq!(embedding_lookup(1, &table, 4), vec![4, 5, 6, 7]);
        assert_eq!(embedding_lookup(2, &table, 4), vec![8, 9, 10, 11]);
    }

    #[test]
    fn add_embeddings_saturates() {
        let max_val = (1_i64 << (Q8_8.total_bits - 1)) - 1;
        let tok = vec![max_val, 0];
        let pos = vec![100, -100];
        let result = add_embeddings(&tok, &pos, &Q8_8);
        assert_eq!(result[0], max_val); // saturated
        assert_eq!(result[1], -100);
    }

    #[test]
    fn embed_combines_token_and_pos() {
        let tok_table = vec![
            float_to_fixed(1.0, &Q8_8), float_to_fixed(2.0, &Q8_8),
            float_to_fixed(3.0, &Q8_8), float_to_fixed(4.0, &Q8_8),
        ];
        let pos_table = vec![
            float_to_fixed(0.1, &Q8_8), float_to_fixed(0.2, &Q8_8),
            float_to_fixed(0.3, &Q8_8), float_to_fixed(0.4, &Q8_8),
        ];
        let result = embed(1, 0, &tok_table, &pos_table, 2, &Q8_8);
        // token[1] = [3.0, 4.0], pos[0] = [0.1, 0.2] => ~[3.1, 4.2]
        assert!((fixed_to_float(result[0], &Q8_8) - 3.1).abs() < 0.02);
        assert!((fixed_to_float(result[1], &Q8_8) - 4.2).abs() < 0.02);
    }
}
