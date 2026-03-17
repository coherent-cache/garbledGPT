import numpy as np

from garbledgpt.fixed_point import FixedPointConfig, _bounds


def embedding_lookup(token_ids: np.ndarray, embed_table: np.ndarray) -> np.ndarray:
    """Look up token embeddings. No arithmetic — just array indexing.
    token_ids: (L,) int, embed_table: (V, D) int64 -> (L, D) int64.
    """
    return np.asarray(embed_table[token_ids], dtype=np.int64)


def add_embeddings(
    tok_embed: np.ndarray, pos_embed: np.ndarray, config: FixedPointConfig
) -> np.ndarray:
    """Add token + positional embeddings with saturation.
    Both (L, D) int64 -> (L, D) int64.
    """
    result = tok_embed.astype(np.int64) + pos_embed.astype(np.int64)
    min_f, max_f = _bounds(config)
    return np.clip(result, min_f, max_f)


def embed(
    token_ids: np.ndarray,
    positions: np.ndarray,
    token_table: np.ndarray,
    pos_table: np.ndarray,
    config: FixedPointConfig,
) -> np.ndarray:
    """Full embedding: token lookup + positional lookup + saturating add.
    token_ids: (L,) int, positions: (L,) int
    token_table: (V, D) int64, pos_table: (max_pos, D) int64
    Returns: (L, D) int64
    """
    tok = embedding_lookup(token_ids, token_table)
    pos = embedding_lookup(positions, pos_table)
    return add_embeddings(tok, pos, config)
