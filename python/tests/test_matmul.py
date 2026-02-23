import numpy as np
import pytest

from garbledgpt.fixed_point import Q8_8, Q16_16, dequantize_array, quantize_array
from garbledgpt.ops.matmul import matmul_fixed


def _reference_matmul_fixed(a: np.ndarray, b: np.ndarray, frac_bits: int) -> np.ndarray:
    m, k = a.shape
    _, n = b.shape
    scale = 1 << frac_bits
    out = np.zeros((m, n), dtype=np.int64)
    for i in range(m):
        for j in range(n):
            acc = int(np.dot(a[i, :], b[:, j]))
            if acc >= 0:
                out[i, j] = (acc + (scale // 2)) // scale
            else:
                out[i, j] = -(((-acc) + (scale // 2)) // scale)
    return out


def test_small_known_matmul():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    b = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
    expected = np.array([[19.0, 22.0], [43.0, 50.0]], dtype=np.float64)

    aq = quantize_array(a, Q8_8)
    bq = quantize_array(b, Q8_8)
    out = matmul_fixed(aq, bq, Q8_8)
    out_f = dequantize_array(out, Q8_8)

    assert np.max(np.abs(out_f - expected)) <= 0.5


@pytest.mark.parametrize("config", [Q8_8, Q16_16])
def test_matrix_vector(config):
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    b = np.array([[1.0], [1.0], [1.0]], dtype=np.float64)
    expected = np.array([[6.0], [15.0]], dtype=np.float64)

    aq = quantize_array(a, config)
    bq = quantize_array(b, config)
    out = matmul_fixed(aq, bq, config)
    out_f = dequantize_array(out, config)

    assert np.max(np.abs(out_f - expected)) <= 0.1


def test_identity_matmul_random_q8_8():
    rng = np.random.default_rng(7)
    a = rng.uniform(-2.0, 2.0, size=(4, 768))
    identity = np.eye(768, dtype=np.float64)

    aq = quantize_array(a, Q8_8)
    iq = quantize_array(identity, Q8_8)
    out = matmul_fixed(aq, iq, Q8_8)
    out_f = dequantize_array(out, Q8_8)

    assert np.max(np.abs(out_f - a)) <= 0.1


@pytest.mark.parametrize(
    "shape,config,rmse_limit",
    [
        ((1, 768, 768), Q8_8, 5.0),
        ((1, 768, 768), Q16_16, 0.1),
        ((1, 768, 2304), Q8_8, None),
        ((1, 768, 3072), Q8_8, None),
    ],
)
def test_gpt2_dimensions(shape, config, rmse_limit):
    m, k, n = shape
    rng = np.random.default_rng(99)
    a = rng.uniform(-2.0, 2.0, size=(m, k))
    b = rng.uniform(-2.0, 2.0, size=(k, n))

    aq = quantize_array(a, config)
    bq = quantize_array(b, config)
    out = matmul_fixed(aq, bq, config)

    assert out.shape == (m, n)

    if rmse_limit is not None:
        out_f = dequantize_array(out, config)
        expected = a @ b
        rmse = float(np.sqrt(np.mean((out_f - expected) ** 2)))
        assert rmse < rmse_limit


def test_cross_language_bit_exact_q8_8():
    a = np.array(
        [
            [256, 512, -256, 128],
            [384, -128, 256, 0],
            [0, 256, 256, -384],
        ],
        dtype=np.int64,
    )
    b = np.array(
        [
            [128, 256, 0, -128, 384],
            [256, 0, 128, 256, -256],
            [0, 384, -256, 128, 0],
            [-128, 128, 384, 0, 256],
        ],
        dtype=np.int64,
    )

    expected = _reference_matmul_fixed(a, b, Q8_8.frac_bits)
    out = matmul_fixed(a, b, Q8_8)
    assert np.array_equal(out, expected)
