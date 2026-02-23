import numpy as np
import pytest

from garbledgpt.fixed_point import (
    Q8_8,
    Q16_16,
    dequantize,
    dequantize_array,
    fixed_dot,
    fixed_mul,
    quantize,
    quantize_array,
)


def test_round_trip_q8_8():
    values = [0.0, 1.0, -1.0, 0.5, -0.5, 127.0, -128.0, 0.00390625]
    reconstructed = [dequantize(quantize(v, Q8_8), Q8_8) for v in values]
    max_error = max(abs(a - b) for a, b in zip(values, reconstructed))
    assert max_error <= 1.0 / 256.0


def test_round_trip_q16_16():
    values = [0.0, 1.0, -1.0, 0.5, -0.5, 127.0, -128.0, 0.00390625]
    reconstructed = [dequantize(quantize(v, Q16_16), Q16_16) for v in values]
    max_error = max(abs(a - b) for a, b in zip(values, reconstructed))
    assert max_error <= 1.0 / 65536.0


def test_known_q8_8_quantized_values():
    values = [0.0, 1.0, -1.0, 0.5, -0.5, 127.0, -128.0, 0.00390625]
    expected = [0, 256, -256, 128, -128, 32512, -32768, 1]
    observed = [quantize(v, Q8_8) for v in values]
    assert observed == expected


def test_q8_8_saturation():
    qmax = (1 << (Q8_8.total_bits - 1)) - 1
    qmin = -(1 << (Q8_8.total_bits - 1))

    assert quantize(200.0, Q8_8) == qmax
    assert quantize(128.0, Q8_8) == qmax
    assert quantize(-200.0, Q8_8) == qmin
    assert quantize(-128.5, Q8_8) == qmin


def test_multiplication_precision():
    a = quantize(3.5, Q8_8)
    b = quantize(2.0, Q8_8)
    c = fixed_mul(a, b, Q8_8)
    assert dequantize(c, Q8_8) == pytest.approx(7.0, abs=1.0 / 256.0)

    d = quantize(-1.5, Q8_8)
    e = quantize(4.0, Q8_8)
    f = fixed_mul(d, e, Q8_8)
    assert dequantize(f, Q8_8) == pytest.approx(-6.0, abs=1.0 / 256.0)


def test_dot_product_accumulation_int64_no_overflow():
    n = 768
    a = np.full(n, quantize(1.0, Q16_16), dtype=np.int64)
    b = np.full(n, quantize(1.0, Q16_16), dtype=np.int64)

    dot_fixed = fixed_dot(a, b, Q16_16)
    dot_float = dequantize(dot_fixed, Q16_16)
    assert dot_float == pytest.approx(768.0, rel=1e-9)


def test_array_quantization_rmse():
    rng = np.random.default_rng(42)
    arr = rng.uniform(-10.0, 10.0, size=1000)

    q88 = quantize_array(arr, Q8_8)
    dq88 = dequantize_array(q88, Q8_8)
    rmse88 = float(np.sqrt(np.mean((arr - dq88) ** 2)))
    assert rmse88 < 0.01

    q1616 = quantize_array(arr, Q16_16)
    dq1616 = dequantize_array(q1616, Q16_16)
    rmse1616 = float(np.sqrt(np.mean((arr - dq1616) ** 2)))
    assert rmse1616 < 0.0001
