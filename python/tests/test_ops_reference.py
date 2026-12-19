"""Checks on the NumPy reference operators, independent of the C++ engine."""
import numpy as np
import pytest

from lumen_ref import ops


def test_softmax_is_a_distribution():
    x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
    p = ops.softmax(x)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(p > 0)
    assert p[0, 2] == pytest.approx(0.66524094, abs=1e-6)  # e^3 / sum(e^1..e^3)


def test_softmax_does_not_overflow():
    x = np.array([[1000.0, 1001.0], [0.0, 0.0]], dtype=np.float32)
    p = ops.softmax(x)
    assert np.isfinite(p).all()
    assert p[0, 1] == pytest.approx(0.7310586, abs=1e-6)


def test_layer_norm_has_zero_mean_unit_variance():
    rng = np.random.default_rng(0)
    x = (rng.normal(size=(4, 16)) * 5 + 3).astype(np.float32)
    g = np.ones(16, dtype=np.float32)
    b = np.zeros(16, dtype=np.float32)
    y = ops.layer_norm(x, g, b)
    assert np.allclose(y.mean(axis=1), 0.0, atol=1e-5)
    assert np.allclose(y.var(axis=1), 1.0, atol=1e-3)


def test_gelu_reference_values():
    assert ops.gelu(np.array([0.0], dtype=np.float32))[0] == pytest.approx(0.0, abs=1e-7)
    assert ops.gelu(np.array([1.0], dtype=np.float32))[0] == pytest.approx(0.8413447, abs=5e-4)
    assert ops.gelu(np.array([-1.0], dtype=np.float32))[0] == pytest.approx(-0.1586553, abs=5e-4)


def test_cross_entropy_uniform_logits():
    z = np.zeros((1, 5), dtype=np.float32)
    loss, grad, acc = ops.cross_entropy(z, np.array([2]))
    assert loss == pytest.approx(np.log(5.0), abs=1e-6)
    assert grad[0, 2] == pytest.approx(0.2 - 1.0, abs=1e-6)
    assert grad.sum() == pytest.approx(0.0, abs=1e-6)


def test_attention_weights_sum_to_one():
    rng = np.random.default_rng(1)
    q, k, v = (rng.normal(size=(3, 4)).astype(np.float32) for _ in range(3))
    out, p = ops.attention(q, k, v)
    assert out.shape == (3, 4)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)


def test_attention_scaling_controls_logit_variance():
    """The 1/sqrt(d_k) factor keeps scores ~N(0,1) for unit-variance inputs."""
    rng = np.random.default_rng(2)
    d = 64
    q = rng.normal(size=(8, d)).astype(np.float32)
    k = rng.normal(size=(8, d)).astype(np.float32)
    scaled = (q @ k.T) / np.sqrt(d)
    unscaled = q @ k.T
    assert scaled.std() == pytest.approx(1.0, abs=0.35)
    assert unscaled.std() > 5 * scaled.std()
