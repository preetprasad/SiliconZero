import numpy as np
import pytest
from siliconzero.physics import Optics, aerial, develop, etch_proxy, metrics
from siliconzero.experiment import Episode, sample, train, rollout

def test_uniform_clear():
    np.testing.assert_allclose(aerial(np.ones((32, 32)), 100), 1)

def test_uniform_dark():
    np.testing.assert_allclose(aerial(np.zeros((32, 32))), 0)

def test_coherent_frequency_cutoff():
    m = np.tile(np.arange(32) % 2, (32, 1))
    np.testing.assert_allclose(aerial(m), .25)

def test_energy_nonincrease():
    m = np.random.default_rng(0).random((32, 32))
    assert aerial(m).sum() <= (m*m).sum() + 1e-10

def test_translation_equivariance():
    _, t, _, _ = sample(2)
    np.testing.assert_allclose(aerial(np.roll(t, 2, axis=0)), np.roll(aerial(t), 2, axis=0), atol=1e-12)

def test_monotone_threshold():
    i = np.linspace(0, 1, 100).reshape(10, 10)
    assert not np.any(develop(i, .8) & ~develop(i, 1.2))

def test_bias_monotone():
    t = np.zeros((10, 10), bool); t[3:7, 3:7] = True
    assert etch_proxy(t, -1).sum() < t.sum() < etch_proxy(t, 1).sum()

def test_exact_metrics():
    a = np.array([[1, 0], [1, 0]])
    b = np.array([[1, 1], [0, 0]])
    assert metrics(a, b) == {'iou': 1/3, 'mismatch_pixels': 2, 'missing_pixels': 1, 'extra_pixels': 1}

def test_reproducibility():
    a, b = sample(42), sample(42)
    assert a[0] == b[0] and a[3] == b[3]
    np.testing.assert_array_equal(a[1], b[1]); np.testing.assert_array_equal(a[2], b[2])

def test_state_and_termination():
    e = Episode(0)
    assert e.observe()[0] == 0
    s, r, done = e.step(2)
    assert s[0] == 1 and r == 0 and not done
    s, r, done = e.step(1)
    assert s is None and 0 <= r <= 1 and done
    with pytest.raises(RuntimeError): e.step(1)

def test_reject_bad_params():
    with pytest.raises(ValueError): Optics(pixel_nm=1000)
    with pytest.raises(ValueError): aerial([[2]])
    with pytest.raises(ValueError): develop([[1]], 0)
    with pytest.raises(ValueError): etch_proxy([[1]], 2)

def test_rl_smoke():
    p = train(3, 40)
    assert 0 <= rollout(10000, p) <= 1
