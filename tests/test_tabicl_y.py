"""The target transform of half of TabICLv2's members, without loading the model."""
import numpy as np
import pytest

pytest.importorskip("tabpfn")

from common.adapters import tabicl_y


@pytest.fixture
def fitted():
    z = np.random.default_rng(0).pareto(1.5, 2000)
    z = (z - z.mean()) / z.std()
    return z, tabicl_y.power_transform().fit(z.reshape(-1, 1))


def test_members_come_back_to_the_scale_of_the_target(fitted):
    z, t = fitted
    q = np.quantile(z, [0.5, 0.9, 0.99]).reshape(1, -1)
    qt = t.transform(q.reshape(-1, 1)).reshape(q.shape)
    out = tabicl_y.average([(q, False), (qt, True)], t)
    assert np.allclose(out, q, rtol=1e-5)
    assert tabicl_y.LAST == {"broken": 0.0, "transformed": 1, "members": 2}


def test_a_value_outside_the_range_is_left_out(fitted):
    z, t = fitted
    q = np.array([[0.1, 0.2]])
    out = tabicl_y.average([(q, False), (np.array([[1e6, 0.0]]), True)], t)
    assert out[0, 0] == q[0, 0]
    assert tabicl_y.LAST["broken"] == 0.5


def test_no_transformed_member_is_a_plain_mean(fitted):
    a, b = np.random.default_rng(1).normal(size=(2, 5, 3))
    assert np.array_equal(tabicl_y.average([(a, False), (b, False)], fitted[1]),
                          np.mean([a, b], axis=0))


def test_a_strict_filter_does_not_stop_the_inverse(fitted):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=RuntimeWarning)
        out = tabicl_y.average([(np.zeros((1, 2)), False),
                                (np.array([[1e6, 0.0]]), True)], fitted[1])
    assert np.isfinite(out).all()
