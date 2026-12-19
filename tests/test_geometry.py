import pytest

from aircanvas.geometry import distance, interpolate, midpoint


def test_distance_is_euclidean() -> None:
    assert distance((0, 0), (3, 4)) == pytest.approx(5.0)


def test_midpoint() -> None:
    assert midpoint((0, 0), (10, 4)) == (5.0, 2.0)


def test_interpolate_short_gap_returns_end_only() -> None:
    assert interpolate((0.0, 0.0), (3.0, 0.0), max_step=8) == [(3.0, 0.0)]


def test_interpolate_respects_max_step_and_reaches_target() -> None:
    points = interpolate((0.0, 0.0), (100.0, 0.0), max_step=8)
    chain = [(0.0, 0.0), *points]
    assert points[-1] == pytest.approx((100.0, 0.0))
    assert all(distance(a, b) <= 8 + 1e-9 for a, b in zip(chain, chain[1:]))


def test_interpolate_rejects_non_positive_step() -> None:
    with pytest.raises(ValueError):
        interpolate((0.0, 0.0), (1.0, 1.0), max_step=0)
