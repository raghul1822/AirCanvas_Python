import math

import pytest

from aircanvas.stroke import Stroke
from aircanvas.transform import centroid, rotate_all, scale_all, translate_all


def make(points: list[tuple[float, float]]) -> Stroke:
    return Stroke(color=(255, 0, 0), thickness=4, points=list(points))


def test_add_point_fills_gaps_when_moving_fast() -> None:
    stroke = Stroke(color=(0, 0, 0), thickness=4)
    stroke.add_point((0, 0))
    stroke.add_point((40, 0), max_step=8)
    # start point plus five interpolated points (8, 16, 24, 32, 40)
    assert len(stroke.points) == 6
    assert stroke.points[-1] == pytest.approx((40.0, 0.0))


def test_translate_moves_every_point() -> None:
    stroke = make([(0, 0), (10, 5)])
    stroke.translate(3, -2)
    assert stroke.points == [(3, -2), (13, 3)]


def test_rotation_preserves_distance_from_center() -> None:
    stroke = make([(10, 0), (0, 10)])
    before = [math.hypot(x, y) for x, y in stroke.points]
    stroke.rotate(math.pi / 3, (0, 0))
    after = [math.hypot(x, y) for x, y in stroke.points]
    assert after == pytest.approx(before)


def test_repeated_rotation_does_not_drift() -> None:
    stroke = make([(100.0, 0.0)])
    for _ in range(360):
        stroke.rotate(math.pi / 180, (0.0, 0.0))
    assert stroke.points[0] == pytest.approx((100.0, 0.0), abs=1e-6)


def test_scale_about_centroid_keeps_centroid_fixed() -> None:
    strokes = [make([(0.0, 0.0), (10.0, 0.0)]), make([(0.0, 10.0), (10.0, 10.0)])]
    center = centroid(strokes)
    scale_all(strokes, 2.0)
    assert centroid(strokes) == pytest.approx(center)


def test_rotate_all_and_translate_all_apply_to_every_stroke() -> None:
    strokes = [make([(1.0, 0.0)]), make([(0.0, 1.0)])]
    translate_all(strokes, 5, 5)
    rotate_all(strokes, math.pi / 2, center=(5.0, 5.0))
    assert strokes[0].points[0] == pytest.approx((5.0, 6.0))


def test_erase_returns_none_when_nothing_is_hit() -> None:
    assert make([(0, 0), (10, 0)]).erase((100, 100), 5) is None


def test_erase_splits_stroke_around_hit() -> None:
    stroke = make([(i * 10.0, 0.0) for i in range(10)])
    pieces = stroke.erase((50.0, 0.0), 5)
    assert pieces is not None
    assert len(pieces) == 2
    assert pieces[0].points[-1] == (40.0, 0.0)
    assert pieces[1].points[0] == (60.0, 0.0)
