from pathlib import Path

import cv2

from aircanvas.canvas import Canvas
from aircanvas.stroke import Stroke


def _line(y: float = 10.0) -> Stroke:
    return Stroke(color=(255, 255, 255), thickness=4, points=[(10.0, y), (20.0, y)])


def test_undo_then_redo_round_trip() -> None:
    canvas = Canvas(100, 100)
    canvas.snapshot()
    canvas.add_stroke(_line())
    assert canvas.undo()
    assert canvas.strokes == []
    assert canvas.redo()
    assert len(canvas.strokes) == 1


def test_new_action_clears_redo_history() -> None:
    canvas = Canvas(100, 100)
    canvas.snapshot()
    canvas.add_stroke(_line())
    canvas.undo()
    canvas.snapshot()
    assert not canvas.redo()


def test_undo_history_is_bounded() -> None:
    canvas = Canvas(100, 100, max_history=3)
    for _ in range(10):
        canvas.snapshot()
    assert sum([canvas.undo(), canvas.undo(), canvas.undo(), canvas.undo()]) == 3


def test_clear_on_empty_canvas_is_noop() -> None:
    assert Canvas(10, 10).clear() is False


def test_erase_at_removes_points_and_reports_change() -> None:
    canvas = Canvas(100, 100)
    canvas.add_stroke(
        Stroke(color=(255, 0, 0), thickness=4, points=[(10.0, 10.0), (20.0, 10.0), (30.0, 10.0)])
    )
    assert canvas.erase_at((20.0, 10.0), 3) is True
    remaining = [pt for stroke in canvas.strokes for pt in stroke.points]
    assert (20.0, 10.0) not in remaining
    assert canvas.erase_at((90.0, 90.0), 3) is False


def test_export_png_is_transparent_except_on_ink(tmp_path: Path) -> None:
    canvas = Canvas(64, 64)
    canvas.add_stroke(Stroke(color=(0, 0, 255), thickness=4, points=[(8.0, 32.0), (56.0, 32.0)]))
    path = tmp_path / "nested" / "drawing.png"
    assert canvas.export_png(path)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert image is not None
    assert image.shape == (64, 64, 4)
    assert image[0, 0, 3] == 0
    assert image[32, 32, 3] == 255
