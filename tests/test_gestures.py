import pytest

from aircanvas.gestures import Gesture, GestureDetector

Landmark = tuple[float, float, float]


def make_hand(extended: frozenset[str] = frozenset(), *, pinch: bool = False) -> list[Landmark]:
    """Build 21 synthetic landmarks. Extended fingers reach farther from the wrist than PIP."""
    lms: list[Landmark] = [(0.0, 0.0, 0.0)] * 21
    lms[9] = (50.0, 0.0, 0.0)  # middle knuckle sets the hand scale to 50 px
    columns = {"index": 0.0, "middle": 10.0, "ring": 20.0, "pinky": 30.0}
    chains = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    for name, (_, pip, _, tip) in chains.items():
        x = columns[name]
        lms[pip] = (x, 60.0, 0.0)
        lms[tip] = (x, 100.0 if name in extended else 40.0, 0.0)
    lms[3] = (-20.0, 20.0, 0.0)
    lms[4] = (-30.0, 0.0, 0.0)
    if pinch:
        lms[4] = (lms[8][0] + 2.0, lms[8][1], 0.0)
    return lms


@pytest.fixture
def detector() -> GestureDetector:
    return GestureDetector(pinch_threshold=0.35)


def test_index_only_is_draw(detector: GestureDetector) -> None:
    assert detector.classify_drawing(make_hand(frozenset({"index"}))) is Gesture.DRAW


def test_pinch_is_erase(detector: GestureDetector) -> None:
    hand = make_hand(frozenset({"index"}), pinch=True)
    assert detector.classify_drawing(hand) is Gesture.ERASE


def test_all_folded_is_clear(detector: GestureDetector) -> None:
    assert detector.classify_drawing(make_hand()) is Gesture.CLEAR


def test_middle_finger_alone_is_none(detector: GestureDetector) -> None:
    assert detector.classify_drawing(make_hand(frozenset({"middle"}))) is Gesture.NONE


def test_two_fingers_is_move(detector: GestureDetector) -> None:
    assert detector.classify_control(make_hand(frozenset({"index", "middle"}))) is Gesture.MOVE


def test_pinch_on_control_hand_is_scale(detector: GestureDetector) -> None:
    hand = make_hand(frozenset({"index"}), pinch=True)
    assert detector.classify_control(hand) is Gesture.SCALE


def test_open_palm_is_rotate(detector: GestureDetector) -> None:
    hand = make_hand(frozenset({"index", "middle", "ring", "pinky"}))
    assert detector.classify_control(hand) is Gesture.ROTATE


def test_palm_angle_for_horizontal_hand(detector: GestureDetector) -> None:
    assert detector.palm_angle(make_hand()) == pytest.approx(0.0)


def test_short_landmark_list_is_ignored(detector: GestureDetector) -> None:
    assert detector.classify_drawing([(0.0, 0.0, 0.0)] * 5) is Gesture.NONE
