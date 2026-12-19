from aircanvas.filters import OneEuroFilter, PointFilter


def test_constant_input_passes_through() -> None:
    f = PointFilter(min_cutoff=0.4, beta=0.04)
    out = (0, 0)
    for _ in range(50):
        out = f((200, 300), dt=1 / 30)
    assert out == (200, 300)


def test_filter_reduces_jitter() -> None:
    f = OneEuroFilter(min_cutoff=0.5, beta=0.0)
    raw = [100 + (5 if i % 2 else -5) for i in range(200)]
    filtered = [f(x, dt=1 / 30) for x in raw]
    assert max(filtered[100:]) - min(filtered[100:]) < max(raw[100:]) - min(raw[100:])


def test_reset_forgets_history() -> None:
    f = PointFilter(min_cutoff=0.4, beta=0.04)
    f((0, 0), dt=1 / 30)
    f.reset()
    assert f((500, 500), dt=1 / 30) == (500, 500)
