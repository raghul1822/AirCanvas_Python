# AirCanvas

Draw in the air with your webcam. AirCanvas tracks your hands with MediaPipe and turns
your index finger into a paintbrush. Gestures on your other hand move, scale and rotate
the whole drawing.

## Features

- **Drawing:** index finger draws in the active colour and brush size, with One Euro
  smoothing and interpolation for fast strokes.
- **Erasing:** pinch thumb and index finger to erase. Strokes split around the eraser.
- **Clearing:** hold a fist for 1.5 seconds to clear the canvas.
- **Transforms:** the control hand moves, scales and rotates every stroke.
- **Undo and redo:** up to 50 steps, covering drawing, erasing, clearing and transforms.
- **Export:** save a transparent, full-resolution PNG.
- **HUD:** colour palette, brush sizes, action buttons, live gesture status and sound effects.

## Requirements

- Python 3.10 or newer (3.12 is pinned for development)
- A webcam
- [uv](https://docs.astral.sh/uv/) for installing and running the project

## Installation

```bash
git clone https://github.com/<your-user>/aircanvas.git
cd aircanvas
uv sync
```

`uv sync` creates `.venv`, installs the locked dependencies from `uv.lock`, and installs
AirCanvas in editable mode.

## Usage

```bash
uv run aircanvas
```

Options:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--camera INDEX` | `0` | Camera to open. Falls back to indices 0–3 if it is unavailable. |
| `--width PIXELS` | `1280` | Requested capture width. |
| `--height PIXELS` | `720` | Requested capture height. |
| `--mute` | off | Disable sound effects. |
| `--output-dir PATH` | `./outputs` | Where exported PNGs are saved. |
| `-v`, `--verbose` | off | Debug logging. |

## Gestures

**Drawing hand (right side of the frame)**

| Gesture | Action |
| :--- | :--- |
| Index finger up | Draw |
| Thumb and index pinched | Erase |
| Fist, held 1.5 s | Clear canvas |
| Fingertip in the top header | Select colours, sizes and buttons |

**Control hand (left side of the frame)**

| Gesture | Action |
| :--- | :--- |
| Index and middle fingers up | Move the drawing |
| Thumb and index pinched | Scale the drawing |
| Open palm | Rotate the drawing |

## Keyboard shortcuts

| Key | Action |
| :--- | :--- |
| `Z` | Undo |
| `Y` | Redo |
| `C` | Clear canvas |
| `S` | Save PNG |
| `ESC` | Quit |

## Development

```bash
uv run pytest            # unit tests (no camera needed)
uv run ruff check .      # lint
uv run ruff format .     # format
uv run mypy              # type check
```

### Project layout

```
aircanvas/
├── pyproject.toml          # metadata, dependencies, tool configuration
├── uv.lock                 # exact dependency versions
├── src/aircanvas/
│   ├── app.py              # main loop and gesture state machine
│   ├── cli.py              # command-line entry point
│   ├── config.py           # Config dataclass and colour constants
│   ├── camera.py           # threaded webcam capture
│   ├── hand_tracker.py     # the only module that imports mediapipe
│   ├── gestures.py         # landmark -> gesture classification
│   ├── filters.py          # One Euro filter for landmark smoothing
│   ├── geometry.py         # distance, midpoint, interpolation
│   ├── stroke.py           # stroke geometry and rendering
│   ├── transform.py        # whole-drawing translate, scale, rotate
│   ├── canvas.py           # strokes, undo/redo, PNG export
│   ├── ui.py               # HUD rendering and hit testing
│   └── audio.py            # synthesized sound effects
├── tests/                  # unit tests for the pure-logic modules
└── .github/workflows/ci.yml
```

### Notes

- The tracker uses MediaPipe's `solutions` API, which is legacy. The version is pinned in
  `uv.lock`. All MediaPipe calls live in `hand_tracker.py`, so a migration to the Tasks
  API touches one file.
- Tests cover the pure logic: geometry, filters, strokes, canvas and gestures. The camera,
  window and audio are not covered by automated tests and need manual checks.

## License

MIT. See [LICENSE](LICENSE).
