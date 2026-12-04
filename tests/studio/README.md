# Studio tests

Run the Python server/session tests with `uv run pytest tests/studio`.

From the repository root, `make test-ui` runs all `test_*_ui.cjs` files
under `tests/`. It requires Node.js 22 or later and no npm packages.

The Studio suite executes the complete script from `studio.html` with
deterministic DOM, HTTP and timer boundaries. It exercises user events and
checks submitted requests, field values, cursor position and disabled controls.
Follow the behavioral-testing conventions in [TEST.md](../TEST.md).

The DOM double does not model browser layout, focus or pointer capture. Check
those in a real browser against a local mock Studio session when changing them.
