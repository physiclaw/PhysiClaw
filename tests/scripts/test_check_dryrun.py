"""The dryrun I/O guards must remain installed for the lifetime of each child."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.slow
def test_global_mock_cleanup_does_not_reenable_camera_or_serial(tmp_path):
    script = dedent(
        """
        import sys
        from pathlib import Path
        from unittest.mock import patch

        import cv2
        import serial
        from scripts.check_dryrun import _install_guard

        original_camera, original_serial = cv2.VideoCapture, serial.Serial
        _install_guard(Path(sys.argv[1]))
        patch.stopall()
        assert cv2.VideoCapture is not original_camera
        assert serial.Serial is not original_serial
        """
    )
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
