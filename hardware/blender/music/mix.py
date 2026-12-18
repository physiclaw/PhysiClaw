"""Mix the stereo score, master it and encode a frame-aligned FLAC."""

import math
import subprocess
from pathlib import Path

import numpy as np

from hardware.blender.chapters import FPS, SAMPLE_RATE
from hardware.blender.music.score import Score
from hardware.blender.music.synthesis import (
    Audio,
    decay,
    filter_audio,
    noise,
    signal,
    smooth,
    time_axis,
)


def _reverb(mix: Audio, room: Audio) -> None:
    """Short early reflections and a soft stereo tail behind the keys."""
    t = time_axis(2.32)
    chunk = SAMPLE_RATE * 33
    for channel in (0, 1):
        impulse = (
            noise(t, 480 + channel, [220, 5900])
            * decay(t / 0.376)
            * smooth(t, 0.015, 0.044)
        )
        impulse = impulse / np.linalg.norm(impulse) * 0.68
        taps = (
            (0.029, 0.34),
            (0.046, -0.21),
            (0.068, 0.145),
            (0.102, -0.12),
            (0.145, 0.062),
        )
        for index, (delay, gain) in enumerate(taps):
            start = delay + channel * 0.0031 * (index % 3 + 1)
            impulse[round(start * SAMPLE_RATE)] += gain
        kernel = impulse.astype(np.float32)
        for start in range(0, len(mix), chunk):
            part = room[start : start + chunk]
            stereo = part[:, channel] * 0.74 + part[:, 1 - channel] * 0.26
            tail = signal.oaconvolve(stereo, kernel)
            mix[start : start + len(tail), channel] += tail[: len(mix) - start]


def _equalize(samples: Audio) -> None:
    """Trim rumble and brighten the melody for small speakers."""
    samples[:] = filter_audio(samples, 33, "highpass")
    samples[:] = filter_audio(samples, 13400, "lowpass")
    for frequency, q, db in (
        (230, 0.8, -1.65),
        (470, 1.05, -1.4),
        (1450, 0.72, 1.65),
        (5500, 0.74, 3.7),
    ):
        gain = 10 ** (db / 40)
        omega = 2 * math.pi * frequency / SAMPLE_RATE
        alpha = np.sin(omega) / (2 * q)
        samples[:] = signal.lfilter(
            [1 + alpha * gain, -2 * np.cos(omega), 1 - alpha * gain],
            [1 + alpha / gain, -2 * np.cos(omega), 1 - alpha / gain],
            samples,
        )


def _master(mix: Audio) -> None:
    _equalize(mix[:, 0])
    _equalize(mix[:, 1])
    # Smooth quarter-second RMS levels so quiet and active passages sit together.
    window = SAMPLE_RATE // 4
    # Square one window at a time, including a partial one at the end.
    rms = np.sqrt(
        [
            (mix[start : start + window] ** 2).mean()
            for start in range(0, len(mix), window)
        ]
    )
    curve = np.convolve(np.pad(rms, 20, mode="edge"), np.hanning(41) / 20, mode="valid")
    gains = np.clip((0.060 / np.maximum(curve, 1e-9)) ** 0.22, 0.8, 1.2)
    for index in range(0, len(gains), 100):
        section = mix[index * window : (index + 100) * window]
        slow = np.interp(
            index + np.arange(len(section)) / window, np.arange(len(gains)) + 0.5, gains
        )
        mid = section.mean(axis=1)[:, None]
        wide = mid + (section - mid) * 1.24
        section[:] = np.tanh(wide * slow[:, None] * 2.58)
    fade_in = min(len(mix), int(SAMPLE_RATE * 0.12))
    fade_out = min(len(mix), int(SAMPLE_RATE * 0.85))
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    mix[-fade_out:] *= (np.cos(np.linspace(0, math.pi / 2, fade_out)) ** 2)[:, None]


def generate(output: Path, frames: int, *, ffmpeg: str = "ffmpeg") -> None:
    """Synthesize and encode a stereo FLAC matching the film to the sample."""
    if frames <= 0:
        raise ValueError("The score needs at least one frame")
    score = Score(round(frames * SAMPLE_RATE / FPS))
    score.play()
    mix = score.mix
    _reverb(mix, score.room)
    del score
    _master(mix)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Pass the stereo float buffer directly to the encoder.
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-compression_level",
            "8",
            "-sample_fmt",
            "s32",
            "-bits_per_raw_sample",
            "24",
            "-metadata",
            "title=Four Corners",
            "-metadata",
            "artist=PhysiClaw.ai",
            "-f",
            "flac",
            str(output),
        ],
        input=memoryview(mix.astype("<f4", copy=False)).cast("B"),
        check=True,
    )
