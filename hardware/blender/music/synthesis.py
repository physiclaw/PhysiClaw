"""Synthesize individual instruments, percussion and noise for the score."""

import math
from importlib import import_module

import numpy as np
from numpy.typing import NDArray

from hardware.blender.chapters import SAMPLE_RATE

signal = import_module("scipy.signal")
Audio = NDArray[np.float32]
Wave = NDArray[np.float64]


def time_axis(seconds: float) -> Wave:
    return np.arange(round(seconds * SAMPLE_RATE), dtype=float) / SAMPLE_RATE


def decay(t: Wave) -> Wave:
    return np.exp(-t)


def smooth(t: Wave, start: float, end: float) -> Wave:
    return 0.5 - 0.5 * np.cos(math.pi * np.clip((t - start) / (end - start), 0, 1))


def filter_audio(samples: Audio | Wave, cutoff: float | list[int], kind: str) -> Wave:
    sos = signal.butter(2, cutoff, fs=SAMPLE_RATE, btype=kind, output="sos")
    filtered: Wave = signal.sosfilt(sos, samples, axis=0)
    return filtered


def noise(t: Wave, seed: int, band: list[int]) -> Wave:
    rng = np.random.default_rng(seed)
    samples = filter_audio(rng.normal(size=len(t)), band, "bandpass")
    return samples / np.std(samples)


def release(samples: Audio | Wave, seconds: float) -> Audio:
    count = min(len(samples), round(seconds * SAMPLE_RATE))
    samples[-count:] *= np.cos(np.linspace(0, math.pi / 2, count)) ** 2
    return samples.astype(np.float32, copy=False)


def _strings(pitch: int, frequency: float, *, picked: bool) -> Audio:
    """Paired felt piano strings, or a short fingerpicked nylon string."""
    t = time_axis(2.4 if picked else 5.0)
    # A finger releases a slightly sharp string. Higher partials decay
    # faster, leaving a round tone after the initial sound of the finger.
    bend = 0.00031 if picked else 0.00009
    phase = 2 * math.pi * frequency * (t + bend * (1 - decay(t / 0.028)))
    sustain = (0.54 if picked else 1.14) * (330 / frequency) ** 0.35
    # The plucking point shifts a little along the string with each fret.
    if picked:
        point = math.pi * (0.19 + 0.025 * math.sin(pitch))
        partials = tuple(
            math.sin(n * point) / (n**1.38 * math.sin(point)) for n in range(1, 15)
        )
    else:
        partials = (1, 0.54, 0.33, 0.22, 0.15, 0.108, 0.075, 0.05, 0.029, 0.02)
    y = np.zeros_like(t)
    for n, level in enumerate(partials, 1):
        angle = (
            phase * n * math.sqrt(1 + (n * n - 1) * (0.00002 if picked else 0.00019))
        )
        wave = np.sin(angle + n * 0.4)
        if not picked:
            wave = 0.62 * wave + 0.38 * np.sin(angle * 0.9985 + n * 0.4)
        y += level * wave * decay(t * n**0.77 / sustain)
    y *= 1 - decay(t / (0.002 if picked else 0.006))
    # A muted body resonance and a little felt or finger noise at the front.
    y += 0.12 * np.sin(2 * math.pi * (112 if picked else 176) * t) * decay(t / 0.031)
    y += (0.12 if picked else 0.06) * noise(t, pitch, [680, 7200]) * decay(t / 0.016)
    return release(y * smooth(t, 0, 0.0015), 0.18)


def _mallet(pitch: int, frequency: float, *, metal: bool) -> Audio:
    """A soft mallet on a tuned wooden bar or a longer ringing metal bar."""
    t = time_axis(4 if metal else 1.4)
    phase = 2 * math.pi * frequency * t
    y = np.sin(phase) * decay(t / (0.94 if metal else 0.31))
    if metal:
        y += 0.26 * np.sin(phase * 1.002) * decay(t / 1.2)
        y += 0.14 * np.sin(phase * 4.01) * decay(t / 0.28)
    else:
        y += 0.32 * np.sin(phase * 3.98) * decay(t / 0.061)
        y += 0.12 * np.sin(phase * 9.89) * decay(t / 0.022)
    y += 0.15 * noise(t, pitch, [440, 5400]) * decay(t / 0.012)
    return release(y * (1 - decay(t / 0.003)), 0.12)


def _tines(pitch: int, frequency: float) -> Audio:
    """Electric piano. The tine rings brightly, then the pickup softens."""
    t = time_axis(4.8)
    phase = 2 * math.pi * frequency * (t + 0.00012 * (1 - decay(t / 0.033)))
    bell = 0.38 * np.sin(phase * 7.012) * decay(t / 0.105)
    tine = np.sin(phase + bell) + 0.23 * np.sin(2 * phase + 0.4) * decay(t / 0.6)
    tone = 0.86 * np.tanh(1.4 * tine) + 0.16 * np.sin(phase * 1.0016)
    tone *= decay(t / 1.55) * (1 + 0.06 * np.sin(2 * math.pi * 4.3 * t))
    tone += 0.085 * noise(t, pitch, [500, 3800]) * decay(t / 0.014)
    return release(tone * (1 - decay(t / 0.003)), 0.22)


def _bowed(pitch: int, frequency: float) -> Audio:
    """Three muted strings. Each player eases into vibrato at a different rate."""
    t = time_axis(5.5)
    rng = np.random.default_rng(440 + pitch)
    vibrato_fade = smooth(t, 0.17, 0.68)
    y = np.zeros_like(t)
    for cents in (-4, 0, 4):
        rate = rng.uniform(4.6, 5.4)
        vibrato = np.sin(2 * math.pi * rate * t + rng.random() * math.tau)
        drift = np.sin(2 * math.pi * rng.uniform(0.3, 0.6) * t)
        bend = cents + 2 * drift + 9 * vibrato * vibrato_fade
        phase = math.tau * frequency * np.cumsum(2 ** (bend / 1200)) / SAMPLE_RATE
        phase += rng.random() * math.tau
        # The body resonates near 480 Hz. The mute softens the upper partials.
        player = np.zeros_like(t)
        for n in range(1, 16):
            hz = n * frequency
            body = 1 + 0.8 * math.exp(-(((hz - 480) / 200) ** 2))
            level = body / (n**1.2 * (1 + (hz / 3000) ** 2))
            player += level * np.sin(n * phase + rng.uniform(-0.4, 0.4))
        player *= smooth(t, rng.uniform(0.0, 0.055), rng.uniform(0.17, 0.32))
        y += player * (1 + 0.13 * drift)
    y += 0.045 * noise(t, pitch, [950, 4600]) * smooth(t, 0, 0.12)
    y *= 0.7 + 0.3 * smooth(t, 0, 1.4) - 0.36 * smooth(t, 2.2, 5.5)
    return release(y * (0.44 / np.std(y)), 0.62)


def synthesize(voice: str, pitch: int) -> Audio:
    """Build one mono note. Percussion uses the pitch as a variation seed."""
    frequency = 440 * 2 ** ((pitch - 69) / 12)
    if voice in ("felt", "nylon"):
        return _strings(pitch, frequency, picked=voice == "nylon")
    if voice in ("wood", "vibes"):
        return _mallet(pitch, frequency, metal=voice == "vibes")
    if voice == "tines":
        return _tines(pitch, frequency)
    if voice == "bow":
        return _bowed(pitch, frequency)
    if voice == "bass":
        t = time_axis(4.6)
        p = 2 * math.pi * frequency * (t + 0.00055 * (1 - decay(t / 0.036)))
        y = (
            (
                np.sin(p)
                + 0.31 * np.sin(2 * p - 0.6)
                + 0.17 * np.sin(3 * p + 0.18)
                + 0.06 * np.sin(4 * p)
            )
            * (1 - decay(t / 0.017))
            * decay(t / 1.32)
        )
        y += (
            0.08 * noise(t, pitch, [170, 1200]) * decay(t / 0.036) * smooth(t, 0, 0.003)
        )
        return release(np.tanh(y * 1.24), 0.27)
    return _percussion(voice, pitch)


def _percussion(voice: str, pitch: int) -> Audio:
    if voice == "kick":
        t = time_axis(0.52)
        p = (
            2
            * math.pi
            * (
                52 * t
                + 88 * 0.019 * (1 - decay(t / 0.019))
                + 11 * 0.081 * (1 - decay(t / 0.081))
            )
        )
        y = (
            (np.sin(p) + 0.14 * np.sin(2 * p))
            * decay(t / 0.102)
            * (1 - decay(t / 0.002))
        )
        y += (
            0.044
            * noise(t, pitch, [360, 2600])
            * decay(t / 0.009)
            * (1 - decay(t / 0.001))
        )
        return release(y, 0.09)
    if voice == "rim":
        rng = np.random.default_rng(pitch + 128)
        t = time_axis(0.29)
        bend = 2 * math.pi * t * (1 + rng.uniform(-0.02, 0.02))
        y = (
            0.51 * np.sin(bend * 353)
            + 0.26 * np.sin(bend * 695)
            + 0.32 * np.sin(bend * 439)
        ) * decay(t / 0.034)
        # A short, bright ring like a tap on the hollow frame rail.
        y += (0.13 * np.sin(bend * 2183) + 0.065 * np.sin(bend * 4971)) * decay(
            t / 0.055
        )
        y += noise(t, pitch, [860, 4900]) * 0.41 * decay(t / 0.032) + 0.076 * noise(
            t, pitch + 12, [4300, 8350]
        ) * decay(t / 0.031)
        return release(y * (1 - decay(t / 0.0013)), 0.06)
    if voice == "sand":
        t = time_axis(0.19)
        return release(
            noise(t, pitch, [4750, 9700]) * (1 - decay(t / 0.007)) * decay(t / 0.029),
            0.05,
        )
    if voice == "brush":
        t = time_axis(0.43)
        y = noise(t, pitch, [1800, 6600]) * 0.43 * decay(t / 0.077) + noise(
            t, pitch + 55, [550, 2050]
        ) * 0.35 * decay(t / 0.09)
        return release(y * (1 - decay(t / 0.009)), 0.055)
    if voice == "air":
        t = time_axis(4)
        y = noise(t, pitch, [400, 1550]) * 0.52 + 0.24 * noise(
            t, pitch + 45, [1400, 4930]
        )
        return release(y * smooth(t, 0, 2.65) * (1 - smooth(t, 2.67, 4)), 0.05)
    raise ValueError(voice)
