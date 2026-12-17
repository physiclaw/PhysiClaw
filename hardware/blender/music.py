"""Little Movements, an instrumental score for the PhysiClaw assembly film."""

import math
import subprocess
from functools import cache
from importlib import import_module
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from hardware.blender.chapters import FPS, SAMPLE_RATE

signal = import_module("scipy.signal")
BEAT = 19 / FPS
BAR = 4 * BEAT
Audio = NDArray[np.float32]
Wave = NDArray[np.float64]
Pattern = list[tuple[float, int]]


def _time(seconds: float) -> Wave:
    return np.arange(round(seconds * SAMPLE_RATE), dtype=float) / SAMPLE_RATE


def _decay(t: Wave) -> Wave:
    return np.exp(-t)


def _smooth(t: Wave, start: float, end: float) -> Wave:
    return 0.5 - 0.5 * np.cos(math.pi * np.clip((t - start) / (end - start), 0, 1))


def _filter(samples: Audio | Wave, cutoff: float | list[int], kind: str) -> Wave:
    sos = signal.butter(2, cutoff, fs=SAMPLE_RATE, btype=kind, output="sos")
    filtered: Wave = signal.sosfilt(sos, samples, axis=0)
    return filtered


def _noise(t: Wave, seed: int, band: list[int]) -> Wave:
    rng = np.random.default_rng(seed)
    samples = _filter(rng.normal(size=len(t)), band, "bandpass")
    return samples / np.std(samples)


def _release(samples: Audio | Wave, seconds: float) -> Audio:
    count = min(len(samples), round(seconds * SAMPLE_RATE))
    samples[-count:] *= np.cos(np.linspace(0, math.pi / 2, count)) ** 2
    return samples.astype(np.float32)


# Duration, sustain, attack, overtone level and modulation depth.
_KEYS = {
    "key": (6, 1.26, 0.008, 0.55, 0.8),
    "bell": (4.3, 0.85, 0.006, 0.52, 0.42),
    "pluck": (2, 0.33, 0.004, 0.67, 0.5),
    "felt": (5.25, 0.94, 0.006, 0.76, 0.28),
}


def _keyboard(
    voice: str, pitch: int, frequency: float, rng: np.random.Generator
) -> Audio:
    """Struck tines with a soft attack and slightly inharmonic resonances."""
    duration, sustain, attack_time, brightness, metal = _KEYS[voice]
    sustain *= min(1.26, max(0.82, (350 / frequency) ** 0.26))
    t = _time(duration)
    p = 2 * math.pi * frequency * t
    attack = 1 - _decay(t / attack_time)
    phase = p + 0.16 * (1 - _decay(t / 0.022)) + 0.062 * np.sin(t * 2 * math.pi * 0.87)
    detuned = phase * (1 + 0.0019)
    y = (
        0.77 * np.sin(phase + metal * np.sin(phase * 2.005) * _decay(t / 0.16))
        + 0.23 * np.sin(detuned)
    ) * _decay(t / sustain)
    for ratio, gain, length in [
        (2.0009, 0.45, 0.69),
        (3.001, 0.25, 0.47),
        (4.013, 0.135, 0.33),
        (5.03, 0.086, 0.23),
        (6.022, 0.07, 0.12),
        (8.07, 0.035, 0.07),
    ]:
        y += (
            brightness
            * gain
            * np.sin(phase * ratio + rng.random())
            * _decay(t / (sustain * length))
        )
    if voice == "bell":
        y += 0.22 * np.sin(p * 3.989) * _decay(t / 0.23) + 0.055 * np.sin(
            p * 6.025
        ) * _decay(t / 0.11)
    if voice == "felt":
        y += 0.32 * np.sin(phase * 0.9982) * _decay(
            t / (sustain * 1.22)
        ) + 0.11 * np.sin(phase * 2.004) * _decay(t / (sustain * 0.73))
    y += (
        (0.05 if voice == "pluck" else 0.022)
        * _noise(t, pitch + 23, [430, 3500])
        * _decay(t / 0.022)
    )
    y *= attack
    return _release(y, 0.15)


def _synthesize(voice: str, pitch: int) -> Audio:
    """Build one mono note. Percussion uses the pitch as a variation seed."""
    rng = np.random.default_rng(pitch + 128)
    frequency = 440 * 2 ** ((pitch - 69) / 12)
    if voice in _KEYS:
        return _keyboard(voice, pitch, frequency, rng)
    if voice == "pad":
        t = _time(6.1)
        y = np.zeros_like(t)
        for cents, gain in [(-5, 0.31), (-1.5, 0.26), (2, 0.27), (6, 0.25)]:
            v = (
                2 * math.pi * frequency * t * 2 ** (cents / 1200)
                + rng.random() * 2 * math.pi
                + 0.21 * np.sin(t * 2 * math.pi * rng.uniform(0.21, 0.48))
            )
            y += gain * (
                np.sin(v)
                + 0.28 * np.sin(2 * v + 0.1)
                + 0.12 * np.sin(3 * v + 0.5)
                + 0.045 * np.sin(5 * v)
            )
        y /= max(0.17, float(np.std(y)) * 1.7)
        y *= _smooth(t, 0, 0.7) * (1 - _smooth(t, 2.9, 5.85))
        return _release(y, 0.1)
    if voice == "bass":
        t = _time(4.6)
        p = 2 * math.pi * frequency * (t + 0.00055 * (1 - _decay(t / 0.036)))
        y = (
            (
                np.sin(p)
                + 0.31 * np.sin(2 * p - 0.6)
                + 0.17 * np.sin(3 * p + 0.18)
                + 0.06 * np.sin(4 * p)
            )
            * (1 - _decay(t / 0.017))
            * _decay(t / 1.65)
        )
        return _release(np.tanh(y * 1.24), 0.27)
    return _percussion(voice, pitch, rng)


def _percussion(voice: str, pitch: int, rng: np.random.Generator) -> Audio:
    if voice == "kick":
        t = _time(0.52)
        p = (
            2
            * math.pi
            * (
                52 * t
                + 88 * 0.019 * (1 - _decay(t / 0.019))
                + 11 * 0.081 * (1 - _decay(t / 0.081))
            )
        )
        y = (
            (np.sin(p) + 0.14 * np.sin(2 * p))
            * _decay(t / 0.116)
            * (1 - _decay(t / 0.002))
        )
        y += (
            0.044
            * _noise(t, pitch, [360, 2600])
            * _decay(t / 0.009)
            * (1 - _decay(t / 0.001))
        )
        return _release(y, 0.09)
    if voice == "rim":
        t = _time(0.29)
        bend = 2 * math.pi * t * (1 + rng.uniform(-0.02, 0.02))
        y = (
            0.51 * np.sin(bend * 353)
            + 0.26 * np.sin(bend * 695)
            + 0.32 * np.sin(bend * 439)
        ) * _decay(t / 0.034)
        y += _noise(t, pitch, [860, 4900]) * 0.68 * _decay(t / 0.043) + 0.14 * _noise(
            t, pitch + 12, [4300, 8350]
        ) * _decay(t / 0.031)
        return _release(y * (1 - _decay(t / 0.0013)), 0.06)
    if voice == "sand":
        t = _time(0.19)
        return _release(
            _noise(t, pitch, [4750, 9700])
            * (1 - _decay(t / 0.007))
            * _decay(t / 0.029),
            0.05,
        )
    if voice == "brush":
        t = _time(0.43)
        y = _noise(t, pitch, [1800, 6600]) * 0.43 * _decay(t / 0.077) + _noise(
            t, pitch + 55, [550, 2050]
        ) * 0.35 * _decay(t / 0.09)
        return _release(y * (1 - _decay(t / 0.009)), 0.055)
    if voice == "air":
        t = _time(4)
        y = _noise(t, pitch, [400, 1550]) * 0.52 + 0.24 * _noise(
            t, pitch + 45, [1400, 4930]
        )
        return _release(y * _smooth(t, 0, 2.65) * (1 - _smooth(t, 2.67, 4)), 0.05)
    raise ValueError(voice)


# D major, voicings arranged to keep a singing common tone at the top.
_CHORDS = {
    "D": (38, (54, 57, 61, 64), (66, 69, 73, 76)),
    "G": (43, (50, 57, 59, 66), (66, 69, 71, 74)),
    "B": (35, (54, 57, 61, 62), (66, 69, 73, 74)),
    "A": (33, (52, 57, 59, 62), (64, 69, 71, 74)),
    "F": (42, (52, 57, 61, 64), (64, 69, 73, 76)),
    "E": (40, (50, 55, 59, 62), (66, 67, 71, 74)),
    "J": (37, (52, 57, 61, 64), (64, 69, 73, 76)),
    "L": (42, (50, 57, 62, 64), (66, 69, 74, 76)),
    "S": (38, (52, 57, 62, 66), (64, 69, 74, 78)),
    "T": (45, (52, 57, 61, 64), (64, 69, 73, 76)),
    "M": (47, (54, 57, 62, 64), (66, 69, 71, 74)),
}
# Eight-bar phrases lead to the three-bar cadence and final D major chord.
_PROGRESSION = (
    "DGLGEFGADFBAGEASGSBJELGABEGTDJGA"
    "GFLBESGTSGFBEGATGGLBEGATDJBGSEGA"
    "BFGTDEGTGLGTDJBAEGFTGGLADGBASJGT"
    "SLEAGFTTGFLBESGADJBGELGAGFBEGSTA"
    "EGFTGGLABAGLSJGTEFGTDJBAGGBASLGT"
    "BJFGEGATGEDTGLGADGMLGEASELGADJBT"
    "BAGLDJGTGSLBEGATDFBAGEATGBFTEGGT"
    "SDGTEFGADFBAGGSTGLGADJBAELGADEGT"
    "BAGLGEASEFGTDJBADGLGEFGADFBAGEAT"
)
_CADENCE = "GLT"

# Each melody entry is a beat and an index into the upper chord tones.
_THEMES: list[list[Pattern]] = [
    [
        [(0, 1), (0.76, 2), (1.5, 3)],
        [(0.5, 1), (1.25, 0)],
        [],
        [(2.5, 2), (3.25, 1)],
        [(0, 0), (1.5, 1)],
        [],
        [(0.5, 1), (1.5, 3)],
        [(0.25, 2)],
    ],
    [
        [],
        [(1, 0), (1.75, 1)],
        [(0.5, 2), (2.25, 1)],
        [],
        [(0, 3), (1.5, 2), (2.25, 1)],
        [(1, 0)],
        [],
        [(1.5, 1), (3, 0)],
    ],
    [
        [(0, 0), (1.75, 1)],
        [],
        [(0.5, 0), (1.25, 1), (2.5, 2)],
        [(0.75, 1)],
        [],
        [(1.5, 3), (2.25, 2)],
        [(0, 1), (1, 0)],
        [],
    ],
    [
        [],
        [],
        [(0.5, 2), (1.25, 1), (2, 0)],
        [],
        [],
        [(0.5, 0), (1.25, 1)],
        [(0.5, 3)],
        [],
    ],
    [
        [(0.5, 2), (2, 1)],
        [(0, 0)],
        [],
        [(2, 1), (2.75, 2)],
        [(0.5, 3), (2, 2)],
        [],
        [(1, 0), (1.75, 1)],
        [(0.5, 1)],
    ],
]
_PATTERNS: list[Pattern] = [
    [(0.51, 1), (1.26, 2), (2.01, 3), (2.76, 1), (3.51, 2)],
    [(0.74, 2), (1.5, 3), (2.52, 1), (3.26, 0)],
    [(0.5, 1), (1.51, 0), (1.99, 2), (2.52, 1), (3, 3), (3.5, 2)],
    [(0.75, 2), (1.5, 1), (2.25, 3), (3, 2)],
]

# Per-section levels for bass, pulse, brushes, arpeggio, melody and pad.
# The first column is the bar where the next section starts.
_LEVELS = (
    (8, (0.68, 0.37, 0.26, 0.25, 0.85, 0.76)),
    (24, (0.85, 0.65, 0.46, 0.46, 0.60, 0.71)),
    (56, (0.90, 0.67, 0.55, 0.54, 0.56, 0.66)),
    (64, (0.66, 0.31, 0.22, 0.38, 0.65, 0.9)),
    (88, (0.88, 0.72, 0.62, 0.76, 0.50, 0.60)),
    (104, (0.77, 0.53, 0.53, 0.40, 0.54, 0.71)),
    (128, (0.91, 0.72, 0.69, 0.64, 0.62, 0.61)),
    (136, (0.79, 0.46, 0.39, 0.39, 0.65, 0.76)),
    (144, (0.59, 0.08, 0.16, 0.30, 0.82, 1.02)),
    (168, (0.79, 0.51, 0.36, 0.63, 0.67, 0.91)),
    (176, (0.85, 0.62, 0.53, 0.37, 0.76, 0.83)),
    (192, (0.67, 0.30, 0.18, 0.20, 0.57, 0.9)),
    (208, (0.79, 0.46, 0.37, 0.47, 0.62, 0.8)),
    (224, (0.86, 0.66, 0.59, 0.66, 0.60, 0.7)),
    (240, (0.87, 0.56, 0.46, 0.46, 0.69, 0.7)),
    (256, (0.73, 0.32, 0.34, 0.32, 0.65, 0.81)),
    (272, (0.58, 0.10, 0.19, 0.19, 0.56, 0.88)),
    (288, (0.87, 0.63, 0.55, 0.53, 0.81, 0.72)),
)


class _Score:
    """Mix notes into dry and room channels for exactly one film."""

    def __init__(self, samples: int) -> None:
        self.mix: Audio = np.zeros((samples, 2), dtype=np.float32)
        self.room = np.zeros_like(self.mix)
        self.rng = np.random.default_rng(3019)
        self.note = cache(_synthesize)

    def put(
        self,
        voice: str,
        pitch: int,
        time: float,
        gain: float,
        pan: float = 0,
        room: float = 0.28,
        gate: float = 0,
    ) -> None:
        start = round(time * SAMPLE_RATE)
        if start >= len(self.mix) or gain <= 0:
            return
        source = self.note(voice, pitch)
        if gate and gate + 0.09 < len(source) / SAMPLE_RATE:
            source = _release(
                source[: int(gate * SAMPLE_RATE)].copy(), min(0.23, gate * 0.39)
            )
        if start < 0:
            source = source[-start:]
            start = 0
        source = source[: len(self.mix) - start]
        span = slice(start, start + len(source))
        for channel, weight in enumerate((math.sqrt(1 - pan), math.sqrt(1 + pan))):
            audio = source * (gain * weight)
            self.mix[span, channel] += audio
            self.room[span, channel] += audio * room

    def echo(
        self,
        voice: str,
        pitch: int,
        time: float,
        gain: float,
        pan: float = 0,
        room: float = 0.32,
    ) -> None:
        self.put(voice, pitch, time, gain, pan, room)
        for index, level in enumerate((0.15, 0.075, 0.035)):
            offset = (index + 1) * BEAT * 0.75
            self.put(
                voice, pitch, time + offset, gain * level, (-1) ** index * 0.49, 0.2
            )

    def chord(
        self,
        chord: str,
        time: float,
        gain: float,
        pad: float,
        voice: str = "key",
        final: bool = False,
    ) -> None:
        _, keys, top = _CHORDS[chord]
        for index, pitch in enumerate(keys):
            level = gain * (0.83 if index == 0 else 1)
            self.put(
                voice,
                pitch,
                time + index * 0.017 + self.rng.uniform(-0.004, 0.004),
                level * self.rng.uniform(0.92, 1.05),
                (-0.10, 0.24, -0.26, 0.12)[index],
                0.34,
            )
            self.put(
                "pad",
                pitch,
                time - 0.11 + index * 0.016,
                0.014 * pad * self.rng.uniform(0.88, 1.08),
                (-0.25, 0.52, -0.56, 0.36)[index],
                0.33,
            )
        if final:
            self.put("pad", top[1], time, 0.009, 0.57, 0.45)

    def opening(self) -> None:
        # Three bars under the demonstration. The bells land on the tap.
        for index, chord in enumerate("DGA"):
            time = index * BAR + 0.035
            self.chord(chord, time, 0.038, 0.88)
            self.put("bass", _CHORDS[chord][0], time, 0.042, 0.0, 0.08, 2.65)
        for time, pitch, gain, pan in [
            (0.16, 69, 0.049, -0.17),
            (0.73, 73, 0.034, 0.21),
            (1.33, 76, 0.037, 0.12),
            (2.68, 73, 0.025, -0.17),
            (3.77, 71, 0.031, 0.1),
            (4.38, 69, 0.032, -0.27),
            (5.68, 66, 0.027, 0.2),
            (6.958, 69, 0.055, -0.12),
            (7.255, 76, 0.035, 0.18),
            (8.18, 74, 0.028, -0.2),
        ]:
            self.echo("bell" if time > 6 else "felt", pitch, time, gain, pan)
        self.put("air", 3, 6.78, 0.004, 0, 0.13)

    def ending(self, time: float) -> None:
        self.chord("D", time, 0.044, 0.92, "felt", True)
        self.put("bass", 38, time, 0.057, 0, 0.1)
        self.echo("key", 66, time + 0.11, 0.043, -0.12)
        self.echo("bell", 69, time + 0.16, 0.037, -0.17)
        self.echo("felt", 73, time + 0.73, 0.032, 0.21)
        self.echo("bell", 76, time + 1.33, 0.03, 0.09)
        self.echo("felt", 74, time + 2.11, 0.027, -0.04)

    def bar(self, bar: int, chord: str, time: float) -> None:
        phrase, position = divmod(bar, 8)
        bass, keys, _ = _CHORDS[chord]
        low, pulse, hats, arpeggio, lead, pad = next(
            (levels for end, levels in _LEVELS if bar < end),
            (0.66, 0.0, 0.0, 0.22, 0.76, 0.90),
        )
        last = position == 7
        if last:
            hats *= 0.61
            pulse *= 0.83
            arpeggio *= 0.68
        mellow = phrase in (1, 5, 10, 14, 17, 20, 22, 23, 24, 30, 32, 33)
        early = phrase % 4 == 1 and position in (1, 3, 6)
        self.chord(
            chord,
            time - (0.23 * BEAT if early else 0) + 0.018,
            0.036 if mellow else 0.039,
            pad,
            "felt" if mellow else "key",
        )
        if position in (1, 4, 6) or self.rng.random() < 0.17:
            pickup = 1.75 if position in (1, 6) else 2.5
            for tone in (1, 3):
                self.put(
                    "key",
                    keys[tone],
                    time + pickup * BEAT + tone * 0.027,
                    0.016 * self.rng.uniform(0.84, 1.16),
                    (0.27 if tone == 1 else -0.16),
                    0.3,
                    1.45,
                )

        # Warm centered bass with an occasional fifth pickup.
        self.put(
            "bass",
            bass,
            time + 0.012,
            0.061 * low,
            0,
            0.044,
            BEAT * (2.08 if position in (1, 3, 5) else 3.38),
        )
        if position in (1, 3, 5) or (not last and self.rng.random() < 0.22):
            note = bass + (7 if position == 1 else 12 if position == 5 else 0)
            self.put(
                "bass", note, time + BEAT * 2.53, 0.045 * low, -0.03, 0.064, BEAT * 1.16
            )
        self.percussion(bar, time, pulse, hats)
        self.melody(bar, time, chord, arpeggio, lead, mellow)
        if last and phrase % 2 == 1:
            self.put("air", phrase, time + 0.48, 0.003, -0.09, 0.22)

    def percussion(self, bar: int, time: float, pulse: float, hats: float) -> None:
        phrase, position = divmod(bar, 8)
        last = position == 7
        if bar in (0, 1, 136, 137, 256, 257):
            pulse = 0
            hats = 0
        for at, gain in [(0, 1), (2.5 if position in (2, 5) else 2, 0.74)]:
            if last and at > 0:
                continue
            self.put("kick", 0, time + at * BEAT, 0.101 * gain * pulse, 0, 0.026)
        if position in (3, 6) and pulse > 0.55:
            self.put("kick", 0, time + 1.505 * BEAT, 0.037 * pulse, 0, 0.025)
        for at in (1, 3.25 if phrase % 3 == 1 else 3):
            if (last and at > 2) or (bar % 4 == 0 and at == 1):
                continue
            self.put(
                "rim",
                bar % 11,
                time + at * BEAT + 0.021,
                0.038 * hats * self.rng.uniform(0.83, 1.06),
                -0.13,
                0.39,
            )
            self.put(
                "brush", bar % 8, time + at * BEAT + 0.015, 0.029 * hats, 0.11, 0.24
            )
        for step in range(8):
            if (step % 2 == 0 and self.rng.random() < 0.66) or (last and step > 3):
                continue
            gain = (0.014 if step % 2 else 0.006) * hats * self.rng.uniform(0.72, 1.2)
            self.put(
                "sand",
                bar % 7 + step,
                time + step * 0.5 * BEAT + 0.008 + self.rng.uniform(-0.009, 0.009),
                gain,
                0.35 if step % 4 == 1 else -0.26,
                0.16,
            )
        if position in (2, 5, 6) and hats > 0.4:
            self.put("sand", 12, time + BEAT * 3.78, 0.005 * hats, -0.32, 0.15)

    def melody(
        self,
        bar: int,
        time: float,
        chord: str,
        arpeggio: float,
        lead: float,
        mellow: bool,
    ) -> None:
        phrase, position = divmod(bar, 8)
        _, keys, top = _CHORDS[chord]
        # Alternate picked notes across the stereo field.
        if position != (4 if phrase % 2 else 3):
            for index, (at, tone) in enumerate(_PATTERNS[phrase % len(_PATTERNS)]):
                if self.rng.random() < 0.18:
                    continue
                note = keys[tone] + (
                    12 if phrase % 4 == 2 or (tone < 2 and phrase % 3 == 1) else 0
                )
                self.put(
                    "pluck",
                    note,
                    time + BEAT * at + self.rng.uniform(-0.008, 0.009),
                    0.029 * arpeggio * self.rng.uniform(0.74, 1.05),
                    (-0.33 if index % 2 == 0 else 0.29),
                    0.44,
                )
        theme = _THEMES[0 if phrase in (0, 10, 17, 26, 34) else (phrase * 3 + 1) % 5]
        voice = "key" if mellow else "felt"
        if phrase % 4 == 2 or phrase in (0, 17, 34):
            voice = "bell"
        for at, tone in theme[position]:
            pitch = top[tone]
            if pitch > 76:
                pitch -= 12
            gain = 0.047 * lead * self.rng.uniform(0.86, 1.1)
            self.echo(
                voice,
                pitch,
                time + at * BEAT + 0.042 + self.rng.uniform(-0.012, 0.012),
                gain,
                self.rng.uniform(-0.19, 0.2),
                0.42,
            )

    def play(self) -> None:
        self.opening()
        # Keep the intro synchronized with the tap. Shorten or repeat the
        # middle when the edit changes and allow the last chord to ring out.
        duration = len(self.mix) / SAMPLE_RATE
        final_bar = round(duration / BAR - 1.5)
        if final_bar < 3:
            return
        for index in range(final_bar - 3):
            remaining = final_bar - index - 3
            if remaining <= len(_CADENCE):
                bar = len(_PROGRESSION) + len(_CADENCE) - remaining
                chord = _CADENCE[-remaining]
            else:
                bar = index % len(_PROGRESSION)
                chord = _PROGRESSION[bar]
            self.bar(bar, chord, (index + 3) * BAR)
        self.ending(final_bar * BAR)


def _reverb(mix: Audio, room: Audio) -> None:
    """Short early reflections and a soft stereo tail behind the keys."""
    t = _time(2.32)
    chunk = SAMPLE_RATE * 33
    for channel in (0, 1):
        impulse = (
            _noise(t, 480 + channel, [220, 5900])
            * _decay(t / 0.376)
            * _smooth(t, 0.015, 0.044)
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
    samples[:] = _filter(samples, 33, "highpass")
    samples[:] = _filter(samples, 13400, "lowpass")
    for frequency, q, db in (
        (186, 0.91, -2.6),
        (660, 1, 0.9),
        (1750, 0.66, 3.7),
        (5500, 0.72, 1.6),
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
    gains = np.clip((0.061 / np.maximum(curve, 1e-9)) ** 0.39, 0.69, 1.27)
    for index in range(0, len(gains), 100):
        section = mix[index * window : (index + 100) * window]
        slow = np.interp(
            index + np.arange(len(section)) / window, np.arange(len(gains)) + 0.5, gains
        )
        mid = section.mean(axis=1)[:, None]
        wide = mid + (section - mid) * 1.24
        section[:] = np.tanh(wide * slow[:, None] * 1.67)
    fade_in = min(len(mix), int(SAMPLE_RATE * 0.12))
    fade_out = min(len(mix), int(SAMPLE_RATE * 1.35))
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    mix[-fade_out:] *= (np.cos(np.linspace(0, math.pi / 2, fade_out)) ** 2)[:, None]


def generate(output: Path, frames: int) -> None:
    """Synthesize and encode a stereo FLAC matching the film to the sample."""
    if frames <= 0:
        raise ValueError("The score needs at least one frame")
    score = _Score(round(frames * SAMPLE_RATE / FPS))
    score.play()
    mix = score.mix
    _reverb(mix, score.room)
    del score
    _master(mix)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Pass the stereo float buffer directly to the encoder.
    subprocess.run(
        [
            "ffmpeg",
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
            "s16",
            "-metadata",
            "title=Little Movements",
            "-metadata",
            "artist=PhysiClaw.ai",
            "-f",
            "flac",
            str(output),
        ],
        input=memoryview(mix.astype("<f4", copy=False)).cast("B"),
        check=True,
    )
