"""Play the chart with small timing and touch differences between hands."""

import math
from functools import cache
from itertools import pairwise

import numpy as np

from hardware.blender.animation.timing import RAIL_TRANSFER
from hardware.blender.chapters import FPS, SAMPLE_RATE
from hardware.blender.music.arrangement import (
    CHORDS,
    MOVEMENTS,
    WEBCAM_SEATED,
    WIDE_SHOT,
    Phrase,
    cue,
)
from hardware.blender.music.synthesis import Audio, release, synthesize

# Plucked and struck responses. Each pair is a beat and a chord tone.
_PICK = (
    ((0, 0), (0.54, 2), (1, 1), (1.54, 3), (2.54, 2), (3, 1)),
    ((0, 0), (0.54, 1), (1.54, 3), (2, 2), (3.54, 1)),
    ((0, 0), (1, 1), (1.54, 2), (2.54, 3), (3, 1)),
    ((0, 0), (0.54, 2), (1.54, 3), (2.54, 1)),
)


class Score:
    """Mix notes into dry and room channels for exactly one film."""

    def __init__(self, samples: int) -> None:
        self.mix: Audio = np.zeros((samples, 2), dtype=np.float32)
        self.room = np.zeros_like(self.mix)
        self.rng = np.random.default_rng(3019)
        self.note = cache(synthesize)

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
            source = release(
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

    def piano(self, chord: str, time: float, gain: float, length: float) -> None:
        """Roll the right hand gently, low to high."""
        for i, pitch in enumerate(CHORDS[chord][1]):
            offset = i * self.rng.uniform(0.013, 0.024)
            level = gain * self.rng.uniform(0.84, 1.03)
            self.put(
                "felt", pitch, time + offset, level, (pitch - 60) / 30, 0.36, length
            )

    def opening(self) -> None:
        self.piano("Dmaj9", 0.06, 0.036, 3.3)
        self.put("bass", 38, 0.11, 0.045, room=0.06, gate=2.9)
        self.piano("Gmaj7", 3.16, 0.031, 3.18)
        self.put("bass", 43, 3.2, 0.039, room=0.06, gate=2.7)
        for at, note, gain in (
            (0.14, 69, 0.053),
            (0.72, 76, 0.036),
            (1.31, 74, 0.047),
            (2.86, 69, 0.029),
            (3.66, 71, 0.042),
            (4.84, 66, 0.034),
        ):
            self.put("felt", note, at, gain, 0.11, 0.42)
        # The wooden strike meets the stylus. The screen answers on release.
        self.put("wood", 69, 167 / FPS, 0.065, -0.11)
        self.put("vibes", 76, 174 / FPS, 0.032, 0.17, 0.44)
        self.piano("Asus", 7.29, 0.023, 2.2)
        self.put("air", 1, cue(2) - 2.65, 0.004)

    def percussion(self, style: str, bar: int, start: float, beat: float) -> None:
        # The brush sits behind the beat. Give the faster motor passages
        # a firmer backbeat, with a short pickup before the third bar.
        drive = style == "drive"
        if style in ("step", "drive"):
            self.put("kick", 0, start, 0.105 if drive else 0.079, room=0.04)
            if bar != 3:
                at = 2.5 if bar == 1 else 2
                self.put(
                    "kick", 0, start + beat * at, 0.077 if drive else 0.050, room=0.04
                )
            if drive and bar == 1:
                self.put("kick", 0, start + 3.75 * beat, 0.046, room=0.04)
        seed = int(self.rng.integers(12))
        for at in (1, 3):
            if bar == 3 and at == 3:
                break
            time = start + beat * at + self.rng.uniform(0.012, 0.024)
            if style != "weave":
                self.put("brush", seed, time, 0.022 if drive else 0.014, -0.18)
            if drive or (style == "weave" and at == 3):
                self.put("rim", seed, time + 0.005, 0.025 if drive else 0.014, 0.14)
        for i in range(3 if bar == 3 else 4):
            time = start + beat * (i + 0.53) + self.rng.uniform(-0.009, 0.009)
            gain = (0.012 if drive else 0.007) * (1 if i % 2 == 0 else 0.65)
            self.put("sand", seed + i, time, gain, 0.32, 0.13)

    def accompaniment(
        self, style: str, chord: str, bar: int, start: float, beat: float
    ) -> None:
        bass, notes = CHORDS[chord]
        if style == "solo":
            self.put("felt", bass, start, 0.041, -0.12, 0.38, beat * 4)
            self.piano(chord, start + 0.06, 0.025, beat * 4)
            return

        active = style in ("step", "drive", "weave")
        if active:
            self.percussion(style, bar, start, beat)

        pickup = active and bar in (1, 2)
        self.put(
            "bass",
            bass,
            start + 0.018,
            0.059 if active else 0.043,
            room=0.065,
            gate=beat * (2.15 if pickup else 3.67),
        )
        if pickup:
            # Return an octave above the root, then walk back via a chord tone.
            pitch = bass + 12 if bar == 1 else notes[0] - 12
            self.put(
                "bass", pitch, start + 2.53 * beat, 0.042, room=0.06, gate=1.18 * beat
            )

        if style == "pick":
            self.put("felt", notes[2], start + 0.03, 0.028, 0.17, 0.4)
        elif style == "drive":
            self.piano(
                chord, start + (0.52 if bar == 1 else 0.05) * beat, 0.031, beat * 1.3
            )
            self.piano(
                chord, start + (2.54 if bar == 0 else 2) * beat, 0.021, beat * 0.93
            )
        else:
            delay = 0.53 * beat if style == "step" and bar == 2 else 0.033
            gain = 0.032 if style == "step" else 0.021
            self.piano(chord, start + delay, gain, beat * 3.85 - delay)

        if style in ("float", "weave"):
            for i, pan in ((1, -0.55), (2, 0.53), (3, -0.22)):
                self.put(
                    "pad",
                    notes[i],
                    start - 0.22,
                    0.015 if style == "float" else 0.011,
                    pan,
                    0.45,
                    4.85 * beat,
                )

        if style in ("pick", "weave"):
            for i, (at, tone) in enumerate(_PICK[bar]):
                right = style == "weave" and i % 2 == 1
                time = start + beat * at + self.rng.uniform(-0.007, 0.009)
                gain = (0.044 if style == "pick" else 0.033) * self.rng.uniform(
                    0.74, 1.04
                )
                self.put(
                    "wood" if right else "nylon",
                    notes[tone],
                    time,
                    gain,
                    0.36 if right else -0.27,
                    0.36,
                    beat * 1.95,
                )
        elif style in ("step", "drive"):
            for at, tone in ((0.53, 1), (1.53, 3), (3.02, 2)):
                if bar != 3 or at < 2:
                    self.put(
                        "nylon",
                        notes[tone],
                        start + beat * at,
                        0.026,
                        -0.29,
                        0.32,
                        beat * 1.28,
                    )

    def phrase(self, phrase: Phrase, start: float, beat: float) -> None:
        for bar, chord in enumerate(phrase.chords.split()):
            self.accompaniment(phrase.style, chord, bar, start + 4 * beat * bar, beat)

        voice = {"step": "wood", "drive": "nylon", "float": "vibes"}.get(
            phrase.style, "felt"
        )
        for i, (at, pitch) in enumerate(phrase.melody):
            level = 0.036 if voice == "vibes" else 0.057
            if i % 2:
                level *= 0.75
            time = start + at * beat + self.rng.uniform(0.012, 0.035)
            self.put(voice, pitch, time, level, 0.13, 0.41, gate=beat * 2.75)

    def play(self) -> None:
        self.opening()
        for (start, phrases), (end, _) in pairwise((*MOVEMENTS, (WIDE_SHOT, ()))):
            beat = (end - start) / (16 * len(phrases))
            for i, phrase in enumerate(phrases):
                time = start + i * 16 * beat
                if time >= len(self.mix) / SAMPLE_RATE:
                    break
                self.phrase(phrase, time, beat)

        # A soft swell follows the rails. A single note marks the axes
        # settling and the last wire tip emerging from the cable wrap.
        self.put("air", 2, cue(10, RAIL_TRANSFER[1]) - 2.65, 0.005, 0.13)
        self.put("wood", 69, cue(15, 35.904), 0.043)
        self.put("vibes", 71, cue(22, 53.79), 0.032, -0.14, 0.46)
        self.put("wood", 69, WEBCAM_SEATED, 0.032, -0.11)
        self.piano("D6", WIDE_SHOT, 0.036, 2.5)
        self.put("bass", 38, WIDE_SHOT, 0.052, room=0.07)
        self.put("vibes", 74, WIDE_SHOT + 0.043, 0.035, 0.1, 0.45)
