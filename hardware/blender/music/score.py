"""Play the chart with distinct lead, answering and rhythm parts."""

import math
from functools import cache
from itertools import pairwise

import numpy as np

from hardware.blender.animation.timing import FRAME_CLOSE, RAIL_TRANSFER
from hardware.blender.chapters import FPS, SAMPLE_RATE
from hardware.blender.music.arrangement import (
    CHORDS,
    MOVEMENTS,
    WEBCAM_SEATED,
    WIDE_SHOT,
    Line,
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


# Lead and answering instruments. The answer sits across the stereo field.
_PLAYERS = {
    "pick": ("felt", "vibes"),
    "step": ("felt", "nylon"),
    "drive": ("tines", "felt"),
    "weave": ("nylon", "tines"),
    "float": ("bow", "felt"),
    "solo": ("felt", "tines"),
}
_LEVELS = {"felt": 0.062, "nylon": 0.067, "vibes": 0.041, "tines": 0.055, "bow": 0.043}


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
                source[: int(gate * SAMPLE_RATE)].copy(),
                min(0.45 if voice == "bow" else 0.19, gate * 0.36),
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

    def chord(
        self, voice: str, chord: str, time: float, gain: float, length: float
    ) -> None:
        """Roll the chord from the thumb up. Let the inner voices recede."""
        for i, pitch in enumerate(CHORDS[chord][1]):
            level = gain * (0.82 if i in (1, 2) else 1)
            self.put(voice, pitch, time, level, (pitch - 60) / 26, 0.36, length)
            time += self.rng.uniform(0.011, 0.023)

    def opening(self) -> None:
        # First statement of the four notes over an open fifth.
        self.put("bass", 38, 0.05, 0.05, room=0.08, gate=3.2)
        self.put("nylon", 57, 0.12, 0.044, -0.31)
        self.put("nylon", 62, 0.47, 0.031, -0.31)
        self.put("bow", 57, 0.32, 0.017, -0.32, 0.48, 3.2)
        for at, pitch, gain in (
            (0.16, 66, 0.064),
            (0.69, 69, 0.053),
            (1.22, 76, 0.062),
            (2.28, 74, 0.052),
        ):
            self.put("felt", pitch, at, gain, 0.09, 0.48, 2.4)
        self.chord("tines", "Gmaj7", 3.23, 0.024, 2.85)
        self.put("bass", 43, 3.26, 0.044, room=0.08, gate=2.8)
        for time, pitch in ((3.94, 71), (4.47, 69), (5.0, 66)):
            self.put("vibes", pitch, time, 0.029, -0.24, 0.55, 1.85)
        # Leave the tap exposed. A bright harmonic comes back off the glass.
        self.put("wood", 69, 167 / FPS, 0.073, -0.08)
        self.put("vibes", 81, 174 / FPS, 0.028, 0.25, 0.54)
        self.chord("felt", "Asus", 7.31, 0.025, 2.12)
        self.put("bass", 33, 7.34, 0.037, room=0.06, gate=2.0)
        self.put("nylon", 64, 8.44, 0.036, -0.28)
        self.put("nylon", 69, 9.10, 0.029, -0.28)
        self.put("air", 1, cue(2) - 2.65, 0.0035)

    def percussion(self, style: str, bar: int, start: float, beat: float) -> None:
        # Soft kick, brushes slightly behind the beat, steel rim on the motors.
        drive = style == "drive"
        seed = int(self.rng.integers(16))
        if style != "weave":
            self.put("kick", 0, start, 0.108 if drive else 0.083, room=0.04)
            if bar < 3:
                at = (2.5, 2, 1.75)[bar]
                self.put(
                    "kick", 0, start + beat * at, 0.069 if drive else 0.049, room=0.04
                )
            if drive and bar == 2:
                self.put("kick", 0, start + 3.55 * beat, 0.049, room=0.04)
        for at in (1, 3) if bar < 3 else (1,):
            time = start + beat * at + self.rng.uniform(0.011, 0.025)
            self.put("brush", seed + at, time, 0.023 if drive else 0.014, -0.23)
            if drive or (style == "weave" and at == 3):
                self.put("rim", seed, time + 0.003, 0.026 if drive else 0.015, 0.17)
        for i in range(3 if bar == 3 else 4):
            time = start + beat * (i + 0.54) + self.rng.uniform(-0.009, 0.009)
            gain = (0.012 if drive else 0.008) * (1 if i % 2 == 0 else 0.62)
            self.put("sand", seed + i, time, gain, 0.37, 0.13)
            if drive and i in (1, 3):
                self.put("sand", seed + i + 9, time + 0.22 * beat, 0.0045, 0.33, 0.12)

    def bass(self, busy: bool, bar: int, chord: str, start: float, beat: float) -> None:
        """Vary the pickup into the next bar. Clear beat four at the cadence."""
        root, notes = CHORDS[chord]
        if not busy or bar == 3:
            self.put("bass", root, start, 0.05, room=0.08, gate=beat * 3.6)
            return
        at = (2.54, 1.55, 2.0)[bar]
        pickup = (root + 12, notes[1] - 12, notes[0] - 12)[bar]
        self.put("bass", root, start, 0.064, room=0.065, gate=(at - 0.18) * beat)
        self.put("bass", pickup, start + at * beat, 0.042, room=0.06, gate=beat * 0.85)
        if bar == 1:
            self.put(
                "bass", root, start + 3.05 * beat, 0.044, room=0.06, gate=beat * 0.76
            )

    def accompaniment(
        self, style: str, chord: str, bar: int, start: float, beat: float
    ) -> None:
        root, notes = CHORDS[chord]
        if style == "solo":
            self.put("felt", root, start, 0.05, -0.09, 0.36, beat * 4)
            self.chord("felt", chord, start + 0.055, 0.027, beat * 3.92)
            # A single left-hand answer in the gaps between rolled chords.
            if bar in (0, 2):
                self.put("felt", notes[1], start + beat * 2.55, 0.022, -0.24, 0.48)
            return

        busy = style in ("step", "drive", "weave")
        if busy:
            self.percussion(style, bar, start, beat)
        self.bass(busy, bar, chord, start + 0.012, beat)

        if style == "step":
            delay = (0.03, 0.53, 0.03, 0.03)[bar]
            self.chord("tines", chord, start + delay * beat, 0.029, beat * 2.65)
            for at, tone in ((0.54, 1), (1.55, 3), (3.03, 2)):
                if bar < 3 or at < 2:
                    self.put(
                        "nylon",
                        notes[tone],
                        start + beat * at,
                        0.027,
                        -0.34,
                        0.32,
                        beat * 1.25,
                    )
        elif style == "drive":
            # The left hand accents 3 + 3 + 2 eighths. The last bar opens out.
            if bar < 3:
                for at, level in ((0.02, 0.032), (1.54, 0.024), (3, 0.021)):
                    self.chord("felt", chord, start + at * beat, level, beat * 0.98)
            self.put("nylon", notes[2], start + 2.55 * beat, 0.032, -0.36, 0.33, beat)
        elif style == "float":
            self.chord("felt", chord, start, 0.024, beat * 3.85)
            self.put("nylon", notes[1], start + 2.53 * beat, 0.024, -0.33, 0.45)
        else:
            self.put("tines", notes[2], start + 0.03, 0.026, 0.17, 0.4)
            for i, (at, tone) in enumerate(_PICK[bar]):
                right = style == "weave" and i % 2 == 1
                time = start + beat * at + self.rng.uniform(-0.007, 0.009)
                gain = (0.039 if style == "pick" else 0.032) * self.rng.uniform(
                    0.78, 1.07
                )
                self.put(
                    "wood" if right else "nylon",
                    notes[tone],
                    time,
                    gain,
                    0.38 if right else -0.32,
                    0.36,
                    beat * 1.92,
                )

        if style in ("float", "weave"):
            for i, pan in ((0, -0.54), (2, 0.51)):
                self.put(
                    "bow",
                    notes[i],
                    start - 0.14,
                    0.016 if style == "float" else 0.011,
                    pan,
                    0.48,
                    beat * 4.44,
                )

    def line(
        self, notes: Line, voice: str, start: float, beat: float, *, answer: bool
    ) -> None:
        """Shape attacks around the next note, with breathing space at rests."""
        if not notes:
            return
        level = _LEVELS[voice]
        legato = 0.27 if voice == "bow" else 0.08
        # Resolve a two-bar call before the other player takes the line.
        stop = 8 if notes[-1][0] < 8 else 16
        for (at, pitch), (until, _) in pairwise((*notes, (stop, 0))):
            gap = until - at
            # Give sustained notes more weight and tuck the pickup notes under.
            emphasis = 0.78 if gap < 1 else 1.0
            gain = level * emphasis * self.rng.uniform(0.91, 1.05)
            if answer:
                gain *= 0.81
            attack = -0.105 if voice == "bow" else self.rng.uniform(0.003, 0.021)
            length = min(gap, 2.45) * beat + legato
            self.put(
                voice,
                pitch,
                start + at * beat + attack,
                gain,
                -0.2 if answer else 0.13,
                0.44,
                length,
            )

    def phrase(self, phrase: Phrase, start: float, beat: float) -> None:
        for bar, chord in enumerate(phrase.chords.split()):
            self.accompaniment(phrase.style, chord, bar, start + 4 * beat * bar, beat)
        lead, reply = _PLAYERS[phrase.style]
        self.line(phrase.melody, lead, start, beat, answer=False)
        self.line(phrase.answer, reply, start, beat, answer=True)

    def play(self) -> None:
        self.opening()
        for (start, phrases), (end, _) in pairwise((*MOVEMENTS, (WIDE_SHOT, ()))):
            beat = (end - start) / (16 * len(phrases))
            for i, phrase in enumerate(phrases):
                time = start + i * 16 * beat
                if time >= len(self.mix) / SAMPLE_RATE:
                    break
                self.phrase(phrase, time, beat)

        # Punctuation follows the picture independently of the musical pulse.
        self.put("wood", 74, cue(2, FRAME_CLOSE[1]), 0.043, -0.1)
        self.put("air", 2, cue(10, RAIL_TRANSFER[1]) - 2.65, 0.005, 0.13)
        self.put("wood", 69, cue(15, 35.904), 0.043)
        self.put("vibes", 71, cue(22, 53.79), 0.032, -0.14, 0.46)
        self.put("wood", 69, WEBCAM_SEATED, 0.032, -0.11)
        self.chord("felt", "D6", WIDE_SHOT, 0.036, 2.5)
        self.put("bass", 38, WIDE_SHOT, 0.052, room=0.07)
        self.put("vibes", 74, WIDE_SHOT + 0.043, 0.033, 0.12, 0.49)
