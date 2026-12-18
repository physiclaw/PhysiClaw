"""Little Movements. Each line of the chart is four bars of 4/4."""

from dataclasses import dataclass
from typing import Literal

from hardware.blender.chapters import CHAPTERS, FPS


def cue(chapter: int, pose: float | None = None) -> float:
    """Time in the film of a cut or the first frame reaching an assembly pose."""
    cut = CHAPTERS[chapter - 1]
    frame = 0 if pose is None else int(cut.times().searchsorted(pose))
    return (cut.offset + frame) / FPS


# Bass and right hand in MIDI notes. Keep the inner voices close as the bass moves.
CHORDS = {
    "D": (38, (54, 57, 62, 64)),
    "Dmaj9": (38, (54, 57, 61, 64)),
    "D6": (38, (54, 59, 64, 69)),
    "D/F#": (42, (50, 57, 62, 64)),
    "D/A": (45, (54, 57, 62, 64)),
    "Bm7": (35, (54, 57, 62, 66)),
    "Bm11": (35, (50, 57, 61, 64)),
    "G": (43, (50, 57, 59, 62)),
    "Gmaj7": (43, (50, 54, 59, 62)),
    "G6": (43, (52, 57, 59, 62)),
    "Gm6": (43, (52, 55, 58, 62)),
    "Em9": (40, (50, 55, 59, 66)),
    "Em7": (40, (50, 55, 59, 64)),
    "F#m7": (42, (52, 57, 61, 66)),
    "A/C#": (37, (52, 57, 61, 64)),
    "Asus": (33, (52, 57, 59, 62)),
    "A": (33, (52, 57, 61, 64)),
    "A13": (33, (55, 59, 61, 66)),
    "Cmaj9": (36, (52, 55, 59, 62)),
    "Am7": (33, (52, 55, 60, 64)),
}

# Beat from the start of a phrase, MIDI pitch. The opening leap A–E folds
# back to D. Leave space at the ends of lines for the picked responses.
TOUCH = ((0, 69), (0.75, 76), (1.5, 74), (3.5, 69), (4.5, 71), (6, 66))
ANSWER = ((8.5, 66), (9, 69), (10.5, 71), (12, 69), (13.75, 64))
TURN = ((1.5, 66), (2, 69), (3.5, 71), (5, 73), (6.5, 69), (8, 66), (11.5, 64))
LIFT = ((2.5, 69), (3, 71), (4, 74), (6.5, 76), (7, 78), (9.5, 76), (11, 74))
THREAD = ((0.5, 71), (1.5, 69), (2.25, 66), (4, 64), (7.5, 66), (8.5, 69), (10, 64))
DRIFT = ((5, 67), (6, 71), (7.5, 74), (9, 76), (11.5, 71), (12, 69))
RETURN = (
    (0, 69),
    (0.75, 76),
    (1.5, 74),
    (4, 71),
    (6, 69),
    (8, 67),
    (10.5, 64),
    (13, 62),
)


@dataclass(frozen=True)
class Phrase:
    chords: str
    style: Literal["pick", "step", "drive", "weave", "float", "solo"]
    melody: tuple[tuple[float, int], ...] = ()


WEBCAM_SEATED = cue(23, 54.9496)
WIDE_SHOT = cue(23, 55.895)

# Fit whole phrases between cues. The beat is steady within each movement.
# fmt: off
MOVEMENTS = (
    # Frame. The feet turn over at the start of the fifth phrase.
    (cue(2), (
        Phrase("Dmaj9 Gmaj7 Bm7 Asus", "pick", TOUCH),
        Phrase("D/F# G6 Em9 A", "step", ANSWER),
        Phrase("D A/C# Bm7 Gmaj7", "step", TURN),
        Phrase("Em9 D/F# G6 A13", "pick"),
        Phrase("Bm11 Gmaj7 D/F# Em7", "float", THREAD),
        Phrase("G6 D/F# Em9 Asus", "pick", ANSWER),
    )),
    # Rear and front idlers. Trade the two halves of the melody.
    (cue(4), (
        Phrase("D6 Dmaj9 G6 Gmaj7", "step"),
        Phrase("F#m7 Bm7 Em9 A13", "step", ANSWER),
        Phrase("Gmaj7 D/F# Em7 Asus", "pick", TOUCH),
        Phrase("D6 Dmaj9 G6 A", "step", TURN),
        Phrase("Bm7 F#m7 G6 A", "step"),
        Phrase("Em9 D/F# G6 Gm6", "float", THREAD),
        Phrase("D/A G6 D/F# Em9", "pick"),
        Phrase("Bm7 A/C# D6 Gmaj7", "step", TURN),
        Phrase("Em9 Bm7 G6 Asus", "step", LIFT),
        Phrase("Gmaj7 D/F# Em9 A", "pick", ANSWER),
    )),
    # Motors A and B, then drive pulleys.
    (cue(7), (
        Phrase("Bm7 D/A Gmaj7 F#m7", "drive", THREAD),
        Phrase("Em9 G6 Bm11 A", "drive"),
        Phrase("Gmaj7 D/F# Em9 Asus", "step", ANSWER),
        Phrase("Bm7 D/A Gmaj7 F#m7", "drive", LIFT),
        Phrase("Em9 D/F# G6 A", "drive", TURN),
        Phrase("G6 Bm7 A A", "pick"),
        Phrase("D6 A/C# Bm7 Gmaj7", "drive", TURN),
        Phrase("D/F# Em7 G6 Asus", "drive", DRIFT),
        Phrase("Gmaj7 Gm6 D/A Asus", "float"),
    )),
    # Y rails, crossbeam and first travel check.
    (cue(10), (
        Phrase("Dmaj9 Gmaj7 Bm11 A", "float", TOUCH),
        Phrase("G6 D/F# Em9 Asus", "pick", ANSWER),
    )),
    (cue(11), (
        Phrase("Gmaj7 D/F# Em9 Bm7", "step", THREAD),
        Phrase("G6 Bm7 D/A A", "weave"),
        Phrase("Em9 G6 Bm11 A", "weave", DRIFT),
        Phrase("Gmaj7 D/F# Em9 Asus", "step"),
        Phrase("Dmaj9 Gmaj7 Bm11 A", "weave", LIFT),
        Phrase("Em7 D/F# G6 A13", "float", ANSWER),
    )),
    # Gantry idlers.
    (cue(13), (
        Phrase("D6 G6 D/A Gmaj7", "pick"),
        Phrase("D/F# Em7 G6 A", "step", DRIFT),
        Phrase("Bm7 A/C# D6 Gmaj7", "step", TURN),
        Phrase("Em9 F#m7 G6 A", "weave"),
        Phrase("Dmaj9 Gmaj7 Em9 A", "weave", TOUCH),
        Phrase("Gmaj7 Gm6 D/A Asus", "pick", ANSWER),
    )),
    # Lower and upper belts. Interlocking eighths, then a held suspension
    # as both axes return to centre.
    (cue(14), (
        Phrase("Bm7 F#m7 G6 A", "weave", THREAD),
        Phrase("Bm7 D/A Gmaj7 Em9", "drive"),
        Phrase("D/F# G6 Em9 A", "drive", ANSWER),
        Phrase("Bm7 A/C# D Gmaj7", "weave", TURN),
        Phrase("Em9 Bm7 G6 A", "drive", LIFT),
        Phrase("Gmaj7 D/F# Em9 Asus", "pick"),
        Phrase("Bm7 F#m7 G6 A", "weave", TURN),
        Phrase("Bm7 D/A Gmaj7 Em9", "weave"),
        Phrase("F#m7 Gmaj7 Em9 A13", "drive", TOUCH),
        Phrase("D6 A/C# Bm7 Gmaj7", "drive", TURN),
        Phrase("Em9 G6 Bm11 A", "drive", DRIFT),
        Phrase("Gmaj7 D/F# Em9 Asus", "float"),
    )),
    # Stylus close-ups. Drop the kit and let the harmony move into G.
    (cue(16), (
        Phrase("D6 Gmaj7 Em9 Asus", "solo", TOUCH),
        Phrase("D/F# G6 Cmaj9 G6", "float", DRIFT),
        Phrase("Em7 Cmaj9 G6 D/F#", "pick"),
        Phrase("Gmaj7 Em7 Cmaj9 Am7", "pick", DRIFT),
        Phrase("G6 D/F# Em7 Cmaj9", "solo", THREAD),
        Phrase("Am7 Em7 G6 D/A", "float", DRIFT),
        Phrase("Gmaj7 Bm7 Em9 A", "pick", LIFT),
        Phrase("G6 Gm6 D/A A", "solo", ANSWER),
    )),
    # Bed and controller.
    (cue(19), (
        Phrase("Dmaj9 Gmaj7 Bm7 A", "pick", TOUCH),
        Phrase("G6 D/F# Em9 A13", "step", ANSWER),
        Phrase("D6 A/C# Bm7 Gmaj7", "step"),
        Phrase("Em9 Gmaj7 D/A Asus", "float", DRIFT),
        Phrase("Bm7 F#m7 G6 A", "step", THREAD),
        Phrase("D/F# G6 Em9 A", "weave"),
        Phrase("Bm7 D/A G6 Em9", "drive", LIFT),
        Phrase("D6 A/C# Bm7 A", "drive", TURN),
        Phrase("Gmaj7 D/F# Em9 A13", "step"),
    )),
    # Cable wrap and wiring.
    (cue(21), (
        Phrase("Bm11 Gmaj7 D/F# A", "weave", THREAD),
        Phrase("Em9 G6 Bm11 A", "weave"),
        Phrase("D6 Bm7 G6 Asus", "step", LIFT),
        Phrase("D/F# Em7 G6 Asus", "float", DRIFT),
        Phrase("Gmaj7 D/F# Em9 Bm7", "pick"),
        Phrase("Cmaj9 Em7 G6 D/A", "pick", DRIFT),
        Phrase("Gmaj7 D/F# Em9 A", "weave", ANSWER),
        Phrase("Bm7 F#m7 G6 A", "weave", THREAD),
        Phrase("Em9 D/F# G6 Asus", "float"),
    )),
    # Webcam, then a slower reprise from the moment it seats.
    (cue(23), (
        Phrase("Dmaj9 Gmaj7 Bm11 A", "step", TOUCH),
        Phrase("G6 D/F# Em9 A13", "drive", ANSWER),
        Phrase("Bm7 D/A Gmaj7 Asus", "weave", LIFT),
    )),
    (WEBCAM_SEATED, (
        Phrase("D6 Gmaj7 Em9 D/A", "float", RETURN),
        Phrase("Gmaj7 Gm6 D/A Asus", "solo", ANSWER),
    )),
)
# fmt: on
