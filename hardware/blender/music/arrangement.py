"""Four Corners. Each line of the chart is four bars of 4/4."""

from dataclasses import dataclass
from typing import Literal

from hardware.blender.chapters import CHAPTERS, FPS


def cue(chapter: int, pose: float | None = None) -> float:
    """Time in the film of a cut or the first frame reaching an assembly pose."""
    cut = CHAPTERS[chapter - 1]
    frame = 0 if pose is None else int(cut.times().searchsorted(pose))
    return (cut.offset + frame) / FPS


# Bass and four upper voices in MIDI notes. Common tones stay in the same octave.
CHORDS = {
    "D": (38, (54, 57, 62, 64)),
    "Dmaj9": (38, (54, 57, 61, 64)),
    "D6": (38, (54, 59, 62, 64)),
    "D/F#": (42, (52, 57, 62, 66)),
    "D/A": (45, (54, 57, 62, 64)),
    "D7": (38, (54, 57, 60, 64)),
    "Bm7": (35, (54, 57, 62, 66)),
    "Bm11": (35, (50, 57, 61, 64)),
    "B7": (35, (51, 57, 61, 66)),
    "Gmaj7": (43, (50, 54, 59, 62)),
    "G6": (43, (52, 57, 59, 62)),
    "Gm6": (43, (52, 55, 58, 62)),
    "G/B": (35, (50, 55, 59, 62)),
    "Em9": (40, (50, 55, 59, 66)),
    "Em7": (40, (50, 55, 59, 64)),
    "E9": (40, (50, 56, 59, 66)),
    "F#m7": (42, (52, 57, 61, 66)),
    "F#7": (42, (52, 58, 61, 66)),
    "Asus": (33, (52, 55, 59, 62)),
    "A": (33, (52, 57, 61, 64)),
    "A13": (33, (55, 59, 61, 66)),
    "Amaj9": (33, (52, 56, 59, 61)),
    "Cmaj9": (36, (52, 55, 59, 62)),
    "Am7": (33, (52, 55, 60, 64)),
}

Line = tuple[tuple[float, int], ...]


@dataclass(frozen=True)
class Phrase:
    chords: str
    style: Literal["pick", "step", "drive", "weave", "float", "solo"]
    melody: Line = ()
    answer: Line = ()


WEBCAM_SEATED = cue(23, 54.9496)
WIDE_SHOT = cue(23, 55.895)

# Beat from the start of the phrase, MIDI pitch. A second player can enter
# in the rests or hold a counterline under the tune.
# fmt: off
# F#–A–E–D. The four notes open out, then settle by a step.
THEME = ((0, 66), (0.75, 69), (1.5, 76), (3, 74), (5.5, 71), (6.25, 69), (7, 66))
ECHO = ((9, 62), (9.75, 66), (10.5, 71), (12.5, 69), (14, 64))
JOIN = ((1.5, 64), (2, 66), (3, 69), (3.5, 73), (4, 74), (6.5, 71))
REPLY = ((8.5, 67), (10, 66), (11.5, 64), (13, 61), (14.5, 64))
# The two flips in chapter 03. The answer reverses the opening contour.
RISE = ((0, 66), (0.75, 69), (1.5, 76), (3, 74), (5, 78), (7.5, 76),
        (8.25, 74), (11, 69), (13, 71))
FALL = ((11, 74), (11.75, 71), (12.5, 64), (14, 66))
SWAY = ((0.5, 71), (1.5, 69), (2, 66), (3.75, 64), (5, 66), (6, 69),
        (9.25, 64), (10, 62), (11.5, 59), (13.5, 61))
BRIDGE = ((2, 62), (4, 64), (6.5, 66), (7, 69), (8, 71))
# Short exchanges for the paired wheels. The second starts off the beat.
ROUND = ((0.5, 69), (1, 71), (2.5, 74), (3.25, 76), (4, 74), (6, 71))
ROUND_BACK = ((8.5, 69), (9.25, 66), (10, 64), (11.5, 62), (13, 64), (14, 69))
SKIP = ((1, 66), (1.5, 69), (2, 71), (3.5, 74), (4.5, 71), (5.5, 69),
        (7, 66), (8.5, 64), (10, 62), (11, 66))
PICKUP = ((12.75, 64), (13.5, 69), (14, 71), (15.5, 73))
LOW = ((0.5, 54), (2.5, 57), (4, 59), (6, 57), (9, 54), (12, 52))
# A minor-key variation for the motors. Each motor gets a different ending.
MOTOR = ((0, 71), (1.5, 66), (2.25, 69), (3.5, 71), (5, 73), (6, 69))
LEFT = ((8, 67), (8.75, 71), (9.5, 74), (11.5, 71), (13, 69), (14.5, 66))
RIGHT = ((8.5, 74), (9.5, 71), (10.25, 69), (11.5, 67), (12, 66), (15, 64))
RUN = ((0.5, 64), (1.25, 66), (2, 67), (3.5, 71), (5, 69), (6, 66),
       (7.5, 69), (8, 71), (10, 74), (11, 71), (13.5, 69), (14, 64))
# Longer lines for the moving carriage and two interlocking belts.
SPAN = ((0, 69), (2.5, 76), (4, 78), (6.5, 74), (8, 73), (10, 71), (13, 69))
UNDER = ((0, 54), (4.5, 59), (8, 57), (10.5, 54), (12, 52))
CROSS = ((0.75, 66), (1.5, 71), (3, 69), (4.75, 64), (5.5, 69), (7, 66))
OVER = ((8, 62), (9.5, 67), (10.5, 71), (12.5, 69), (13.5, 64), (15, 61))
CLIMB = ((0, 62), (1.5, 66), (3, 69), (4.5, 71), (6, 74), (7.5, 76),
         (9, 78), (11, 76), (12.5, 73), (14.5, 69))
LILT = ((1, 73), (2.5, 76), (3, 71), (5.5, 69), (6.25, 68), (7.5, 66))
HOME = ((8, 66), (8.75, 69), (9.5, 76), (11, 74), (13.5, 71), (14.5, 69))
# The stylus section moves to G. Natural C replaces C# here.
STILL = ((0, 67), (1, 71), (2.5, 76), (4.5, 74), (7, 71), (9, 67), (11, 64))
SIGH = ((8.5, 72), (10, 71), (11.5, 67), (12, 69), (14, 64))
ARC = ((1, 64), (2.5, 67), (4, 71), (7, 74), (8.5, 72), (10, 71), (11, 67),
       (12.5, 66), (14, 62))
WIRE = ((0.5, 71), (1.5, 74), (2, 76), (3.5, 74), (5, 71), (6, 67), (7.5, 64))
TAIL = ((9.5, 59), (10.5, 62), (11.5, 64), (13, 67), (14.5, 66))
# A minor subdominant and a suspension hold the last resolution for the cut.
CODA = ((0, 71), (2, 69), (4, 70), (6, 67), (8, 66), (8.75, 69),
        (9.5, 76), (11, 74), (13, 71), (14.5, 64))

MOVEMENTS = (
    # Frame. The rails meet on bar six. The first flip starts phrase five.
    (cue(2), (
        Phrase("Dmaj9 Gmaj7 Bm7 Asus", "pick", THEME, ECHO),
        Phrase("D/F# G6 Em7 A13", "step", JOIN, REPLY),
        Phrase("Bm7 F#m7 Gmaj7 A", "step", SWAY),
        Phrase("Gmaj7 D/F# Em9 Asus", "pick", BRIDGE),
        Phrase("Bm11 Gmaj7 D/A Em9", "float", RISE),
        Phrase("G6 D/F# Em9 A13", "solo", BRIDGE, FALL),
    )),
    # Left rear, right rear, then the two front idlers.
    (cue(4), (
        Phrase("D6 Gmaj7 D/F# Em9", "step", ROUND),
        Phrase("Bm7 D/F# Gmaj7 Asus", "pick", ROUND, ROUND_BACK),
        Phrase("Dmaj9 Gmaj7 Em9 A13", "step", SKIP, PICKUP),
        Phrase("Bm11 Gmaj7 D/A Asus", "weave", LOW),
        Phrase("G6 Bm7 Em7 A13", "step", ROUND, REPLY),
        Phrase("D/F# Gmaj7 Em9 Asus", "pick", SKIP),
        Phrase("D/F# Bm7 Em9 A", "float", BRIDGE, ECHO),
        Phrase("Dmaj9 Gmaj7 Bm11 A", "step", THEME),
        Phrase("Gmaj7 D/F# Em9 A13", "weave", RUN),
        Phrase("D6 D/F# Gmaj7 F#7", "solo", ROUND),
    )),
    (cue(7), (
        Phrase("Bm7 D/A Gmaj7 F#m7", "drive", MOTOR, LEFT),
        Phrase("Em7 Bm7 G6 A", "drive", RUN),
        Phrase("D/F# Gmaj7 Em9 F#7", "pick", JOIN),
        Phrase("Bm11 D/A Gmaj7 F#m7", "drive", MOTOR, RIGHT),
        Phrase("Em9 D/F# G6 A13", "step", SKIP, PICKUP),
        Phrase("F#m7 Gmaj7 D/A A", "weave", LOW),
        Phrase("Dmaj9 Gmaj7 Bm11 Asus", "drive", SPAN),
        Phrase("Bm7 F#m7 G6 A13", "drive", CROSS, OVER),
        Phrase("Gmaj7 Gm6 D/A Asus", "float", ECHO),
    )),
    # The two linear slides, crossbeam and first full travel.
    (cue(10), (
        Phrase("Dmaj9 Gmaj7 Bm11 A", "float", SPAN, UNDER),
        Phrase("G6 D/F# Em9 Asus", "pick", ROUND_BACK),
    )),
    (cue(11), (
        Phrase("Gmaj7 D/F# Em7 A13", "pick", BRIDGE, REPLY),
        Phrase("Bm7 F#m7 Gmaj7 A", "weave", CROSS, OVER),
        Phrase("D6 D/F# Gmaj7 A", "step", CLIMB),
        Phrase("Amaj9 F#m7 Bm11 E9", "step", LILT),
        Phrase("Amaj9 F#m7 Dmaj9 Bm7", "weave", LILT, HOME),
        Phrase("Gmaj7 D/F# Bm11 A13", "float", LOW),
    )),
    (cue(13), (
        Phrase("D6 Gmaj7 Em9 Asus", "pick", ROUND, ROUND_BACK),
        Phrase("D/F# Gmaj7 Em9 A", "step", SKIP),
        Phrase("Bm7 F#m7 Gmaj7 A", "weave", CROSS, LEFT),
        Phrase("Em7 D/F# Gmaj7 A13", "step", RUN),
        Phrase("Dmaj9 Gmaj7 Bm7 A", "pick", THEME, ECHO),
        Phrase("Gmaj7 Gm6 D/A F#7", "solo"),
    )),
    # The lower belt runs in B minor. The upper line brightens into A major.
    (cue(14), (
        Phrase("Bm7 F#m7 G6 A", "weave", CROSS, OVER),
        Phrase("Bm7 D/A Gmaj7 F#m7", "drive", MOTOR),
        Phrase("Em7 D/F# G6 A", "drive", RUN),
        Phrase("Bm7 F#m7 Gmaj7 A13", "weave", LOW, RIGHT),
        Phrase("D6 Gmaj7 Em9 A", "drive", CLIMB),
        Phrase("Gmaj7 D/F# Em9 Asus", "pick", ECHO),
        Phrase("Bm7 F#m7 G6 A", "weave", CROSS),
        Phrase("Amaj9 F#m7 Bm7 E9", "step", LILT),
        Phrase("Amaj9 F#m7 Dmaj9 Bm11", "drive", LILT, HOME),
        Phrase("Em7 D/F# Gmaj7 A13", "drive", RUN),
        Phrase("D6 Gmaj7 Bm11 A", "weave", SPAN, UNDER),
        Phrase("Gmaj7 D/F# Em9 D7", "float", BRIDGE),
    )),
    # Quiet hands for the stylus. No drums for these three chapters.
    (cue(16), (
        Phrase("Gmaj7 Em7 Cmaj9 D", "solo", STILL),
        Phrase("Cmaj9 G/B Am7 D", "float", ARC),
        Phrase("G6 Em7 Cmaj9 Am7", "pick", WIRE, SIGH),
        Phrase("Cmaj9 G/B Em7 D", "solo", TAIL),
        Phrase("Gmaj7 Em9 Cmaj9 D7", "float", STILL),
        Phrase("Em7 G/B Cmaj9 D", "pick", ARC),
        Phrase("G6 B7 Em9 A13", "solo", ECHO),
        Phrase("Gmaj7 Gm6 D/A Asus", "float", CODA),
    )),
    # Phone bed, then the controller and drivers.
    (cue(19), (
        Phrase("Dmaj9 Gmaj7 Bm7 A", "pick", THEME),
        Phrase("D/F# G6 Em7 A13", "step", JOIN, REPLY),
        Phrase("Bm7 F#m7 Gmaj7 A", "weave", MOTOR, OVER),
        Phrase("Dmaj9 Gmaj7 Bm11 A", "float", SPAN),
        Phrase("Bm7 F#m7 Gmaj7 A13", "step", SWAY),
        Phrase("Em7 D/F# G6 Asus", "weave", RUN),
        Phrase("Bm7 D/A Gmaj7 F#m7", "drive", MOTOR, RIGHT),
        Phrase("D6 Gmaj7 Em9 A13", "drive", CLIMB),
        Phrase("Gmaj7 D/F# Em9 F#7", "pick", BRIDGE),
    )),
    (cue(21), (
        Phrase("Bm11 F#m7 Gmaj7 A", "weave", CROSS, OVER),
        Phrase("Em7 D/F# Gmaj7 Asus", "step", RUN),
        Phrase("D6 Gmaj7 Bm11 A", "weave", SPAN),
        Phrase("Gmaj7 D/F# Em9 D7", "float", TAIL),
        Phrase("Gmaj7 Em7 Cmaj9 Am7", "pick", WIRE, SIGH),
        Phrase("Cmaj9 G/B Am7 D", "solo", ARC),
        Phrase("G6 B7 Em9 A13", "pick", ECHO),
        Phrase("Bm7 F#m7 G6 A", "weave", CROSS, LEFT),
        Phrase("Em9 D/F# Gmaj7 Asus", "float", BRIDGE),
    )),
    (cue(23), (
        Phrase("Dmaj9 Gmaj7 Bm7 A", "step", THEME, ECHO),
        Phrase("D/F# G6 Em7 A13", "drive", JOIN, REPLY),
        Phrase("D6 Gmaj7 Bm11 A", "weave", CLIMB),
    )),
    (WEBCAM_SEATED, (
        Phrase("Dmaj9 Gmaj7 Bm11 A", "float", SPAN, UNDER),
        Phrase("Gmaj7 Gm6 D/A Asus", "solo", CODA),
    )),
)
# fmt: on
