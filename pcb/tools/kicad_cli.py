"""Locate KiCad and adapt its CLI to the host installation."""

import os
import platform
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET


def find_cli():
    cli = os.environ.get("KICAD_CLI") or shutil.which("kicad-cli")
    if not cli:
        default_paths = {
            "Darwin": Path("/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli"),
            "Windows": Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
            / "KiCad/10.0/bin/kicad-cli.exe",
        }
        default_cli = default_paths.get(platform.system())
        if default_cli and default_cli.is_file():
            cli = str(default_cli)
    if not cli:
        raise ValueError(
            "Put KiCad 10 or newer on PATH, or set KICAD_CLI to its executable."
        )
    return cli


def kicad_environment(cli, work):
    env = os.environ.copy()
    if platform.system() != "Darwin":
        return env

    # KiCad CLI instances otherwise share the same wxWidgets lock file.
    scratch = work / "tmp"
    scratch.mkdir()
    env["TMPDIR"] = str(scratch)

    # The macOS bundle's Fontconfig can choke on newer system Fontconfig rules.
    in_bundle = Path(shutil.which(cli) or cli).resolve().parts[-3:-1] == (
        "Contents",
        "MacOS",
    )
    if in_bundle and not {"FONTCONFIG_FILE", "FONTCONFIG_PATH"}.intersection(env):
        config = ET.Element("fontconfig")
        for path in ("/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts"):
            ET.SubElement(config, "dir").text = path
        ET.SubElement(config, "cachedir").text = str(scratch / "font-cache")
        fonts = scratch / "fonts.conf"
        ET.ElementTree(config).write(fonts, encoding="utf-8", xml_declaration=True)
        env["FONTCONFIG_FILE"] = str(fonts)
    return env


def export_board_step(pcb, target, run):
    options: tuple[str, ...] = ()
    if platform.system() == "Darwin":
        # KiCad's macOS STEP exporter reads destination attributes before writing.
        target.touch()
        options = ("--force",)
    run("pcb", "export", "step", "--board-only", *options, "-o", target, pcb)
