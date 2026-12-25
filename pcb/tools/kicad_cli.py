"""Locate KiCad and adapt its CLI to the host installation."""

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


def find_cli() -> str:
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


def kicad_environment(cli: str, work: Path) -> dict[str, str]:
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


class KiCad:
    """Run commands with one private workspace and consistent diagnostics."""

    def __init__(self, work: Path, *, verbose: bool) -> None:
        self.cli = find_cli()
        self.verbose = verbose
        self.env = kicad_environment(self.cli, work)

    def __call__(self, *args: str | Path, capture: bool = False) -> str | None:
        result = subprocess.run(
            [self.cli, *map(str, args)],
            env=self.env,
            text=True,
            errors="replace",
            stdout=subprocess.PIPE if capture or not self.verbose else None,
        )
        if result.stdout and (
            result.returncode
            or re.search(
                r"\b(?:warning|error|fatal)\s*:|^\s*(?:warning|error|fatal)\b",
                result.stdout,
                re.IGNORECASE | re.MULTILINE,
            )
        ):
            print(result.stdout.rstrip(), file=sys.stderr)
        result.check_returncode()
        return result.stdout

    def export(self, source: Path, kind: str, target: Path, *options: str) -> None:
        editor = {".kicad_pcb": "pcb", ".kicad_sch": "sch"}[source.suffix]
        self(editor, "export", kind, *options, "-o", target, source)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
