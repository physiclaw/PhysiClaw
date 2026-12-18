"""Rasterize the phone and end card in the host Python environment."""

import subprocess
from pathlib import Path

from hardware.blender.animation import handset

BRAND = """<g transform="translate(-180 0)">@CRAB@</g>
  <text x="0" y="332" text-anchor="middle" font-family="Adwaita Sans,@FALLBACK@" font-size="137"
    font-weight="700" letter-spacing="-2" fill="#18181b">PhysiClaw<tspan
    font-weight="600" fill="#d4511a">.ai</tspan></text>"""

DISPLAY = {
    "end": f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" width="3840" height="2160">
  <rect width="1920" height="1080" fill="#f3f5f5"/>
  <g transform="translate(960 336)">{BRAND}</g>
</svg>
""",
    "home": f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 2868" width="1320" height="2868">
  <rect width="1320" height="2868" fill="#fff"/>
  <!-- Physical camera cutout. The rest of the display is full screen. -->
  <rect x="472" y="42" width="376" height="110" fill="#020307" rx="55"/>
  <circle cx="790" cy="97" r="26" fill="#0b1018"/>
  <circle cx="790" cy="97" r="16" fill="#080e14"/>
  <circle cx="798" cy="91" r="6" fill="#193152"/>
  <!-- Center the crab above its wordmark, leaving room for the tools button. -->
  <g transform="translate(660 1426)">{BRAND}</g>
</svg>
""",
    "icon": """<svg xmlns="http://www.w3.org/2000/svg" viewBox="-165 -165 330 330" width="660" height="660">
  <rect x="-165" y="-165" width="330" height="330" fill="black"/>
  <!-- Screwdriver behind the open-end wrench. -->
  <g transform="rotate(-45)" fill="white">
    <path d="M-16-133H16L22-96 12-79V28H-12V-79L-22-96Z"/>
    <path d="M-27 21H27Q38 21 38 32V38L31 47V107A31 31 0 0 1-31 107V47L-38 38V32Q-38 21-27 21Z"/>
    <path d="M0 62V109" fill="none" stroke="black" stroke-width="10" stroke-linecap="round"/>
  </g>
  <g transform="rotate(45)" fill="white">
    <path d="M0-51V60" stroke="black" stroke-width="64"/>
    <path d="M-20-38A52 52 0 0 1-26-131Q-21-134-21-128V-87L0-73 21-87V-128Q21-134 26-131A52 52 0 0 1 20-38V77A34 34 0 1 1-20 77Z"/>
    <circle cy="104" r="13" fill="black"/>
  </g>
</svg>
""",
}


def render(name: str, work: Path, converter: str | None) -> None:
    """Rasterize the local vector layers, including the manual's crab mark."""

    # librsvg resolves the system sans-serif family. Give resvg explicit alternatives.
    fonts = (
        "sans-serif" if converter else "Arial,Liberation Sans,DejaVu Sans,sans-serif"
    )
    svg = DISPLAY[name].replace("@FALLBACK@", fonts)
    if "@CRAB@" in svg:
        mark = (
            handset.CRAB.read_text(encoding="utf-8")
            .split(">", 1)[1]
            .rsplit("</svg>", 1)[0]
        )
        svg = svg.replace("@CRAB@", mark)
    if name == "home":
        # Compensate for the bright OLED under the studio AgX transform.
        # This value renders as the manual's #d4511a on the white screen.
        svg = svg.replace("#d4511a", "#6e240c")
    path = work / f"{name}.png"
    if converter:
        subprocess.run([converter, "-o", path], input=svg.encode(), check=True)
        return

    from resvg_py import svg_to_bytes

    path.write_bytes(svg_to_bytes(svg_string=svg, skip_system_fonts=name == "icon"))
