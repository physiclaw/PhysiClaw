"""Named icons and illustrations used by the hardware documents."""

from hardware.documents.assets.svg import SvgFigures, SvgIcons
from hardware.documents.assets.svg import load_svg as load_svg

icon = SvgIcons()
figure = SvgFigures()

# Authored note names shared by validation and rendering; SVGs stay lazy.
NOTE_ICONS = {"info": lambda: icon.info_svg}
