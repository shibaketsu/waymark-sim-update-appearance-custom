"""Sign-text drawing helpers (PIL only, no GL imports).

English-only by design: the fonts shipped with the pixi environments
(DejaVuSans) have no CJK coverage, so Japanese names appear only in
instructions and floor-map labels, not on rendered signs.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

Vec3 = tuple[float, float, float]

_MIN_FONT_PX = 7


def _font_candidates() -> list[Path]:
    candidates = [Path(sys.prefix) / "fonts" / "DejaVuSans.ttf"]
    try:
        import matplotlib

        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")
    except ImportError:
        pass
    candidates.append(Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    return candidates


@lru_cache(maxsize=16)
def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """A sans font at `size` px; never raises (bitmap default as last resort)."""
    for path in _font_candidates():
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow without scalable default
        return ImageFont.load_default()


def contrast_fill(rgb: Vec3) -> tuple[int, int, int]:
    """White or near-black text, whichever contrasts with the plate color."""
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (245, 245, 245) if luminance < 0.55 else (25, 25, 28)


def _fit_lines(draw: ImageDraw.ImageDraw, text: str, box_w: int, box_h: int, max_lines: int):
    """(lines, font) fitting inside box_w x box_h; shrinks, then wraps once."""
    for wrap in (False, True) if max_lines > 1 and " " in text else (False,):
        if wrap:
            words = text.split(" ")
            # split at the space nearest the middle of the string
            mid = min(
                range(1, len(words)),
                key=lambda i: abs(len(" ".join(words[:i])) - len(text) / 2),
            )
            lines = [" ".join(words[:mid]), " ".join(words[mid:])]
        else:
            lines = [text]
        size = int(box_h / len(lines) * 0.72)
        while size >= _MIN_FONT_PX:
            font = load_font(size)
            if all(draw.textlength(line, font=font) <= 0.92 * box_w for line in lines):
                return lines, font
            size -= 1
    return [text], load_font(_MIN_FONT_PX)


def draw_label(
    img: Image.Image,
    text: str,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    bg: tuple[int, int, int] | None = None,
    border: tuple[int, int, int] | None = None,
    max_lines: int = 2,
) -> None:
    """Draw centered `text` inside `box` = (x0, y0, x1, y1), mutating `img`.

    Optionally fills a plate (`bg`) with a 1px `border` first. Long labels wrap
    at the middle space (up to `max_lines`) and shrink to fit; never raises.
    """
    x0, y0, x1, y1 = box
    drawer = ImageDraw.Draw(img)
    if bg is not None:
        drawer.rectangle(box, fill=bg, outline=border, width=1 if border else 0)
    lines, font = _fit_lines(drawer, text, x1 - x0, y1 - y0, max_lines)
    line_h = (y1 - y0) / len(lines)
    for i, line in enumerate(lines):
        cy = y0 + (i + 0.5) * line_h
        drawer.text(((x0 + x1) / 2, cy), line, font=font, fill=fill, anchor="mm")
