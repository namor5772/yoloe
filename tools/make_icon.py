"""Draw the app icon, yoloe_app.ico: a camera lens framed by detection-box corners.

    .venv\\Scripts\\python.exe tools\\make_icon.py                    write yoloe_app.ico
    .venv\\Scripts\\python.exe tools\\make_icon.py --preview OUT.png   also save a sheet showing every size

An .ico file holds the same picture at several sizes, and Windows picks the one it
needs: 16 px in a title bar, 48 px on the Desktop, 256 px in large-icon views. Each
size is drawn separately here instead of being shrunk from the biggest, so that the
lines can be kept at least a pixel and a half wide in the small ones.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ICON_FILE = Path(__file__).resolve().parents[1] / "yoloe_app.ico"
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
CANVAS = 1024  # every size is drawn about this big and then shrunk, which smooths the edges

TILE_TOP = (44, 62, 116)
TILE_BOTTOM = (13, 18, 38)
BRACKET = (198, 244, 50)  # the lime green that detection boxes are so often drawn in
RING = (238, 242, 252)
GLASS_LIGHT = (104, 192, 255)
GLASS_DARK = (14, 56, 146)
PUPIL = (9, 13, 28)


def _disc(draw: ImageDraw.ImageDraw, x: float, y: float, radius: float, colour) -> None:
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=colour)


def _line(draw: ImageDraw.ImageDraw, start, end, width: float, colour) -> None:
    """A line with round ends (Pillow's own lines end square)."""
    draw.line([start, end], fill=colour, width=round(width))
    for x, y in (start, end):
        _disc(draw, x, y, width / 2, colour)


def _glass(diameter: int) -> Image.Image:
    """The lens glass: a blue disc, lighter towards the upper left as if lit from there."""
    # radial_gradient is black in the middle and white at the edge. Cutting an
    # off-centre window out of an enlarged copy moves the bright spot up and left.
    gradient = Image.radial_gradient("L").resize((diameter * 2, diameter * 2))
    left = int(diameter * 0.68)
    shade = gradient.crop((left, left, left + diameter, left + diameter))
    square = (diameter, diameter)
    glass = Image.composite(Image.new("RGB", square, GLASS_DARK), Image.new("RGB", square, GLASS_LIGHT), shade)
    round_mask = Image.new("L", square, 0)
    ImageDraw.Draw(round_mask).ellipse((0, 0, diameter - 1, diameter - 1), fill=255)
    glass.putalpha(round_mask)
    return glass


def draw_icon(size: int) -> Image.Image:
    """Return the icon as a `size` x `size` RGBA image."""
    scale = CANVAS // size
    side = size * scale  # the working canvas

    def at_least(fraction: float, pixels: float) -> float:
        """`fraction` of the icon's width, but never thinner than `pixels` real pixels."""
        return max(fraction * side, pixels * scale)

    icon = Image.new("RGBA", (side, side), (0, 0, 0, 0))

    # The tile: a rounded square, lighter at the top.
    fade = Image.linear_gradient("L").resize((side, side))
    tile = Image.composite(
        Image.new("RGB", (side, side), TILE_BOTTOM), Image.new("RGB", (side, side), TILE_TOP), fade
    )
    tile_mask = Image.new("L", (side, side), 0)
    inset = 0.02 * side
    ImageDraw.Draw(tile_mask).rounded_rectangle(
        (inset, inset, side - inset, side - inset), radius=0.21 * side, fill=255
    )
    icon.paste(tile, (0, 0), tile_mask)
    draw = ImageDraw.Draw(icon)

    # Four corner brackets: the box a detector draws round whatever it has found.
    stroke = at_least(0.07, 1.6)
    near, far, arm = 0.18 * side, 0.82 * side, 0.2 * side
    for x, across in ((near, 1), (far, -1)):
        for y, down in ((near, 1), (far, -1)):
            _line(draw, (x, y), (x + across * arm, y), stroke, BRACKET)
            _line(draw, (x, y), (x, y + down * arm), stroke, BRACKET)

    # The camera lens: a pale ring, blue glass, a dark pupil and a glint.
    centre = side / 2
    outer = 0.23 * side
    _disc(draw, centre, centre, outer, RING)
    glass_radius = outer - at_least(0.05, 1.3)
    corner = round(centre - glass_radius)
    icon.alpha_composite(_glass(round(glass_radius * 2)), (corner, corner))
    _disc(draw, centre, centre, 0.085 * side, PUPIL)
    if size >= 24:  # smaller than this the glint is a single muddy pixel
        _disc(draw, centre - 0.085 * side, centre - 0.085 * side, 0.03 * side, (255, 255, 255, 235))

    return icon.resize((size, size), Image.Resampling.LANCZOS)


def save_preview(images: list[Image.Image], path: Path) -> None:
    """A sheet with every size at its real size on light and dark, and the small ones magnified."""
    width = sum(image.width for image in images) + 16 * (len(images) + 1)
    sheet = Image.new("RGB", (max(width, 3 * 8 * 32 + 64), 256 + 32 + 256 + 32 + 8 * 32 + 48), (255, 255, 255))
    ImageDraw.Draw(sheet).rectangle((0, 256 + 32, sheet.width, 256 + 32 + 256 + 32), fill=(32, 32, 32))
    for row_top in (16, 256 + 32 + 16):
        x = 16
        for image in images:
            sheet.paste(image, (x, row_top + 256 - image.height), image)
            x += image.width + 16
    x = 16
    for image in images[:4]:  # the hardest sizes to get right
        zoomed = image.resize((image.width * 8, image.height * 8), Image.Resampling.NEAREST)
        sheet.paste(zoomed, (x, 2 * (256 + 32) + 16), zoomed)
        x += zoomed.width + 16
    sheet.save(path)


def main() -> None:
    images = [draw_icon(size) for size in SIZES]
    # Pillow would otherwise make the small sizes by shrinking the 256 px one;
    # append_images hands it our separately drawn versions to use instead.
    images[-1].save(ICON_FILE, format="ICO", sizes=[(size, size) for size in SIZES], append_images=images[:-1])
    print(f"Wrote {ICON_FILE} ({ICON_FILE.stat().st_size / 1024:.0f} KB, sizes {', '.join(map(str, SIZES))})")
    if "--preview" in sys.argv:
        preview = Path(sys.argv[sys.argv.index("--preview") + 1])
        save_preview(images, preview)
        print(f"Wrote {preview}")


if __name__ == "__main__":
    main()
