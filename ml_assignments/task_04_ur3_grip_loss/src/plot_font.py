"""Embed the New Computer Modern plot font with matching TrueType outlines."""

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable


def plot_font(source):
    # The PDF backend writes a Type 42 subset. XeTeX's original font has CFF outlines.
    font = TTFont(source, recalcTimestamp=False)
    if "CFF " not in font:
        return source
    order = font.getGlyphOrder()
    outlines = font.getGlyphSet()
    glyphs = newTable("glyf")
    glyphs.glyphOrder = order
    glyphs.glyphs = {}
    for name in order:
        pen = TTGlyphPen(None)
        outlines[name].draw(Cu2QuPen(pen, max_err=0.5, reverse_direction=True))
        glyphs.glyphs[name] = pen.glyph()
    del font["CFF "]
    font.sfntVersion = "\x00\x01\x00\x00"
    font["glyf"] = glyphs
    font["loca"] = newTable("loca")
    metrics = font["maxp"]
    metrics.tableVersion = 0x10000
    metrics.maxZones = 1
    for field in (
        "maxTwilightPoints",
        "maxStorage",
        "maxFunctionDefs",
        "maxInstructionDefs",
        "maxStackElements",
        "maxSizeOfInstructions",
    ):
        setattr(metrics, field, 0)
    font["head"].glyphDataFormat = 0
    destination = source.with_suffix(".ttf")
    font.save(destination)
    return destination
