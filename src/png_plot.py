"""Tiny standard-library PNG canvas, used only when matplotlib is missing.

Draws lines (solid or dashed), markers, rectangles and upper-case 3x5 bitmap
text, then writes an RGB PNG with zlib. It covers only what the toy demo
figure needs.
"""

import struct
import zlib

# 3x5 glyphs: five rows top to bottom. Each row is a digit whose bits 4, 2, 1
# are the left, middle and right pixel.
FONT = {
    "0": "75557", "1": "26227", "2": "71747", "3": "71317", "4": "55711",
    "5": "74717", "6": "74757", "7": "71222", "8": "75757", "9": "75717",
    "A": "25755", "B": "65656", "C": "34443", "D": "65556", "E": "74647",
    "F": "74644", "G": "34553", "H": "55755", "I": "72227", "J": "11152",
    "K": "55655", "L": "44447", "M": "57755", "N": "65555", "O": "25552",
    "P": "65644", "Q": "25563", "R": "65655", "S": "34216", "T": "72222",
    "U": "55557", "V": "55552", "W": "55775", "X": "55255", "Y": "55222",
    "Z": "71247", " ": "00000", ".": "00002", ",": "00024", ":": "02020",
    "-": "00700", "(": "12221", ")": "42224", "/": "11244", "%": "51245",
    "=": "07070",
}

WHITE = (255, 255, 255)


def text_width(s, scale=2):
    """Pixel width of a string drawn with Canvas.text."""
    return max(0, 4 * scale * len(s) - scale)


class Canvas:
    """An RGB pixel buffer with a few drawing primitives."""

    def __init__(self, width, height, background=WHITE):
        self.w = int(width)
        self.h = int(height)
        self.px = bytearray(bytes(background) * (self.w * self.h))

    def dot(self, x, y, color):
        """Set one pixel if it lies on the canvas."""
        if 0 <= x < self.w and 0 <= y < self.h:
            i = 3 * (y * self.w + x)
            self.px[i:i + 3] = bytes(color)

    def fill_rect(self, x0, y0, x1, y1, color):
        """Fill the rectangle with corners (x0, y0) and (x1, y1), inclusive."""
        x0, x1 = sorted((int(round(x0)), int(round(x1))))
        y0, y1 = sorted((int(round(y0)), int(round(y1))))
        x0, x1 = max(0, x0), min(self.w - 1, x1)
        y0, y1 = max(0, y0), min(self.h - 1, y1)
        if x1 < x0 or y1 < y0:
            return
        row = bytes(color) * (x1 - x0 + 1)
        for y in range(y0, y1 + 1):
            i = 3 * (y * self.w + x0)
            self.px[i:i + len(row)] = row

    def line(self, x0, y0, x1, y1, color, width=1, dash=None):
        """Bresenham line. `dash` is (on, off) in pixel steps, or None."""
        x0, y0 = int(round(x0)), int(round(y0))
        x1, y1 = int(round(x1)), int(round(y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        r = width // 2
        step = 0
        while True:
            if dash is None or step % (dash[0] + dash[1]) < dash[0]:
                self.fill_rect(x0 - r, y0 - r, x0 - r + width - 1,
                               y0 - r + width - 1, color)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1

    def marker(self, x, y, color, shape="o", radius=4, hollow=False):
        """Circle ('o') or square ('s') marker, filled or hollow."""
        x, y = int(round(x)), int(round(y))
        for ddy in range(-radius, radius + 1):
            for ddx in range(-radius, radius + 1):
                if shape == "s":
                    inside = True
                    inner = max(abs(ddx), abs(ddy)) <= radius - 2
                else:
                    d2 = ddx * ddx + ddy * ddy
                    inside = d2 <= radius * radius
                    inner = d2 <= (radius - 2) ** 2
                if inside:
                    self.dot(x + ddx, y + ddy,
                             WHITE if (hollow and inner) else color)

    def text(self, x, y, s, color=(0, 0, 0), scale=2, anchor="left"):
        """Draw upper-cased text with its top edge at y."""
        s = str(s).upper()
        width = text_width(s, scale)
        if anchor == "center":
            x -= width / 2
        elif anchor == "right":
            x -= width
        x, y = int(round(x)), int(round(y))
        for k, ch in enumerate(s):
            glyph = FONT.get(ch, FONT[" "])
            ox = x + 4 * scale * k
            for row, digit in enumerate(glyph):
                bits = int(digit)
                for col in range(3):
                    if bits & (4 >> col):
                        px0 = ox + col * scale
                        py0 = y + row * scale
                        self.fill_rect(px0, py0, px0 + scale - 1,
                                       py0 + scale - 1, color)

    def save(self, path):
        """Write the canvas as an 8-bit RGB PNG."""
        stride = 3 * self.w
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type 0 (none)
            raw += self.px[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + \
                struct.pack(">I", crc)

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)
