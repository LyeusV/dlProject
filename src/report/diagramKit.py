"""Reusable UML, data flow and ER drawing surface on Matplotlib; set OUT before saving."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle

OUT = Path(".")
INK, MUTED = "#191919", "#666666"
EDGE, FILL, ALT, HEAD = "#33526e", "#eef4f9", "#ffffff", "#d7e4ef"
plt.rcParams["font.family"] = "Arial"


class Canvas:
    """Diagram surface with a top-left origin; one unit is one hundredth of an inch."""

    def __init__(self, width, height):
        self.fig = plt.figure(figsize=(width / 100, height / 100))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, width), ylim=(height, 0))
        self.ax.axis("off")

    def text(self, x, y, value, size=9.5, **kw):
        kw = dict(ha="center", va="center", color=INK, linespacing=1.3) | kw
        self.ax.text(x, y, value, fontsize=size, **kw)

    def box(self, x, y, w, h, value="", fill=FILL, size=9.5, rounded=False, **kw):
        style = "round,pad=0,rounding_size=12" if rounded else "square,pad=0"
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fill, ec=EDGE, lw=1.1, **kw))
        if value:
            self.text(x + w / 2, y + h / 2, value, size)

    def ellipse(self, x, y, w, h, value, size=9.5):
        self.ax.add_patch(Ellipse((x, y), w, h, fc=FILL, ec=EDGE, lw=1.1))
        self.text(x, y, value, size)

    def line(self, points, label="", at=None, head="-|>", dashed=False, size=8.5, back=False):
        xs, ys = zip(*points)
        style = (0, (4, 3)) if dashed else "-"
        self.ax.plot(xs, ys, color=EDGE, lw=1.1, ls=style, solid_capstyle="butt")
        ends = [(points[-2], points[-1])] if head else []
        if back:
            ends.append((points[1], points[0]))
        for start, end in ends:
            length = max(np.hypot(end[0] - start[0], end[1] - start[1]), 1)
            near = [e - (e - s) * min(1, 2 / length) for s, e in zip(start, end)]
            self.ax.annotate("", end, near, arrowprops=dict(
                arrowstyle=head, color=EDGE, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=11, fc=EDGE if head == "-|>" else "white"))
        if label:
            at = at or ((xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2)
            self.text(*at, label, size, bbox=dict(fc="white", ec="none", pad=1.2))

    def triangle(self, x, y, side="up"):
        """Hollow UML generalization head whose tip is at (x, y)."""
        shape = dict(up=[(0, 0), (8, 13), (-8, 13)], down=[(0, 0), (8, -13), (-8, -13)], right=[(0, 0), (-13, 8), (-13, -8)])[side]
        self.ax.add_patch(Polygon([(x + a, y + b) for a, b in shape], fc="white", ec=EDGE, lw=1.1, zorder=5))

    def actor(self, x, y, name):
        self.ax.add_patch(Circle((x, y), 10, fc="white", ec=EDGE, lw=1.3))
        for xs, ys in (((x, x), (y + 10, y + 40)), ((x - 17, x + 17), (y + 21, y + 21)),
                       ((x, x - 14), (y + 40, y + 62)), ((x, x + 14), (y + 40, y + 62))):
            self.ax.plot(xs, ys, color=EDGE, lw=1.3)
        self.text(x, y + 76, name)

    def entity(self, x, y, w, title, rows, operations=(), row=17):
        self.box(x, y, w, 24, title, HEAD)
        height = row * len(rows) + 8
        self.box(x, y + 24, w, height, fill=ALT)
        for i, value in enumerate(rows):
            self.text(x + 8, y + 24 + 4 + row * (i + .5), value, 8.5, ha="left")
        if operations:
            top = y + 24 + height
            self.box(x, top, w, row * len(operations) + 8, fill=ALT)
            for i, value in enumerate(operations):
                self.text(x + 8, top + 4 + row * (i + .5), value, 8.5, ha="left")

    def store(self, x, y, w, h, value):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=ALT, ec="none"))
        for level in (y, y + h):
            self.ax.plot((x, x + w), (level, level), color=EDGE, lw=1.1)
        self.ax.plot((x, x), (y, y + h), color=EDGE, lw=1.1)
        self.text(x + w / 2, y + h / 2, value, 9)

    def save(self, name):
        save(self.fig, name)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
