"""Department-store style floor map: human RGB/SVG/PNG + semantic raster.

One matplotlib Agg figure produces all human-facing forms (SVG file, PNG
file, in-memory RGB array), so they always agree. The semantic raster is
rasterized separately with skimage (exact cell semantics, no anti-aliasing).

Pixel convention for BOTH rgb and semantic: row 0 is the TOP of the map
(y = ymax), standard image orientation. `meta` carries the world<->pixel
mapping: x = origin_x + (col + 0.5) * resolution,
         y = origin_y + (height_px - row - 0.5) * resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.patches import Polygon as MplPolygon
from skimage.draw import polygon as draw_polygon

from waymark_sim.core.types import World
from waymark_sim.core.world_index import entity_world_polygon
from waymark_sim.gen.catalog import ASSETS_DIR, default_catalog


@lru_cache(maxsize=1)
def default_style() -> dict:
    return yaml.safe_load((ASSETS_DIR / "catalog" / "styles.yaml").read_text())


def semantic_channels() -> list[str]:
    """Fixed channel list: occupied, navigable, then catalog categories."""
    return ["occupied", "navigable", *sorted(default_catalog().categories)]


@dataclass
class FloorMapResult:
    rgb: np.ndarray  # (H, W, 3) uint8
    semantic: np.ndarray  # (C, H, W) uint8, 255 = present
    meta: dict


class FloorMapRenderer:
    def __init__(
        self,
        world: World,
        resolution: float = 0.05,
        lang: str = "en",
        style: dict | None = None,
        draw_labels: bool = True,
        draw_markers: bool = False,
    ):
        self.world = world
        self.resolution = resolution
        self.lang = lang
        self.style = style or default_style()
        self.draw_labels = draw_labels
        self.draw_markers = draw_markers
        xmin, ymin, xmax, ymax = world.bounds
        self.width_px = round((xmax - xmin) / resolution)
        self.height_px = round((ymax - ymin) / resolution)
        self._result: FloorMapResult | None = None

    # -- figure ------------------------------------------------------------------

    def _build_figure(self):
        w = self.world
        s = self.style
        xmin, ymin, xmax, ymax = w.bounds
        dpi = 100.0
        fig = plt.figure(
            figsize=(self.width_px / dpi, self.height_px / dpi),
            dpi=dpi,
        )
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.axis("off")
        ax.set_facecolor(s["background"])
        fig.patch.set_facecolor(s["background"])

        for spec in w.navigable:
            ax.add_patch(
                MplPolygon(
                    np.asarray(spec.exterior),
                    closed=True,
                    facecolor=s["floor"],
                    edgecolor="none",
                    zorder=1,
                )
            )
            for hole in spec.holes:
                ax.add_patch(
                    MplPolygon(
                        np.asarray(hole),
                        closed=True,
                        facecolor=s["background"],
                        edgecolor="none",
                        zorder=1.5,
                    )
                )

        for region in w.regions:
            cx, cy = np.asarray(region.polygon).mean(axis=0)
            if self.draw_labels:
                ax.annotate(
                    region.name(self.lang),
                    (cx, cy),
                    fontsize=s["region_label_size"],
                    color=s["region_label_color"],
                    ha="center",
                    va="center",
                    style="italic",
                    zorder=2,
                )

        for e in w.entities:
            if not e.flags.floorplan_visible:
                continue
            poly = entity_world_polygon(e, "semantic")
            fill = s["wall"] if e.category == "wall" else (e.color_rgb or (0.6, 0.6, 0.6))
            ax.add_patch(
                MplPolygon(
                    np.asarray(poly.exterior.coords),
                    closed=True,
                    facecolor=fill,
                    edgecolor=s["outline"],
                    linewidth=s["outline_width"],
                    zorder=3,
                )
            )
            if self.draw_labels and e.is_landmark:
                ax.annotate(
                    e.name(self.lang),
                    (e.pose[0], e.pose[1]),
                    fontsize=s["label_size"],
                    color=s["label_color"],
                    ha="center",
                    va="center",
                    zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
                )

        if self.draw_markers:
            ax.add_patch(Circle(w.spawn[:2], w.robot_radius, color=s["spawn_color"], zorder=6))
            goal = w.goal
            ax.add_patch(
                Circle(goal.pose[:2], goal.radius, color=s["goal_color"], alpha=0.6, zorder=6)
            )
        return fig

    # -- semantic raster ------------------------------------------------------------

    def _rasterize_semantic(self) -> np.ndarray:
        channels = semantic_channels()
        sem = np.zeros((len(channels), self.height_px, self.width_px), dtype=np.uint8)
        idx = {name: i for i, name in enumerate(channels)}
        xmin, ymin, _, _ = self.world.bounds

        def paint(channel: int, pts: np.ndarray, value: int = 255):
            # row 0 = top: flip y.
            rows = self.height_px - 1 - ((pts[:, 1] - ymin) / self.resolution - 0.5)
            cols = (pts[:, 0] - xmin) / self.resolution - 0.5
            rr, cc = draw_polygon(rows, cols, shape=(self.height_px, self.width_px))
            sem[channel, rr, cc] = value

        sem[idx["occupied"]] = 255  # everything outside navigable counts as occupied
        for spec in self.world.navigable:
            paint(idx["navigable"], np.asarray(spec.exterior))
            paint(idx["occupied"], np.asarray(spec.exterior), 0)
            for hole in spec.holes:
                paint(idx["navigable"], np.asarray(hole), 0)
                paint(idx["occupied"], np.asarray(hole), 255)
        for e in self.world.entities:
            poly = np.asarray(entity_world_polygon(e, "semantic").exterior.coords)
            if e.flags.collidable:
                paint(idx["occupied"], poly)
                paint(idx["navigable"], poly, 0)
            if e.category in idx and e.flags.floorplan_visible:
                paint(idx[e.category], poly)
        return sem

    # -- public API --------------------------------------------------------------------

    @property
    def meta(self) -> dict:
        xmin, ymin, _, _ = self.world.bounds
        return {
            "origin": [float(xmin), float(ymin)],
            "resolution": float(self.resolution),
            "height_px": self.height_px,
            "width_px": self.width_px,
            "row0": "ymax",
            "channels": semantic_channels(),
        }

    def render(self) -> FloorMapResult:
        if self._result is None:
            fig = self._build_figure()
            fig.canvas.draw()
            rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            plt.close(fig)
            self._result = FloorMapResult(
                rgb=rgb, semantic=self._rasterize_semantic(), meta=self.meta
            )
        return self._result

    def save(self, out_dir: Path | str, stem: str = "floor_map") -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Deterministic SVG: fixed hashsalt, no creation date.
        with matplotlib.rc_context({"svg.hashsalt": self.world.world_id}):
            fig = self._build_figure()
            svg = out / f"{stem}.svg"
            png = out / f"{stem}.png"
            fig.savefig(svg, format="svg", metadata={"Date": None})
            fig.savefig(png, format="png")
            plt.close(fig)
        result = self.render()
        npz = out / f"{stem}_semantic.npz"
        np.savez_compressed(npz, semantic=result.semantic, meta=str(result.meta))
        return {"svg": svg, "png": png, "semantic": npz}


def world_to_pixel(meta: dict, xy: np.ndarray) -> np.ndarray:
    """World (…, 2) -> float pixel (row, col) under the floor-map convention."""
    xy = np.asarray(xy, dtype=np.float64)
    col = (xy[..., 0] - meta["origin"][0]) / meta["resolution"] - 0.5
    row = meta["height_px"] - 1 - ((xy[..., 1] - meta["origin"][1]) / meta["resolution"] - 0.5)
    return np.stack([row, col], axis=-1)


def pixel_to_world(meta: dict, rc: np.ndarray) -> np.ndarray:
    rc = np.asarray(rc, dtype=np.float64)
    x = meta["origin"][0] + (rc[..., 1] + 0.5) * meta["resolution"]
    y = meta["origin"][1] + (meta["height_px"] - rc[..., 0] - 0.5) * meta["resolution"]
    return np.stack([x, y], axis=-1)
