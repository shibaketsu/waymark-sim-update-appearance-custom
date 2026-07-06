"""Ground-truth occupancy grid derived from the world's 2D footprints.

Grid layout: `data[iy, ix]` with the origin cell (0, 0) at the world-frame
lower-left corner (`origin`), y increasing with iy (REP-103 friendly).
Values: 0 = free, 100 = occupied (ROS OccupancyGrid convention).
PGM export flips vertically because image row 0 is the top.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from skimage.draw import polygon as draw_polygon

from waymark_sim.core.types import World
from waymark_sim.core.world_index import entity_world_polygon

FREE = 0
OCCUPIED = 100


@dataclass
class OccupancyGrid:
    data: np.ndarray  # uint8 (H, W)
    resolution: float
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    frame_id: str = "map"

    # -- construction --------------------------------------------------------

    @classmethod
    def from_world(cls, world: World, resolution: float = 0.05) -> OccupancyGrid:
        xmin, ymin, xmax, ymax = world.bounds
        width = round((xmax - xmin) / resolution)
        height = round((ymax - ymin) / resolution)
        grid = cls(
            data=np.full((height, width), OCCUPIED, dtype=np.uint8),
            resolution=resolution,
            origin=(xmin, ymin, 0.0),
        )
        # Free space: navigable polygons (exterior minus holes).
        for spec in world.navigable:
            grid._paint(np.asarray(spec.exterior), FREE)
            for hole in spec.holes:
                grid._paint(np.asarray(hole), OCCUPIED)
        # Occupied: collidable entity footprints.
        for e in world.entities:
            if e.flags.collidable:
                poly = entity_world_polygon(e, "collision")
                grid._paint(np.asarray(poly.exterior.coords), OCCUPIED)
        return grid

    def _paint(self, world_pts: np.ndarray, value: int) -> None:
        rows = (world_pts[:, 1] - self.origin[1]) / self.resolution - 0.5
        cols = (world_pts[:, 0] - self.origin[0]) / self.resolution - 0.5
        rr, cc = draw_polygon(rows, cols, shape=self.data.shape)
        self.data[rr, cc] = value

    # -- coordinate transforms -----------------------------------------------

    @property
    def height(self) -> int:
        return self.data.shape[0]

    @property
    def width(self) -> int:
        return self.data.shape[1]

    def world_to_grid(self, xy: np.ndarray) -> np.ndarray:
        """World (…, 2) -> integer cell indices (…, 2) as (iy, ix)."""
        xy = np.asarray(xy, dtype=np.float64)
        ix = np.floor((xy[..., 0] - self.origin[0]) / self.resolution).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.origin[1]) / self.resolution).astype(np.int64)
        return np.stack([iy, ix], axis=-1)

    def grid_to_world(self, ij: np.ndarray) -> np.ndarray:
        """Cell indices (…, 2) as (iy, ix) -> world coordinates of cell centers."""
        ij = np.asarray(ij, dtype=np.float64)
        x = self.origin[0] + (ij[..., 1] + 0.5) * self.resolution
        y = self.origin[1] + (ij[..., 0] + 0.5) * self.resolution
        return np.stack([x, y], axis=-1)

    def is_free_world(self, xy) -> bool:
        iy, ix = self.world_to_grid(np.asarray(xy, dtype=np.float64))
        if not (0 <= iy < self.height and 0 <= ix < self.width):
            return False
        return self.data[iy, ix] == FREE

    # -- derived grids --------------------------------------------------------

    def inflated(self, radius: float) -> OccupancyGrid:
        """Occupied cells grown by `radius` (Euclidean distance transform).

        The EDT measures cell-center to cell-center, which overestimates the
        distance to the obstacle boundary by up to half a cell, so half a
        resolution is added to the threshold (conservative, and consistent
        with the collision checker's `distance <= radius` semantics).
        """
        free = self.data == FREE
        dist = ndimage.distance_transform_edt(free) * self.resolution
        occupied = dist <= radius + 0.5 * self.resolution
        data = np.where(occupied, OCCUPIED, FREE).astype(np.uint8)
        return OccupancyGrid(data=data, resolution=self.resolution, origin=self.origin)

    def free_mask(self) -> np.ndarray:
        return self.data == FREE

    # -- planning --------------------------------------------------------------

    def astar(self, start_xy, goal_xy) -> np.ndarray | None:
        """8-connected A* between world points. Returns world polyline (K, 2) or None."""
        start = tuple(self.world_to_grid(np.asarray(start_xy, dtype=np.float64)))
        goal = tuple(self.world_to_grid(np.asarray(goal_xy, dtype=np.float64)))
        path_cells = astar_grid(self.free_mask(), start, goal)
        if path_cells is None:
            return None
        return self.grid_to_world(np.asarray(path_cells, dtype=np.float64))

    def shortest_path_length(self, start_xy, goal_xy) -> float | None:
        path = self.astar(start_xy, goal_xy)
        if path is None or len(path) < 2:
            return 0.0 if path is not None else None
        return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())

    # -- ROS map_server export -------------------------------------------------

    def save_ros(self, out_dir: Path | str, name: str = "map") -> tuple[Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        pgm_path = out / f"{name}.pgm"
        yaml_path = out / f"{name}.yaml"

        img = np.where(self.data == FREE, 254, 0).astype(np.uint8)
        img = np.flipud(img)  # image row 0 = top = max y
        header = f"P5\n{self.width} {self.height}\n255\n".encode()
        pgm_path.write_bytes(header + img.tobytes())

        meta = {
            "image": pgm_path.name,
            "mode": "trinary",
            "resolution": float(self.resolution),
            "origin": [float(self.origin[0]), float(self.origin[1]), float(self.origin[2])],
            "negate": 0,
            "occupied_thresh": 0.65,
            "free_thresh": 0.196,
        }
        yaml_path.write_text(yaml.safe_dump(meta, sort_keys=False))
        return pgm_path, yaml_path

    @classmethod
    def load_ros(cls, yaml_path: Path | str) -> OccupancyGrid:
        yaml_path = Path(yaml_path)
        meta = yaml.safe_load(yaml_path.read_text())
        raw = (yaml_path.parent / meta["image"]).read_bytes()
        # Minimal P5 parser: magic, dims, maxval, then binary payload.
        parts = raw.split(b"\n", 3)
        width, height = (int(v) for v in parts[1].split())
        img = np.frombuffer(parts[3], dtype=np.uint8).reshape(height, width)
        img = np.flipud(img)
        data = np.where(img >= 254 * (1 - meta["free_thresh"]), FREE, OCCUPIED).astype(np.uint8)
        return cls(
            data=data,
            resolution=float(meta["resolution"]),
            origin=tuple(float(v) for v in meta["origin"]),
        )


def astar_grid(
    free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]] | None:
    """8-connected A* on a boolean free-space mask. start/goal are (iy, ix)."""
    import heapq

    h, w = free.shape
    sy, sx = int(start[0]), int(start[1])
    gy, gx = int(goal[0]), int(goal[1])
    if not (0 <= sy < h and 0 <= sx < w and 0 <= gy < h and 0 <= gx < w):
        return None
    if not (free[sy, sx] and free[gy, gx]):
        return None

    sqrt2 = np.sqrt(2.0)

    def heuristic(y: int, x: int) -> float:
        dy, dx = abs(y - gy), abs(x - gx)
        return (sqrt2 - 1.0) * min(dy, dx) + max(dy, dx)  # octile

    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, sqrt2),
        (-1, 1, sqrt2),
        (1, -1, sqrt2),
        (1, 1, sqrt2),
    ]
    g_cost = {(sy, sx): 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    open_heap: list[tuple[float, int, int]] = [(heuristic(sy, sx), sy, sx)]
    closed = np.zeros_like(free, dtype=bool)

    while open_heap:
        _, y, x = heapq.heappop(open_heap)
        if closed[y, x]:
            continue
        closed[y, x] = True
        if (y, x) == (gy, gx):
            path = [(y, x)]
            while (y, x) in parent:
                y, x = parent[(y, x)]
                path.append((y, x))
            path.reverse()
            return path
        base = g_cost[(y, x)]
        for dy, dx, step in neighbors:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or not free[ny, nx] or closed[ny, nx]:
                continue
            # No corner cutting: diagonal moves need both orthogonal cells free.
            if dy != 0 and dx != 0 and not (free[y, nx] and free[ny, x]):
                continue
            new_cost = base + step
            if new_cost < g_cost.get((ny, nx), np.inf):
                g_cost[(ny, nx)] = new_cost
                parent[(ny, nx)] = (y, x)
                heapq.heappush(open_heap, (new_cost + heuristic(ny, nx), ny, nx))
    return None
