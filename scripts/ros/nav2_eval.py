"""Batch Nav2 closed-loop evaluation: N seeds, fresh Nav2 stack per seed.

Each seed gets its own map, so the whole Nav2 stack (map_server included) is
restarted per episode. Run inside the ros env:

    pixi run -e ros nav2-eval             # 10 seeds, closed_loop
    pixi run -e ros nav2-eval -- --oracle plan --seeds 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.occupancy import OccupancyGrid

LAUNCH = Path(__file__).resolve().parent / "nav2_min.launch.py"
BRIDGE = Path(__file__).resolve().parent / "run_bridge.py"


def run_seed(recipe: str, seed: int, oracle: str, realtime: float, out: Path) -> dict:
    seed_dir = out / f"seed{seed:04d}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    world = generate_world(recipe, seed)
    grid = OccupancyGrid.from_world(world, world.config.get("map_resolution", 0.05))
    grid.save_ros(seed_dir)

    nav2_log = (seed_dir / "nav2.log").open("w")
    nav2 = subprocess.Popen(
        ["ros2", "launch", str(LAUNCH), f"map_yaml:={seed_dir / 'map.yaml'}"],
        stdout=nav2_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        time.sleep(10.0)  # lifecycle bringup
        proc = subprocess.run(
            [
                sys.executable,
                str(BRIDGE),
                "--recipe",
                recipe,
                "--seed",
                str(seed),
                "--oracle",
                oracle,
                "--realtime",
                str(realtime),
                "--export-map",
                str(seed_dir),
                "--overlay",
                str(seed_dir / "overlay.png"),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        m = re.search(r"success=(\w+) steps=(\d+) collisions=(\d+) d_goal=([\d.]+)", proc.stdout)
        if m is None:
            (seed_dir / "bridge.log").write_text(proc.stdout + "\n" + proc.stderr)
            return {"seed": seed, "success": False, "error": "no result line"}
        return {
            "seed": seed,
            "success": m.group(1) == "True",
            "steps": int(m.group(2)),
            "collisions": int(m.group(3)),
            "d_goal": float(m.group(4)),
        }
    finally:
        os.killpg(os.getpgid(nav2.pid), signal.SIGKILL)
        nav2_log.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--oracle", default="closed_loop", choices=["plan", "closed_loop"])
    parser.add_argument("--realtime", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=Path("out/nav2_eval"))
    args = parser.parse_args()

    results = []
    for seed in range(args.seeds):
        r = run_seed(args.recipe, seed, args.oracle, args.realtime, args.out)
        results.append(r)
        print(f"[{args.recipe} seed {seed}] {r}", flush=True)

    n_ok = sum(r["success"] for r in results)
    report = {
        "recipe": args.recipe,
        "oracle": args.oracle,
        "n": len(results),
        "success_rate": n_ok / len(results),
        "episodes": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("recipe", "oracle", "n", "success_rate")}))


if __name__ == "__main__":
    main()
