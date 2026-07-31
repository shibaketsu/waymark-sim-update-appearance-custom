"""The forked pyrender shaders.

`render/shaders/` is a verbatim copy of pyrender 0.1.45's shader directory with
one change: an ACES filmic curve before the gamma encode in `mesh.frag`. It has
to be a whole directory rather than the one edited file, because pyrender's
shadow pass loads `mesh_depth.*` from the same `shader_dir`.

These tests are the drift alarm. If pyrender is upgraded, `test_fork_tracks_
upstream` fails and the fork has to be re-made against the new sources.
"""

import hashlib
from pathlib import Path

import pytest

# Not a bare `import pyrender`: collection imports this module before _gl picks the
# GL platform, which would strand the whole render suite on the wrong one.
from waymark_sim.render._gl import pyrender
from waymark_sim.render.renderer import SHADER_DIR

UPSTREAM_DIR = Path(pyrender.__file__).parent / "shaders"
FORKED_FILE = "mesh.frag"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_fork_covers_every_upstream_shader():
    """A missing file is not a fallback: pyrender opens it directly and raises."""
    upstream = {p.name for p in UPSTREAM_DIR.iterdir() if p.is_file()}
    ours = {p.name for p in SHADER_DIR.iterdir() if p.is_file()}
    assert upstream <= ours, f"missing from the fork: {sorted(upstream - ours)}"


def test_fork_tracks_upstream():
    """Every file except mesh.frag must be byte-identical to pyrender's."""
    drifted = [
        p.name
        for p in UPSTREAM_DIR.iterdir()
        if p.is_file() and p.name != FORKED_FILE and _digest(p) != _digest(SHADER_DIR / p.name)
    ]
    assert not drifted, (
        f"pyrender's shaders changed ({drifted}); re-fork render/shaders/ against the new version"
    )


def test_the_fork_differs_only_in_the_tonemap():
    """Confine the edit to the ACES helper and its single call site."""
    upstream = (UPSTREAM_DIR / FORKED_FILE).read_text().splitlines()
    ours = (SHADER_DIR / FORKED_FILE).read_text().splitlines()
    added = [line for line in ours if line not in upstream]
    removed = [line for line in upstream if line not in ours]
    assert removed == [
        "    frag_color = clamp(vec4(pow(color.xyz, vec3(1.0/2.2)),"
        " color.a * base_color.a), 0.0, 1.0);"
    ]
    # Braces and blanks are shared with the rest of the file, so they never show
    # up as added; what is left is the helper's signature, its body, and the
    # rewritten call site.
    code = [line.strip() for line in added if line.strip() and not line.strip().startswith("//")]
    assert code == [
        "vec3 waymark_aces(vec3 x)",
        "return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);",
        "frag_color = clamp(vec4(pow(waymark_aces(color.xyz), vec3(1.0/2.2)),"
        " color.a * base_color.a), 0.0, 1.0);",
    ]


@pytest.mark.render
def test_tonemapping_stops_highlights_clipping():
    """A blown-out white box clips flat without the fork and rolls off with it."""
    import dataclasses

    import numpy as np

    from waymark_sim.core.types import GoalSpec, World
    from waymark_sim.gen.common import box_entity
    from waymark_sim.render.config import RenderConfig
    from waymark_sim.render.renderer import Renderer

    box = box_entity(
        "w", "box", pose=(3.0, 0.0, 0.0), width=2.0, depth=4.0, height=2.5,
        color_rgb=(0.95, 0.95, 0.95),
    )  # fmt: skip
    world = World(
        schema_version=1, world_id="tonemap", recipe="test", seed=0, config={},
        bounds=(-10.0, -10.0, 10.0, 10.0), entities=[box], navigable=[], regions=[],
        spawn=(0.0, 0.0, 0.0), goals=[GoalSpec(pose=(1.0, 0.0, 0.0))],
    )  # fmt: skip
    renderer = Renderer(
        world, RenderConfig(width=160, height=120, quality="high", sun_intensity=6.0)
    )
    clipped = {}
    for tonemap in (False, True):
        renderer.preset = dataclasses.replace(renderer.preset, tonemap=tonemap)
        renderer._goal_cache.clear()
        img = renderer.camera_obs("front_rgb", np.array(world.spawn), world.goals[0])
        clipped[tonemap] = float((img.mean(axis=2) >= 254).mean())
    assert clipped[True] < 0.5 * clipped[False], clipped
