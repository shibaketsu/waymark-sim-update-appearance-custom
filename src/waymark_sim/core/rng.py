"""Deterministic RNG utilities.

Global numpy random state is never used. Every consumer receives an explicit
`np.random.Generator`. Named substreams derived from (seed, name) keep
generation order-independent across pipeline stages.
"""

from __future__ import annotations

import hashlib
import json
import zlib

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def named_rng(seed: int, name: str, attempt: int = 0) -> np.random.Generator:
    """Independent substream keyed by (seed, name, attempt), stable across runs.

    `attempt` lets generation retries draw fresh layouts while staying a pure
    function of the seed.
    """
    return np.random.default_rng(np.random.SeedSequence([seed, attempt, zlib.crc32(name.encode())]))


def config_hash(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def make_world_id(recipe: str, seed: int, config: dict) -> str:
    return f"{recipe}-{seed:06d}-{config_hash(config)[:8]}"
