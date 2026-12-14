# -*- coding: utf-8 -*-
"""Site configuration of the analysis chain (corridor gate, flights, survey area, private input paths).

Everything that describes WHERE the flights took place lives in a JSON file, not in the code:

  1. the file named by the environment variable PB_SITE_CONFIG, if set;
  2. otherwise local_data/site_config.json (private; not in the public repository);
  3. otherwise evidence_20261028/config/site_config.example.json (public; a synthetic site that is
     coherent with examples/synthetic_demo/ but has nothing to do with the real flights).

Relative paths inside the file are relative to the repository root. The loader is read-only and has
no side effects other than one line on stderr when it falls back to the synthetic example.
Schema: see evidence_20261028/config/README.md.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_VAR = "PB_SITE_CONFIG"
PRIVATE = REPO_ROOT / "local_data" / "site_config.json"
EXAMPLE = REPO_ROOT / "evidence_20261028" / "config" / "site_config.example.json"

_CACHE: dict = {}


def config_path() -> Path:
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        p = Path(env)
        return p if p.is_absolute() else (REPO_ROOT / p)
    return PRIVATE if PRIVATE.exists() else EXAMPLE


def load() -> dict:
    """The site configuration as a dict (cached per path). Adds '_path' and '_is_example'."""
    p = config_path()
    key = str(p)
    if key not in _CACHE:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        cfg["_path"] = str(p)
        cfg["_is_example"] = bool(cfg.get("synthetic", False))
        if p == EXAMPLE and not os.environ.get(ENV_VAR):
            print(f"[site_config] {PRIVATE} not found: using the SYNTHETIC example site {EXAMPLE.name} "
                  "(outputs are not results of the paper)", file=sys.stderr)
        _CACHE[key] = cfg
    return _CACHE[key]


def repo_path(rel) -> Path:
    """Path of a configuration entry: relative entries are relative to the repository root."""
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p
