# -*- coding: utf-8 -*-
"""S41 (agent G) - Independent GIS corridor axis from OpenStreetMap (F-10, M20).

Downloads power=line / minor_line / cable ways and power=pole / tower nodes around both
corridors from the public Overpass API (data (c) OpenStreetMap contributors, ODbL 1.0).
The raw response is UNTRUSTED data: it is stored byte-for-byte in
local_data/evidence_20261028/G/osm/ together with the query, endpoint, UTC timestamp and
SHA-256, and only ever parsed as JSON (never executed). A second call with --parse-only
re-parses the stored response without network access.

Usage:  PY -I s41_osm_fetch.py [--parse-only]
Output: G/osm/overpass_<corr>_query.txt, G/osm/overpass_<corr>_response.json (raw),
        G/osm/overpass_<corr>_log.json, G/osm_parsed/osm_power_<corr>.json (parsed, our own file).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2]
G = PAPER / "local_data" / "evidence_20261028" / "G"
RAW = G / "osm"
PARSED = G / "osm_parsed"
ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
             "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
# (south, west, north, east): ~600 m margin around the GT supports of each corridor
# A_wide: ~3 km around A; A_sanity: control (roads). Values: site configuration, "osm_bbox_swne" (tools/site_config.py).
sys.path.insert(0, str(PAPER / "tools"))
import site_config  # noqa: E402
BBOX = {k: tuple(float(x) for x in v) for k, v in site_config.load()["osm_bbox_swne"].items()}


def query(bbox, corr=""):
    s, w, n, e = bbox
    b = f"{s},{w},{n},{e}"
    if corr.endswith("_sanity"):  # control query: the server does return data for this bbox (main roads)
        return ('[out:json][timeout:90];\n'
                f'way["highway"~"^(motorway|trunk|primary|secondary)$"]({b});\nout tags;\n')
    return (f'[out:json][timeout:90];\n(\n  way["power"~"^(line|minor_line|cable)$"]({b});\n'
            f'  node["power"~"^(pole|tower|portal)$"]({b});\n);\nout body geom;\n')


def fetch(corr):
    q = query(BBOX[corr], corr)
    (RAW / f"overpass_{corr}_query.txt").write_text(q, encoding="utf-8")
    data = urllib.parse.urlencode({"data": q}).encode()
    import time
    last = None
    for attempt in range(12):
        ep = ENDPOINTS[attempt % len(ENDPOINTS)]
        req = urllib.request.Request(ep, data=data, headers={"User-Agent": "upna-vrih-evidence-G/1.0 (research audit)"})
        t = dt.datetime.now(dt.timezone.utc).isoformat()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
                status = r.status
            break
        except Exception as ex:  # noqa: BLE001
            last = f"{ep}: {ex}"; print("retry", attempt, last); time.sleep(min(90, 15 + 15 * attempt))
    else:
        raise RuntimeError(last)
    ENDPOINT = ep
    (RAW / f"overpass_{corr}_response.json").write_bytes(body)
    rec = {"corridor": corr, "endpoint": ENDPOINT, "bbox_swne": BBOX[corr], "utc_request": t, "http_status": status,
            "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "license": "ODbL 1.0, (c) OpenStreetMap contributors",
           "query_file": f"overpass_{corr}_query.txt", "response_file": f"overpass_{corr}_response.json"}
    (RAW / f"overpass_{corr}_log.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def parse(corr):
    raw = json.loads((RAW / f"overpass_{corr}_response.json").read_text(encoding="utf-8"))
    ways, nodes = [], []
    for el in raw.get("elements", []):
        tags = {k: str(v) for k, v in (el.get("tags") or {}).items()}
        if el.get("type") == "way" and "geometry" in el:
            ways.append({"id": int(el["id"]), "power": tags.get("power", ""), "voltage": tags.get("voltage", ""),
                         "operator": tags.get("operator", ""), "name": tags.get("name", ""),
                         "coords": [[float(p["lat"]), float(p["lon"])] for p in el["geometry"]]})
        elif el.get("type") == "node":
            nodes.append({"id": int(el["id"]), "power": tags.get("power", ""), "lat": float(el["lat"]), "lon": float(el["lon"]),
                          "ref": tags.get("ref", ""), "operator": tags.get("operator", "")})
    meta = raw.get("osm3s", {})
    out = {"corridor": corr, "osm_base_timestamp": meta.get("timestamp_osm_base", ""), "n_ways": len(ways), "n_nodes": len(nodes),
           "ways": ways, "nodes": nodes}
    (PARSED / f"osm_power_{corr}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(corr, "ways", len(ways), [(w["id"], w["power"], w["voltage"], len(w["coords"])) for w in ways], "nodes", len(nodes),
          "osm_base", out["osm_base_timestamp"])


def main():
    RAW.mkdir(parents=True, exist_ok=True); PARSED.mkdir(parents=True, exist_ok=True)
    if "--parse-only" not in sys.argv:
        for c in ("A", "B", "A_wide", "A_sanity"):
            lp, rp = RAW / f"overpass_{c}_log.json", RAW / f"overpass_{c}_response.json"
            if lp.exists() and rp.exists() and json.loads(lp.read_text())["sha256"] == hashlib.sha256(rp.read_bytes()).hexdigest():
                print(c, "already fetched", lp.read_text()); continue
            print(json.dumps(fetch(c), indent=2))
    for c in ("A", "B", "A_wide"):
        parse(c)
    san = json.loads((RAW / "overpass_A_sanity_response.json").read_text(encoding="utf-8"))
    names = sorted({(e.get("tags") or {}).get("ref", "") or (e.get("tags") or {}).get("name", "") for e in san.get("elements", [])})
    (PARSED / "osm_A_sanity.json").write_text(json.dumps({"n_road_ways": len(san.get("elements", [])), "refs_or_names": names}, indent=1), encoding="utf-8")
    print("A_sanity road ways", len(san.get("elements", [])), names)


if __name__ == "__main__":
    main()
