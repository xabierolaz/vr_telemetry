# -*- coding: utf-8 -*-
"""S90 - agent V3 (REVC-09): physical-time GE channel (Ccal) plus i.i.d. residual packet loss in the Good state.

This module is the SHARED INTERFACE between the video side (s91, agent V3) and the twin side (agent T4).
Importing it has no side effects. `python s90_residual_channel.py` writes the seed table and test vectors to
local_data/evidence_20261028/V3/ (channel_seeds.csv, iid_test_vectors.json).

Channel of rollout (clip, mc) at residual loss p_G:
  lost(t, stream) = GE_bad(t)  OR  iid(stream, t)
  * GE_bad: s20.channel(clip, flight, 0.0579, 2.3919, mc)  -> identical realisation (seed s20.seed_of) to the
    headline Ccal runs of s22/s23/s26 (burst part with the Ccal seeds).
  * iid(stream, t): Bernoulli(p_G) per packet, i.i.d., drawn from a counter-based hash, so it is a PURE FUNCTION
    of (seed_iid(clip, p_G, mc), stream, send time t, occurrence index of t within the call). It does not depend
    on call order, on how many other packets exist, or on the process. Packets with exactly the same send time
    in one stream are disambiguated by their order of appearance in the array (stable).
    - seed_iid(clip, p_G, mc) = first 8 bytes (little endian) of SHA-256("V3iid|<clip>|<p_G:.4f>|<mc>")
    - salt(stream)            = first 8 bytes (little endian) of SHA-256("V3stream|<stream>")
    - t_ns                    = round(t * 1e9) as int64 (t in seconds, pose clock = s20 channel clock)
    - x = seed + salt*K1 + t_ns*K2 + occ*K3 (mod 2^64), u = splitmix64(x) >> 11 * 2^-53, lost iff u < p_G
  Stream names used by the video: "video_src" (RTP source packets), "video_par" (FEC parity packets).
  Recommended for the twin (T4): "twin_pose" (20 Hz pose packets), "twin_obst" (5 Hz obstacle datagrams),
  "twin_obst_copy<k>" for the k-th redundant copy (k >= 2) if R > 1. Any other name works; it only changes the salt.
  p_G = 0.0056: aggregate LTE packet loss 0.56 % (Chintareddy et al. 2026, arXiv:2605.27755). Also p_G = 0.02.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CCAL_P, CCAL_TB = 0.0579, 2.3919
P_G_LTE = 0.0056
P_G_HI = 0.02
P_G_LIST = (P_G_LTE, P_G_HI)
_K1 = np.uint64(0x9E3779B97F4A7C15)
_K2 = np.uint64(0xBF58476D1CE4E5B9)
_K3 = np.uint64(0x94D049BB133111EB)


def seed_iid(clip, p_g, mc):
    return int.from_bytes(hashlib.sha256(f"V3iid|{clip}|{p_g:.4f}|{mc}".encode()).digest()[:8], "little")


def salt(stream):
    return int.from_bytes(hashlib.sha256(f"V3stream|{stream}".encode()).digest()[:8], "little")


def _splitmix64(x):
    x = x.copy()
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return x


def _occurrence(t_ns):
    """Stable occurrence index of each value among equal values (0 for the first, 1 for the second, ...)."""
    order = np.argsort(t_ns, kind="stable")
    s = t_ns[order]
    first = np.r_[True, s[1:] != s[:-1]]
    grp_start = np.maximum.accumulate(np.where(first, np.arange(len(s)), 0))
    occ = np.empty(len(s), np.int64)
    occ[order] = np.arange(len(s)) - grp_start
    return occ


def iid_uniform(seed, stream, times):
    times = np.asarray(times, dtype=float).ravel()
    if len(times) == 0:
        return np.zeros(0)
    t_ns = np.round(times * 1e9).astype(np.int64)
    occ = _occurrence(t_ns)
    with np.errstate(over="ignore"):
        x = (np.uint64(seed) + np.uint64(salt(stream)) * _K1 + t_ns.astype(np.uint64) * _K2 + occ.astype(np.uint64) * _K3)
    return (_splitmix64(x) >> np.uint64(11)).astype(np.float64) * (2.0 ** -53)


def iid_lost(seed, stream, times, p_g):
    return iid_uniform(seed, stream, times) < p_g


class ResidualChannel:
    """GE realisation (any object with .lost(times)) OR i.i.d. residual loss p_G per packet."""

    def __init__(self, ge, seed, p_g):
        self.ge, self.seed, self.p_g = ge, int(seed), float(p_g)
        self.p = getattr(ge, "p", None)

    def lost_parts(self, times, stream):
        times = np.asarray(times, dtype=float)
        g = self.ge.lost(times)
        i = iid_lost(self.seed, stream, times, self.p_g).reshape(times.shape) if self.p_g > 0 else np.zeros(times.shape, bool)
        return g, i

    def lost(self, times, stream):
        g, i = self.lost_parts(times, stream)
        return g | i


def make_channel(clip, flight, mc, p_g, p=CCAL_P, tb=CCAL_TB):
    """The rollout channel of (clip, mc) at residual loss p_G. Burst part = Ccal realisation of s20 (same seed)."""
    from s20_select_clips import channel
    return ResidualChannel(channel(clip, flight, p, tb, mc), seed_iid(clip, p_g, mc), p_g)


def main():
    from common import HEAVY
    from s20_select_clips import load_clips, seed_of
    out = HEAVY / "V3"
    out.mkdir(parents=True, exist_ok=True)
    rows = ["clip,flight,mc,p_G,ge_p,ge_T_B_s,seed_ge_s20,seed_iid"]
    for c in load_clips():
        for pg in P_G_LIST:
            for mc in range(50):
                rows.append(f"{c['clip']},{c['flight']},{mc},{pg:.4f},{CCAL_P},{CCAL_TB},{seed_of(c['clip'], CCAL_P, CCAL_TB, mc)},{seed_iid(c['clip'], pg, mc)}")
    (out / "channel_seeds.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # test vectors: a fixed time grid, three streams, one clip/mc; plus the realised iid rate on 10^6 draws
    tv = {"clip": "A1", "mc": 0, "p_G": P_G_LTE, "seed_iid": seed_iid("A1", P_G_LTE, 0), "times_s": [], "streams": {}}
    t = np.round(np.arange(0.0, 20.0, 0.01) + 14.99, 6)
    t = np.r_[t, t[:5]]                       # duplicated timestamps -> occurrence index 1
    tv["times_s"] = t.tolist()
    for s in ("video_src", "video_par", "twin_pose", "twin_obst"):
        u = iid_uniform(tv["seed_iid"], s, t)
        tv["streams"][s] = {"salt": salt(s), "u_first10": [round(float(x), 12) for x in u[:10]],
                            "lost_idx": np.where(u < P_G_LTE)[0].tolist(), "u_dup_last5": [round(float(x), 12) for x in u[-5:]]}
    big = iid_uniform(12345, "video_src", np.arange(1_000_000) * 1e-3)
    tv["check_rate_1e6"] = {"mean_u": float(big.mean()), "rate_at_0.0056": float((big < P_G_LTE).mean()),
                            "rate_at_0.02": float((big < P_G_HI).mean())}
    (out / "iid_test_vectors.json").write_text(json.dumps(tv, indent=1), encoding="utf-8")
    print(json.dumps(tv["check_rate_1e6"]), "->", out)


if __name__ == "__main__":
    main()
