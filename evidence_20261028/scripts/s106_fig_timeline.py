# -*- coding: utf-8 -*-
"""S106 (agent F, F-22) - Paper figure: timeline of one logged pass with BLIND TRACK identity (replaces
fig_twin2_real_timeline_G, which used identity by reprojection).

Data and code reused read-only from agent T4: s83.load_blind('dt0') (cache T4/tracks_dt0.pkl, not rebuilt),
s83.support_feed_TL + s30.pd_params / pd_global (P_D models as in s84), s83.sim_blind (simulator), s83.support_view
(the support is represented by the member track with the newest delivered detection), s83.calibration (Ccal p, T_B)
and s30.channel_T with keep_bursts=True: the SAME channel seeds as s84 (CRN with every Ccal table of T4).
Belief and halo: s33.belief_eq5 / belief_piecewise / halo_eq6 with s33.LAM0, KAPPA, RMAX, V_IFU, applied to the age
and state of the representative track; the R95 of the halo is the r95 of the newest delivered detection of that track
(member r95 of s83 tracks; 23 m before the first one, as s33.last_r95).

Selection rule - FIXED IN THIS DOCSTRING BEFORE THE FIRST RUN OF THIS SCRIPT (28-10-2026): the s78 rule unchanged,
applied to the support view of the blind-track twin:
  configuration: blind tracks (T4, dt0), calibrated GE channel (Ccal, 50 rollouts, s84 seeds), three-state rule R = 1,
  tau_s = 1 s, margin 4 deg; Epistemic-PD alpha = 0.05 alongside.
  Iterate rollout r = 0, 1, ..., 49, then flights in FLIGHT_ORDER, then supports in ground-truth file order.
  Event (a): a tick at which the support is in the true FoV (d <= 215 m), the twin shows IN_VIEW_UNCONFIRMED (code
             WARN), the delivered age exceeds 1 s and the lossless counterfactual is fresh (a datagram was lost).
  Event (b): a tick at which a stale entity (age > 1 s at both ticks and growing) switches RET <-> WARN.
  Take the first (r, flight, support) with an (a) and a (b) no more than 40 s apart; plot
  [min(t_a, t_b) - 6 s, max(t_a, t_b) + 6 s]. Fallback (declared): first (r, flight, support) with an (a); t_b = t_a.
Outputs: figures/paper/fig_timeline.pdf/.png; local_data/evidence_20261028/F/timeline_blind_selected.csv (the plotted
series) and timeline_blind_selected.json (selection).
Usage: PY s106_fig_timeline.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s33_twin2_belief as S33  # noqa: E402
from common import HEAVY  # noqa: E402

FDIR = HEAVY / "F"


def run():
    TL, _ = B.load_blind("dt0", log=lambda *a: None)
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    cal = B.calibration(log=lambda *a: None)
    cfg = dict(C.BASE_CFG)
    masks, bursts = C.channel_T(TL, cal["p"], cal["TB"], C.N_MC, keep_bursts=True)
    sim1 = B.sim_blind(TL, masks, cfg, pdp, PDg, alphas=(0.05,))
    sim0 = B.sim_blind(TL, B.lossless(TL), cfg, pdp, PDg, alphas=(0.05,))
    return TL, cal, masks, bursts, sim1, sim0


def select(TL, sim1, sim0, window=40.0):
    views = []
    for tl, f, f0 in zip(TL, sim1, sim0):
        S1, A1, REP = B.support_view(f, tl, "EpiR1")
        A0 = B.support_view(f0, tl, "EpiR1")[1][0]
        views.append((S1, A1, REP, A0))
    first_a = None
    for r in range(C.N_MC):
        for fi, tl in enumerate(TL):
            S1, A1, REP, A0 = views[fi]
            Sx, A = S1[r], A1[r].astype(float); t = tl["t"]
            inF = tl["V"] & (tl["D"] <= C.D_NEAR)
            for j, pid in enumerate(tl["pids"]):
                ev_a = np.where(inF[:, j] & (Sx[:, j] == C.WARN) & (A[:, j] > C.TAU_REF) & (A0[:, j] <= C.TAU_REF))[0]
                if len(ev_a) and first_a is None:
                    first_a = dict(r=r, fi=fi, fid=tl["fid"], j=j, pid=pid, ka=int(ev_a[0]), kb=int(ev_a[0]), rule="fallback (a) only")
                k = np.arange(1, len(t))
                ok = (A[k, j] > C.TAU_REF) & (A[k - 1, j] > C.TAU_REF) & (A[k, j] > A[k - 1, j])
                sw = ((Sx[k, j] == C.RET) & (Sx[k - 1, j] == C.WARN)) | ((Sx[k, j] == C.WARN) & (Sx[k - 1, j] == C.RET))
                ev_b = k[ok & sw]
                for ka in ev_a:
                    near = [kb for kb in ev_b if abs(t[kb] - t[ka]) <= window]
                    if near:
                        kb = min(near, key=lambda x: t[x])
                        return dict(r=r, fi=fi, fid=tl["fid"], j=j, pid=pid, ka=int(ka), kb=int(kb), rule="main (a)+(b) within 40 s"), views
    return first_a, views


def series(sel, TL, masks, sim1, views):
    r, fi, j = sel["r"], sel["fi"], sel["j"]
    tl, f = TL[fi], sim1[fi]; fid = tl["fid"]; t = tl["t"]; n = len(t)
    S1, A1, REP, _ = views[fi]
    Sx = S1[r][:, j]; A = A1[r][:, j].astype(float); rep = REP[r][:, j]
    js = tl["sup_set"][j]
    SPD = B.support_view(f, tl, "EpiPD")[0][r][:, j]
    # detections of the support's tracks: generated on board / delivered (age 0 at that tick)
    Ftr = tl["Ftr"]; At = f["A1"][r]
    gen = np.zeros(n, bool); deliv = np.zeros(n, bool)
    for q in js:
        gen |= Ftr[:, q]; deliv |= Ftr[:, q] & (At[:, q] <= 1e-6)
    # ground frustum of the representative track, on the newest delivered pose (as in sim_blind)
    PS = masks[r][fid][2]
    pose_ok = ~np.all(PS, axis=1)
    last_pose = np.maximum.accumulate(np.where(pose_ok, np.arange(n), 0))
    VISV = B.vis_versions(tl, cfg_margin())
    HV = f["HV1"][r]
    vg = np.zeros(n, bool)
    for si in range(n):
        if rep[si] >= 0:
            q = js[rep[si]]; hv = HV[si, q]
            vg[si] = hv >= 0 and bool(VISV[last_pose[si], hv])
    # r95 of the newest delivered detection of the representative track
    R95tr = np.full((n, tl["n_tr"]), np.nan)
    for q, tr in enumerate(tl["tracks"]):
        for m in tr["members"]:
            si = int(m["si"])
            if 0 <= si < n and np.isfinite(m["r95"]):
                R95tr[si, q] = m["r95"] if np.isnan(R95tr[si, q]) else min(R95tr[si, q], m["r95"])
    cur = np.full(tl["n_tr"], np.nan); r95 = np.full(n, np.nan)
    for si in range(n):
        upd = (At[si] <= 1e-6) & np.isfinite(R95tr[si])
        cur = np.where(upd, R95tr[si], cur)
        if rep[si] >= 0:
            r95[si] = cur[js[rep[si]]]
    r95 = np.nan_to_num(r95, nan=23.0)
    A3, S3, R3 = A[None, :, None], Sx[None, :, None], r95[None, :, None]
    b5 = S33.belief_eq5(A3, S3, S33.LAM0)[0, :, 0]
    bp, hp = S33.belief_piecewise(A3, S3, S33.LAM0, R3)
    bp, hp = bp[0, :, 0], hp[0, :, 0]
    h6 = S33.halo_eq6(A3, S3, R3)[0, :, 0]
    shown = Sx != C.ABSENT          # belief and halo exist only while the proxy is displayed
    b5 = np.where(shown, b5, np.nan); bp = np.where(shown, bp, np.nan)
    h6 = np.where(shown, h6, np.nan); hp = np.where(shown, hp, np.nan)
    inF = (tl["V"] & (tl["D"] <= C.D_NEAR))[:, j]
    return dict(t=t, inF=inF, vg=vg, gen=gen, deliv=deliv, S=Sx, SPD=SPD, A=A, b5=b5, bp=bp, h6=h6, hp=hp, r95=r95,
                rep=np.array([js[x] if x >= 0 else -1 for x in rep]))


def cfg_margin():
    return C.BASE_CFG["margin"]


def figure(sel, d, bursts, tl):
    plt = S.setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    t = d["t"]; r = sel["r"]
    ta, tb = t[sel["ka"]], t[sel["kb"]]
    w0, w1 = min(ta, tb) - 6.0, max(ta, tb) + 6.0
    k = (t >= w0) & (t <= w1)
    fig, axs = plt.subplots(4, 1, figsize=(S.FULL, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 0.95, 1.2, 1.1]})
    ax = axs[0]
    for (b0, b1) in bursts[r][tl["fid"]]:
        if b1 >= w0 and b0 <= w1:
            ax.axvspan(max(b0, w0), min(b1, w1), color="#d4d4d4", lw=0, zorder=0)
    ax.broken_barh([(x, C.DT * 1.02) for x in t[k & d["inF"]]], (1.65, 0.7), facecolors=S.INK2)
    ax.broken_barh([(x, C.DT * 1.02) for x in t[k & d["vg"]]], (0.65, 0.7), facecolors=S.OI["grey"])
    ax.scatter(t[k & d["deliv"]], np.full((k & d["deliv"]).sum(), -0.1), marker="o", s=12, color=S.OI["green"], zorder=3)
    lost = k & d["gen"] & ~d["deliv"]
    ax.scatter(t[lost], np.full(lost.sum(), -0.1), marker="x", s=16, color=S.OI["vermillion"], linewidths=1.1, zorder=3)
    ax.set_yticks([2.0, 1.0, -0.1]); ax.set_yticklabels(["In reference frustum", "In ground frustum", "On-board detections"])
    ax.set_ylim(-0.6, 2.6); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.5, color=S.OI["green"], label="delivered"),
                       Line2D([], [], ls="", marker="x", ms=5, mew=1.1, color=S.OI["vermillion"], label="datagram lost"),
                       Patch(color="#d4d4d4", label="link in the bad state")],
              loc="lower right", ncol=3, bbox_to_anchor=(1.0, 1.0), fontsize=7.4, columnspacing=1.0, handletextpad=0.3)
    ax = axs[1]
    for y, st in ((1.0, d["S"]), (0.0, d["SPD"])):
        for code, key in ((C.LIVE, "LIVE"), (C.RET, "RET"), (C.WARN, "WARN"), (C.PEND, "PEND")):
            m = k & (st == code)
            ax.broken_barh([(x, C.DT * 1.02) for x in t[m]], (y - 0.33, 0.66), facecolors=S.STATE_COL[key], linewidth=0)
    ax.set_yticks([1.0, 0.0]); ax.set_yticklabels(["Three-state rule", "Epistemic-PD"]); ax.set_ylim(-0.55, 1.55)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=S.STATE_COL[s_], label=S.STATE_NAME[s_]) for s_ in ("LIVE", "RET", "WARN", "PEND")
                       if np.any(k & ((d["S"] == getattr(C, s_)) | (d["SPD"] == getattr(C, s_))))],
              loc="lower right", ncol=3, bbox_to_anchor=(1.0, 1.0), fontsize=7.2, columnspacing=1.0, handletextpad=0.4)
    ax = axs[2]
    ax.plot(t[k], d["b5"][k], color=S.OI["vermillion"], lw=1.1, ls="--", label="Closed form (current rate)")
    ax.plot(t[k], d["bp"][k], color=S.INK, lw=1.3, label="Cumulative hazard, Eq. (S1)")
    ax.set_ylabel("Belief $b_i(t)$"); ax.set_ylim(0, 1.08); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=7.4)
    ax = axs[3]
    ax.plot(t[k], d["h6"][k], color=S.OI["vermillion"], lw=1.1, ls="--", label="Closed form (current rate)")
    ax.plot(t[k], d["hp"][k], color=S.INK, lw=1.3, label="Integrated form")
    ax.set_ylabel("Halo radius (m)"); ax.set_xlabel("Flight time (s)"); ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0), fontsize=7.4)
    for i, ax in enumerate(axs):
        ax.axvline(ta, color=S.OI["vermillion"], lw=0.7, ls=":"); ax.axvline(tb, color=S.OI["blue"], lw=0.7, ls=":")
        S.panel_letter(ax, "abcd"[i])
        ax.texts[-1].set_ha("right"); ax.texts[-1].set_va("bottom"); ax.texts[-1].set_position((-0.005, 1.02))
    axs[0].set_xlim(w0, w1)
    fig.tight_layout(h_pad=0.6)
    S.save(fig, "fig_timeline")
    return ta, tb, w0, w1


def main():
    TL, cal, masks, bursts, sim1, sim0 = run()
    sel, views = select(TL, sim1, sim0)
    if sel is None:
        print("no (a) event with blind tracks on Ccal: figure not made; keep the reprojection timeline")
        return
    tl = TL[sel["fi"]]
    d = series(sel, TL, masks, sim1, views)
    ta, tb, w0, w1 = figure(sel, d, bursts, tl)
    k = (d["t"] >= w0) & (d["t"] <= w1)
    # numbers for the caption
    jumps = np.abs(np.diff(d["b5"][k])); jp = np.abs(np.diff(d["bp"][k]))
    kb = sel["kb"]
    print(f"closed-form belief at t_b: {d['b5'][kb - 1]:.3f} -> {d['b5'][kb]:.3f}; Eq. (2): {d['bp'][kb - 1]:.3f} -> {d['bp'][kb]:.3f}")
    print(f"halo at t_b: closed {d['h6'][kb - 1]:.2f} -> {d['h6'][kb]:.2f}; integrated {d['hp'][kb - 1]:.2f} -> {d['hp'][kb]:.2f}")
    tr = [(float(d["t"][k][i + 1]), d["S"][k][i], d["S"][k][i + 1]) for i in range(k.sum() - 1) if d["S"][k][i] != d["S"][k][i + 1]]
    info = dict(sel, support_label=S.support_label(sel["pid"]), t_a_s=float(ta), t_b_s=float(tb), window_s=[float(w0), float(w1)],
                p=cal["p"], T_B=cal["TB"], max_jump_closed_form=float(np.nanmax(jumps)), max_step_integrated=float(np.nanmax(jp)),
                transitions=[(round(a, 2), int(b), int(c)) for a, b, c in tr],
                rep_tracks=sorted({int(x) for x in d["rep"][k] if x >= 0}),
                track_names=[tl["tracks"][q].get("name", q) if isinstance(tl["tracks"][q], dict) else q for q in sorted({int(x) for x in d["rep"][k] if x >= 0})],
                halo_range_m=[float(np.nanmin(d["hp"][k])), float(np.nanmax(d["hp"][k]))])
    print(json.dumps(info, indent=1, default=str))
    FDIR.mkdir(parents=True, exist_ok=True)
    (FDIR / "timeline_blind_selected.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    with (FDIR / "timeline_blind_selected.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t_s", "in_true_fov", "ground_fov_rep", "detection_generated", "detection_delivered", "rep_track", "age_s",
                     "state_rule_R1", "state_epistemic_pd", "belief_closed_form", "belief_eq2", "halo_closed_form_m", "halo_integrated_m", "r95_m"])
        for i in np.where(k)[0]:
            wr.writerow([round(float(d["t"][i]), 3), int(d["inF"][i]), int(d["vg"][i]), int(d["gen"][i]), int(d["deliv"][i]), int(d["rep"][i]),
                         round(float(d["A"][i]), 3), int(d["S"][i]), int(d["SPD"][i]), round(float(d["b5"][i]), 4), round(float(d["bp"][i]), 4),
                         round(float(d["h6"][i]), 3), round(float(d["hp"][i]), 3), round(float(d["r95"][i]), 2)])


if __name__ == "__main__":
    main()
