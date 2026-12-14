# -*- coding: utf-8 -*-
"""S33 - Piecewise belief / halo (F-09, M15) and the real-trace timeline that replaces Fig. 2(d).

Reference functions (pure Python/numpy, meant to be ported 1:1 to PorceSemanticProxyActor.cpp):
  belief_eq5      : Eq. (5) as printed and as implemented (PorceSemanticProxyActor.cpp:1494-1496):
                    b = exp(-lam_live*min(age, tau_s) - lam(sigma_now)*max(0, age - tau_s))
  belief_piecewise: cumulative hazard b(t) = exp(-int_{t_conf}^{t} lam(sigma(s)) ds), the state being
                    sampled at the 5 Hz render clock and held over each 0.206 s interval; reset at every
                    delivered confirmation.  Same construction for the halo:
                    r = min(r_max, kappa*R95 + int v(sigma(s)) ds) instead of v(sigma_now)*max(0, age-tau_s).
Traces: Epistemic contract R=1 on the dense feed (real detector at every tick), channel T, lossless
and p = 0.15, T_B = 1.03 s, 50 CRN rollouts (S2/S31 seeds).
Lambda sensitivity: each of lam_live = 0.08, lam_occ = 0.017, lam_fov = 0.37 s^-1 halved and doubled
(one at a time). The lambdas cannot be calibrated from these data: every surveyed support exists for
the whole campaign, so the empirical removal hazard is 0 for every state.

Timeline figure - selection rule, fixed BEFORE looking at any trace:
  configuration: dense feed, channel T, p = 0.15, T_B = 1.03 s, S2 seed set; contract R=1, tau_s = 1 s.
  Iterate rollout r = 0, 1, ..., then flights in FLIGHT_ORDER, then supports in ground-truth file order.
  Event (a) = a tick at which the support is in the true FoV, the twin shows IN_FRUSTUM_UNCONFIRMED and
  the lossless counterfactual is fresh (a detection was produced but its datagram was lost).
  Event (b) = a tick at which a stale entity (no confirmation between the two ticks, delivered age > 1 s)
  switches OUT_OF_FOV_RETAINED <-> IN_FRUSTUM_UNCONFIRMED.
  Take the first (r, flight, support) with an (a) and a (b) no more than 40 s apart (first (a) in time
  that has such a (b); earliest such (b)); plot [min(t_a, t_b) - 6 s, max(t_a, t_b) + 6 s].
Outputs: tables/t_twin2_belief_eq5_vs_piecewise.csv, t_twin2_belief_lambda_sens.csv,
figures/fig_twin2_real_timeline.pdf/.png, local_data/.../T/twin2_timeline_selected.csv, T/s33.log
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402

LAM0 = {"LIVE": 0.08, "OOF": 0.017, "IFU": 0.37}
KAPPA, RMAX, V_IFU = 0.10, 4.50, 0.55
TAU_S = 1.0


def lam_of_state(S, lam):
    """Map displayed state codes to hazard rates (RET -> OOF, WARN/PEND -> IFU, LIVE -> LIVE)."""
    out = np.full(S.shape, lam["LIVE"])
    out = np.where(S == C.RET, lam["OOF"], out)
    out = np.where((S == C.WARN) | (S == C.PEND), lam["IFU"], out)
    return out


def belief_eq5(age, S, lam, tau_s=TAU_S):
    return np.exp(-lam["LIVE"] * np.minimum(age, tau_s) - lam_of_state(S, lam) * np.maximum(0.0, age - tau_s))


def halo_eq6(age, S, r95, tau_s=TAU_S):
    v = np.where((S == C.WARN) | (S == C.PEND), V_IFU, 0.0)
    return np.minimum(RMAX, KAPPA * r95 + v * np.maximum(0.0, age - tau_s))


def belief_piecewise(age, S, lam, r95, tau_s=TAU_S):
    """age, S, r95: (R, n, P) along the tick axis 1. Returns belief and halo arrays of the same shape."""
    R, n, P = age.shape
    b = np.empty_like(age, dtype=float); h = np.empty_like(age, dtype=float)
    Ipost = np.zeros((R, P)); Hpost = np.zeros((R, P)); prev = np.full((R, P), np.inf)
    lamS = lam_of_state(S, lam)
    vS = np.where((S == C.WARN) | (S == C.PEND), V_IFU, 0.0)
    for k in range(n):
        a = age[:, k].astype(float)
        reset = ~(a >= prev - 1e-6)                        # new confirmation (age dropped) or first tick
        post_now = np.maximum(0.0, a - tau_s)
        post_prev = np.where(reset, 0.0, np.maximum(0.0, prev - tau_s))
        inc = np.where(np.isfinite(post_now), post_now - post_prev, 0.0)
        Ipost = np.where(reset, 0.0, Ipost) + lamS[:, k] * inc
        Hpost = np.where(reset, 0.0, Hpost) + vS[:, k] * inc
        b[:, k] = np.exp(-lam["LIVE"] * np.minimum(a, tau_s) - Ipost)
        h[:, k] = np.minimum(RMAX, KAPPA * r95[:, k] + Hpost)
        prev = a
    return b, h


def last_r95(sim_f, tl, R):
    """R95 of the last DELIVERED detection of each support (from the dense geolocated detections)."""
    A = sim_f["A1"]; n = A.shape[1]
    out = np.full(A.shape, np.nan)
    cur = np.full((R, A.shape[2]), np.nan)
    for k in range(n):
        conf = A[:, k] <= 1e-6                            # delivered at this tick (age 0)
        cur = np.where(conf & np.isfinite(tl["R95"][k])[None, :], tl["R95"][k][None, :], cur)
        out[:, k] = cur
    return np.nan_to_num(out, nan=23.0)


def discrepancy(sim, TL, lam, tag):
    rows = []
    agg = {"absdiff": [], "jump_eq5": 0, "jump_pw": 0, "trans": 0, "trans_absdiff": [], "halo_absdiff": [],
           "b_ret": [], "b_warn": [], "below05": 0, "n_post": 0}
    for f, tl in zip(sim, TL):
        S = f["S"]["EpiR1"]; A = f["A1"].astype(float); R = S.shape[0]
        disp = (S != C.ABSENT)
        r95 = last_r95(f, tl, R)
        b5 = belief_eq5(A, S, lam); bp, hp = belief_piecewise(A, S, lam, r95)
        h6 = halo_eq6(A, S, r95)
        post = disp & (A > TAU_S)
        d = np.abs(b5 - bp)
        agg["absdiff"].append(d[post]); agg["halo_absdiff"].append(np.abs(h6 - hp)[post])
        cont = post[:, 1:] & post[:, :-1] & (A[:, 1:] > A[:, :-1])
        thr = 1.0 - np.exp(-max(lam.values()) * C.DT) + 1e-3     # largest change a continuous decay can make in one tick
        agg["jump_eq5"] += int((cont & (np.abs(np.diff(b5, axis=1)) > thr)).sum())
        agg["jump_pw"] += int((cont & (np.abs(np.diff(bp, axis=1)) > thr)).sum())
        tr = cont & (((S[:, 1:] == C.RET) & (S[:, :-1] == C.WARN)) | ((S[:, 1:] == C.WARN) & (S[:, :-1] == C.RET)))
        agg["trans"] += int(tr.sum())
        agg["trans_absdiff"].append(np.abs(np.diff(b5, axis=1))[tr])
        agg["b_ret"].append(bp[post & (S == C.RET)]); agg["b_warn"].append(bp[post & (S == C.WARN)])
        agg["below05"] += int((post & (bp < 0.5)).sum()); agg["n_post"] += int(post.sum())
    ad = np.concatenate(agg["absdiff"]); hd = np.concatenate(agg["halo_absdiff"]); td = np.concatenate(agg["trans_absdiff"])
    br = np.concatenate(agg["b_ret"]); bw = np.concatenate(agg["b_warn"])
    return {"scenario": tag, "lam_live": lam["LIVE"], "lam_occ": lam["OOF"], "lam_fov": lam["IFU"],
            "n_post_tau_support_ticks": agg["n_post"],
            "max_abs_b_eq5_minus_piecewise": round(float(ad.max()), 4) if ad.size else 0.0,
            "mean_abs_b_diff": round(float(ad.mean()), 4) if ad.size else 0.0,
            "p95_abs_b_diff": round(float(np.percentile(ad, 95)), 4) if ad.size else 0.0,
            "share_abs_b_diff_gt_0.1_pct": round(100.0 * float((ad > 0.1).mean()), 2) if ad.size else 0.0,
            "OOF_IFU_transitions_of_stale_entities": agg["trans"],
            "mean_jump_eq5_at_transition": round(float(td.mean()), 4) if td.size else "",
            "max_jump_eq5_at_transition": round(float(td.max()), 4) if td.size else "",
            "jumps_eq5_beyond_max_smooth_decay": agg["jump_eq5"], "jumps_piecewise_beyond_max_smooth_decay": agg["jump_pw"],
            "max_abs_halo_eq6_minus_piecewise_m": round(float(hd.max()), 3) if hd.size else 0.0,
            "mean_belief_piecewise_OOF": round(float(br.mean()), 4) if br.size else "",
            "mean_belief_piecewise_IFU": round(float(bw.mean()), 4) if bw.size else "",
            "share_post_tau_belief_below_0.5_pct": round(100.0 * agg["below05"] / max(1, agg["n_post"]), 2)}


def main():
    t0 = time.time()
    logf = (C.TDIR / "s33.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    TL = C.build_timelines(log=log)
    pdp = C.pd_params(TL, "dense"); PDg = C.pd_global(TL, "dense")
    cfg = dict(C.BASE_CFG)
    sim0 = C.simulate(TL, C.channel_T(TL, 0.0, 1.0, 1), cfg, pdp, PDg, alphas=(0.05,))
    masks1, bursts1 = C.channel_T(TL, 0.15, C.TB_L5, C.N_MC, keep_bursts=True)
    sim1 = C.simulate(TL, masks1, cfg, pdp, PDg, alphas=(0.05,))
    rows = [discrepancy(sim0, TL, LAM0, "lossless"), discrepancy(sim1, TL, LAM0, "p=0.15, T_B=1.03 s (50 CRN)")]
    with (C.TABLES / "t_twin2_belief_eq5_vs_piecewise.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        log(r)
    sens = []
    for key in ("LIVE", "OOF", "IFU"):
        for fac in (0.5, 1.0, 2.0):
            if fac == 1.0 and key != "LIVE":
                continue
            lam = dict(LAM0); lam[key] = LAM0[key] * fac
            r = discrepancy(sim1, TL, lam, f"p=0.15, T_B=1.03 s; lam_{key} x{fac:g}")
            r["varied"] = "base" if fac == 1.0 else f"lam_{key} x{fac:g}"
            sens.append(r)
    with (C.TABLES / "t_twin2_belief_lambda_sens.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens[0])); w.writeheader(); w.writerows(sens)
    # ---------------- timeline selection (rule in the docstring)
    sel = None
    for r in range(C.N_MC):
        for fi, (f, f0, tl) in enumerate(zip(sim1, sim0, TL)):
            S = f["S"]["EpiR1"][r]; A = f["A1"][r].astype(float); A0 = f0["A1"][0].astype(float); t = tl["t"]
            inF = f["Vref"] & (f["Dref"] <= C.D_NEAR)
            for j, pid in enumerate(tl["pids"]):
                ev_a = np.where(inF[:, j] & (S[:, j] == C.WARN) & (A[:, j] > C.TAU_REF) & (A0[:, j] <= C.TAU_REF))[0]
                k = np.arange(1, len(t))
                ok = (A[k, j] > C.TAU_REF) & (A[k - 1, j] > C.TAU_REF) & (A[k, j] > A[k - 1, j])
                sw = ((S[k, j] == C.RET) & (S[k - 1, j] == C.WARN)) | ((S[k, j] == C.WARN) & (S[k - 1, j] == C.RET))
                ev_b = k[ok & sw]
                for ka in ev_a:
                    near = [kb for kb in ev_b if abs(t[kb] - t[ka]) <= 40.0]
                    if near:
                        kb = min(near, key=lambda x: t[x])
                        sel = dict(r=r, fi=fi, fid=tl["fid"], j=j, pid=pid, ka=int(ka), kb=int(kb)); break
                if sel:
                    break
            if sel:
                break
        if sel:
            break
    log("selected timeline:", sel)
    if sel:
        fig_timeline(sel, sim1, sim0, TL, bursts1)
    meta = {"script": "s33_twin2_belief.py", "lambda_base": LAM0, "kappa": KAPPA, "r_max": RMAX, "v_ifu": V_IFU,
            "seed_p015_TB103": C.channel_seed(0.15, C.TB_L5), "selected": sel, "versions": C.env_versions(),
            "runtime_s": round(time.time() - t0, 1)}
    (C.TABLES / "t_twin2_meta_belief.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    logf.close()


def fig_timeline(sel, sim1, sim0, TL, bursts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    r, fi, j = sel["r"], sel["fi"], sel["j"]
    f, f0, tl = sim1[fi], sim0[fi], TL[fi]
    t = tl["t"]
    ta, tb = t[sel["ka"]], t[sel["kb"]]
    w0, w1 = min(ta, tb) - 6.0, max(ta, tb) + 6.0
    k = (t >= w0) & (t <= w1)
    A = f["A1"][r:r + 1].astype(float); r95 = last_r95({"A1": f["A1"][r:r + 1]}, tl, 1)
    S1 = f["S"]["EpiR1"][r:r + 1]; SPD = f["S"]["EpiPD"][r][:, j]
    b5 = belief_eq5(A, S1, LAM0)[0][:, j]; bp, hp = belief_piecewise(A, S1, LAM0, r95)
    bp = bp[0][:, j]; hp = hp[0][:, j]; h6 = halo_eq6(A, S1, r95)[0][:, j]
    S = S1[0][:, j]
    inF = (f["Vref"] & (f["Dref"] <= C.D_NEAR))[:, j]
    gen = tl["feeds"]["dense"][:, j]
    deliv = gen & (A[0][:, j] <= 1e-6)
    VGj = f["VG"][r][:, j]
    rows_csv = []
    for kk in np.where(k)[0]:
        rows_csv.append({"t_s": round(float(t[kk]), 3), "in_true_fov": int(inF[kk]), "ground_fov": int(VGj[kk]), "detection_generated": int(gen[kk]),
                         "detection_delivered": int(deliv[kk]), "age_s": round(float(A[0][kk, j]), 3), "state_contract": int(S[kk]),
                         "state_epistemic_pd": int(SPD[kk]), "belief_eq5": round(float(b5[kk]), 4), "belief_piecewise": round(float(bp[kk]), 4),
                         "halo_eq6_m": round(float(h6[kk]), 3), "halo_piecewise_m": round(float(hp[kk]), 3)})
    with (C.TDIR / "twin2_timeline_selected.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows_csv[0])); wr.writeheader(); wr.writerows(rows_csv)
    COL = {C.LIVE: "#1baf7a", C.RET: "#2a78d6", C.WARN: "#eb6834", C.PEND: "#6250d6", C.ABSENT: "#ffffff", C.DROP: "#000000"}
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.2, 1.6, 1.4]})
    ax = axs[0]
    for (b0, b1) in bursts[r][tl["fid"]]:
        if b1 >= w0 and b0 <= w1:
            ax.axvspan(max(b0, w0), min(b1, w1), color="#d9d9d9", lw=0)
    ax.broken_barh([(x, C.DT * 1.02) for x in t[k & inF]], (1.6, 0.8), facecolors="#52514e")
    ax.broken_barh([(x, C.DT * 1.02) for x in t[k & VGj]], (0.6, 0.8), facecolors="#a8a7a0")
    ax.scatter(t[k & deliv], np.full((k & deliv).sum(), -0.1), marker="o", s=10, color="#1baf7a", zorder=3, label="detection delivered")
    ax.scatter(t[k & gen & ~deliv], np.full((k & gen & ~deliv).sum(), -0.1), marker="x", s=14, color="#e34948", zorder=3, label="detection produced, datagram lost")
    ax.set_yticks([2.0, 1.0, -0.1]); ax.set_yticklabels(["support in true FoV", "in ground FoV (last pose)", "detector"])
    ax.set_ylim(-0.6, 2.6)
    from matplotlib.patches import Patch as _P
    hh, ll = ax.get_legend_handles_labels()
    ax.legend(hh + [_P(color="#d9d9d9")], ll + ["link in Bad state"], loc="upper right", fontsize=5.8, ncol=3, frameon=False,
              bbox_to_anchor=(1.0, 1.32))
    ax.set_title(f"{tl['fid']}, support {sel['pid']}, rollout {r}", fontsize=7, loc="left")
    ax = axs[1]
    for y, st in ((1.0, S), (0.0, SPD)):
        for code in (C.LIVE, C.RET, C.WARN, C.PEND):
            m = k & (st == code)
            ax.broken_barh([(x, C.DT * 1.02) for x in t[m]], (y - 0.35, 0.7), facecolors=COL[code], linewidth=0)
    ax.set_yticks([1.0, 0.0]); ax.set_yticklabels(["contract R=1", "Epistemic-PD"]); ax.set_ylim(-0.6, 1.6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL[c], label=l) for c, l in ((C.LIVE, "LIVE_CONFIRMED"), (C.RET, "OUT_OF_FOV_RETAINED"),
                                                                   (C.WARN, "IN_FRUSTUM_UNCONFIRMED"), (C.PEND, "in FoV, silence explained (EPD)"))],
              loc="upper right", ncol=4, fontsize=5.6, frameon=False, bbox_to_anchor=(1.0, 1.28))
    ax = axs[2]
    ax.plot(t[k], b5[k], color="#e34948", lw=1.0, ls="--", label="Eq. (5) as published")
    ax.plot(t[k], bp[k], color="#0b0b0b", lw=1.2, label=r"cumulative hazard $\exp(-\int\lambda(\sigma(s))ds)$")
    ax.set_ylabel("belief $b_i(t)$"); ax.set_ylim(0, 1.05); ax.legend(fontsize=6, frameon=False, loc="lower left")
    ax = axs[3]
    ax.plot(t[k], h6[k], color="#e34948", lw=1.0, ls="--", label="Eq. (6) as published")
    ax.plot(t[k], hp[k], color="#0b0b0b", lw=1.2, label=r"$\kappa R_{95}+\int v_{\mathrm{halo}}(\sigma(s))ds$")
    ax.set_ylabel("halo radius (m)"); ax.set_xlabel("flight time (s)"); ax.legend(fontsize=6, frameon=False, loc="upper left")
    for ax in axs:
        ax.axvline(ta, color="#eb6834", lw=0.6, ls=":"); ax.axvline(tb, color="#2a78d6", lw=0.6, ls=":")
    axs[0].set_xlim(w0, w1)
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(C.FIGS / f"fig_twin2_real_timeline.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
