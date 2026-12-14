# -*- coding: utf-8 -*-
"""S95 - agent V3 (REVC-09): tables and figure of the residual-loss sensitivity (Ccal + i.i.d. p_G), 500 kbps.

Inputs (read only): V3/<clip>/mc_<config>_500_pG<p_G>.jsonl (s91), V/<clip>/mc_<config>_500.jsonl (s22, Ccal rows:
the same burst realisation, seed s20.seed_of, for every mc).
Per replicate m (rollout m of every clip) the pooled statistic is formed as in s92 (EW = equal weight per clip,
PW = weighted by reference-positive instants). Paired contrasts per replicate:
  d_res  = X(config, Ccal + p_G) - X(config, Ccal)              (same bursts, residual loss added)
  d_prot = X(config, cond) - X(H.264, cond)                     (same bursts, protection vs plain H.264)
  dd     = d_prot(Ccal + p_G) - d_prot(Ccal)                    (does protection gain more with residual loss?)
Mean and 95 % t interval over the 50 replicates (channel variability only).
Metrics: frozen_pct, stale_new_pct (stale without cue), recall_fresh_pct (task), corrupt30_pct (displayed picture
PSNR-Y < 30 dB vs lossless decode), stale_int_pct (no intact picture displayed in the last 1 s), slice_loss_pct,
pkt_loss_realised, iid_loss_good (s91 diagnostic).
Outputs: tables/t_videoW_residual.csv (long), tables/t_videoW_residual.tex, figures/fig_videoW_residual.pdf/.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, HEAVY  # noqa: E402
from s90_residual_channel import CCAL_P, CCAL_TB, P_G_LIST  # noqa: E402
from s92_videoW_means import CFG_LAB, CFGS, CLIPS, INFO, T, fmt, load_video, npos_of, tci  # noqa: E402

FIG = EVID / "figures"
V3 = HEAVY / "V3"
MET = ["frozen_pct", "stale_new_pct", "recall_fresh_pct", "corrupt30_pct", "stale_int_pct", "slice_loss_pct", "pkt_loss_realised"]
COL = {"h264": "#0072B2", "h265": "#56B4E9", "h264ir": "#E69F00", "h264fec": "#CC79A7"}   # = s24 (Okabe-Ito)
MK = {"h264": "o", "h265": "s", "h264ir": "^", "h264fec": "D"}


def load_all():
    base = load_video(kbps_list=(500,))
    base = base[(base.p == CCAL_P) & (base.tb == CCAL_TB)].copy()
    base["p_good"] = 0.0
    parts = [base]
    for pg in P_G_LIST:
        R = load_video(base=V3, pattern="mc_{cfg}_{kbps}_pG" + f"{pg:.4f}" + ".jsonl", kbps_list=(500,))
        R = R[R.p_good == pg]
        parts.append(R)
    D = pd.concat(parts, ignore_index=True)
    return D, npos_of(base)


def rep_vec(D, cfg, pg, metric, clips, wt, npos):
    g = D[(D.config == cfg) & (D.p_good == pg) & D["clip"].isin(clips)]
    P = g.pivot_table(index="mc", columns="clip", values=metric, aggfunc="first").dropna()
    if P.shape[1] != len(clips):
        return None
    P = P[list(clips)]
    if wt == "EW":
        return P.mean(axis=1)
    w = np.array([npos[c] for c in clips], float)
    return pd.Series((P.values * w).sum(1) / w.sum(), index=P.index)


def main():
    D, npos = load_all()
    n = D.groupby(["p_good", "config", "clip"]).mc.nunique()
    print(n.unstack().to_string())
    pgs = (0.0,) + tuple(P_G_LIST)
    rows = []
    for clips_lab, clips in (("ALL4", CLIPS), ("A1B1", INFO)):
        for wt in ("EW", "PW"):
            for m in MET + ["iid_loss_good"]:
                vec = {(cfg, pg): rep_vec(D, cfg, pg, m, clips, wt, npos) for cfg in CFGS for pg in pgs}
                for cfg in CFGS:
                    for pg in pgs:
                        x = vec[(cfg, pg)]
                        if x is None:
                            continue
                        r = {"clips": clips_lab, "weight": wt, "metric": m, "stream": cfg, "p_good": pg, "n_rep": len(x)}
                        r["mean"], r["lo"], r["hi"] = tci(x.values)
                        if pg > 0 and vec[(cfg, 0.0)] is not None:
                            d = (x - vec[(cfg, 0.0)]).dropna()
                            r["d_res"], r["d_res_lo"], r["d_res_hi"] = tci(d.values)
                        if cfg != "h264" and vec[("h264", pg)] is not None:
                            dp = (x - vec[("h264", pg)]).dropna()
                            r["d_prot"], r["d_prot_lo"], r["d_prot_hi"] = tci(dp.values)
                            if pg > 0 and vec[(cfg, 0.0)] is not None and vec[("h264", 0.0)] is not None:
                                dp0 = (vec[(cfg, 0.0)] - vec[("h264", 0.0)])
                                dd = (dp - dp0).dropna()
                                r["dd"], r["dd_lo"], r["dd_hi"] = tci(dd.values)
                        rows.append(r)
    S = pd.DataFrame(rows)
    S.round(4).to_csv(T / "t_videoW_residual.csv", index=False)

    def get(cfg, pg, m, wt="EW", clips="ALL4", what="mean"):
        q = S[(S.stream == cfg) & (S.p_good == pg) & (S.metric == m) & (S.weight == wt) & (S.clips == clips)]
        if not len(q):
            return "--"
        r = q.iloc[0]
        if what == "mean":
            return fmt(r["mean"], r.lo, r.hi)
        if what not in r or pd.isna(r[what]):
            return "--"
        return f"{r[what]:+.1f} [{r[what + '_lo']:+.1f}, {r[what + '_hi']:+.1f}]"

    cols = [("frozen_pct", "EW", "Frozen"), ("stale_new_pct", "EW", "Stale w/o cue"), ("stale_int_pct", "EW", "No intact pic. $>1$~s"),
            ("corrupt30_pct", "EW", "PSNR-Y $<30$~dB"), ("recall_fresh_pct", "PW", "Task (PW)")]
    L = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{Residual loss in the good state (sensitivity, 500~kbps, four clips). Ccal bursts ($p=0.058$, $T_B=2.39$~s, the same "
         r"realisations as the headline runs) plus i.i.d.\ per-packet loss $p_G$ applied to every packet ($p_G=0.56\,\%$: aggregate LTE loss "
         r"reported by Chintareddy et al.; $p_G=2\,\%$). Shares in \% of instants (equal weight per clip); task pooled over reference-positive "
         r"instants (PW). Second line of each block: difference to plain H.264 under the same bursts, pp, paired per replicate. "
         r"Mean [95\,\% CI] over 50 replicates.}",
         r"\label{tab:video-residual}", r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
         r"$p_G$ & Stream & " + " & ".join(c[2] for c in cols) + r" \\", r"\midrule"]
    for pg in pgs:
        lab = "0 (Ccal)" if pg == 0 else f"{100 * pg:.2f}\\,\\%"
        for cfg in CFGS:
            L.append(f"{lab} & {CFG_LAB[cfg]} & " + " & ".join(get(cfg, pg, m, wt) for m, wt, _ in cols) + r" \\")
            if cfg != "h264":
                L.append(r" & \quad $\Delta$ vs H.264 & " + " & ".join(get(cfg, pg, m, wt, what="d_prot") for m, wt, _ in cols) + r" \\")
            lab = ""
        if pg != pgs[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (T / "t_videoW_residual.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # figure: small multiples, one metric per panel, x = p_G
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 5, figsize=(7.2, 2.1))
    xs = np.arange(len(pgs))
    for j, (m, wt, title) in enumerate(cols):
        for i, cfg in enumerate(CFGS):
            q = [S[(S.stream == cfg) & (S.p_good == pg) & (S.metric == m) & (S.weight == wt) & (S.clips == "ALL4")].iloc[0] for pg in pgs]
            mu = np.array([r["mean"] for r in q]); lo = np.array([r.lo for r in q]); hi = np.array([r.hi for r in q])
            ax[j].errorbar(xs + (i - 1.5) * 0.07, mu, yerr=[mu - lo, hi - mu], color=COL[cfg], marker=MK[cfg], ms=4, lw=1.2,
                           capsize=1.5, label=CFG_LAB[cfg])
        ax[j].set_title(title.replace("$", "").replace("~", " ").replace("<30", "< 30").replace(">1", "> 1"), fontsize=8)
        ax[j].set_xticks(xs); ax[j].set_xticklabels(["0", "0.56", "2"])
        ax[j].set_xlabel("$p_G$ (%)")
        ax[j].grid(axis="y", lw=0.3, color="#cccccc")
        ax[j].set_ylim(bottom=0)
    ax[0].set_ylabel("%")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_videoW_residual.{ext}", dpi=200, bbox_inches="tight")
    for pg in pgs:
        for cfg in CFGS:
            print(f"pG={pg} {cfg:8s}", " | ".join(f"{m}:{get(cfg, pg, m, wt)} dprot {get(cfg, pg, m, wt, what='d_prot')} dd {get(cfg, pg, m, wt, what='dd')} dres {get(cfg, pg, m, wt, what='d_res')}"
                                                  for m, wt, _ in cols + [("slice_loss_pct", "EW", ""), ("pkt_loss_realised", "EW", ""), ("iid_loss_good", "EW", "")]))


if __name__ == "__main__":
    main()
