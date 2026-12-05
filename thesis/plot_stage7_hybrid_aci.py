"""Publication-grade Okabe-Ito figures for Stage 7 (`stage7-hybrid-aci-v1`).

Reads exclusively from ``paper_orchestra_bundle/raw_materials/metrics_stage7_hybrid_aci.json``
and ``thesis/outputs/stage7_hybrid_aci/pool30_stage7_predictions.npz`` (zero hard-coded arrays).

Exports dual vector ``.pdf`` and 300 DPI ``.png`` into ``paper_orchestra_bundle/raw_materials/figures/``
and mirrors them into ``thesis/figures/`` (keeping ``manuscript/`` strictly untouched):
  1. ``stage7_3class_tcn_pause_risk_control.{pdf,png}``
  2. ``stage7_hybrid_switching_gated_vs_ungated.{pdf,png}``
  3. ``stage7_stabilized_mondrian_and_aci.{pdf,png}``

Execution:
  MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    /opt/homebrew/bin/python3.10 -m thesis.plot_stage7_hybrid_aci
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from thesis import io_utils as IO

OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#333333",
    "silver": "#888888",
}

METRICS_JSON = IO.BUNDLE_DIR / "metrics_stage7_hybrid_aci.json"
PRED_ARCH = IO.ROOT / "thesis" / "outputs" / "stage7_hybrid_aci" / "pool30_stage7_predictions.npz"
THESIS_FIG_DIR = IO.ROOT / "thesis" / "figures"


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 5.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig_pair(fig: plt.Figure, stem: str) -> list[str]:
    IO.BUNDLE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    THESIS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = IO.BUNDLE_FIG_DIR / f"{stem}.pdf"
    png_path = IO.BUNDLE_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    th_pdf = THESIS_FIG_DIR / f"{stem}.pdf"
    th_png = THESIS_FIG_DIR / f"{stem}.png"
    shutil.copy2(pdf_path, th_pdf)
    shutil.copy2(png_path, th_png)
    return [str(pdf_path), str(png_path), str(th_pdf), str(th_png)]


def plot_3class_tcn_pause_risk_control(master: dict[str, Any]) -> list[str]:
    """Generate `stage7_3class_tcn_pause_risk_control.{pdf,png}` (3-panel)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.8))
    fig.subplots_adjust(wspace=0.36)

    b7a = master["benchmark_7a_3class_tcn_pause_rc"]
    tq = b7a["tasks"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]
    tp = b7a["tasks"]["Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s"]["detectors"]
    tc = b7a["tasks"]["Direct_Bedside_Intervention_vs_Clinical_Quiet"]["detectors"]
    ps = b7a["pause_safety"]

    # Panel (a): 3-Task AUROC Ladder across Stage 5, 6 & 7 Detectors
    det_specs = [
        ("r_P_x_r_hf_product", r"Stage 5 $r_P \cdot r_{\mathrm{hf}}$"),
        ("M11a_LogReg_L2_LOPO", "M11a LogReg (12-feat)"),
        ("M11c_CausalSeq_TCN_RBM", r"M11c 2-Cls TCN ($\lambda=0$)"),
        ("M11c_ApneaSafe_TCN_RBM", "M11c ApneaSafe (inner)"),
        ("M11d_3ClassTCN_pRBM", r"M11d 3-Cls TCN $P(\mathrm{RBM})$"),
        ("M11d_3ClassTCN_PauseRC_Raw", "M11d PauseRC (fold-var Raw)"),
        ("M11d_3ClassTCN_PauseRC_CDF", "M11d PauseRC (fold-var CDF)"),
        ("M11d_3ClassTCN_PreRegRC", r"M11d PreRegRC ($\beta$=1,$\gamma$=1.5)"),
        ("Decoupled_U6b_M11d_PreRegRC", "Decoupled U6b+M11d PreReg"),
    ]
    y_pos = np.arange(len(det_specs), dtype=np.float64)
    bh = 0.25
    vq = [float(tq[k]["auroc"]) for k, _ in det_specs]
    vp = [float(tp[k]["auroc"]) for k, _ in det_specs]
    vc = [float(tc[k]["auroc"]) for k, _ in det_specs]

    ax1.barh(y_pos - bh, vq, height=bh, color=OKABE_ITO["blue"], edgecolor="white", lw=0.3, label="Active RBM vs. Quiet")
    ax1.barh(y_pos, vp, height=bh, color=OKABE_ITO["vermilion"], edgecolor="white", lw=0.3, label="Active RBM vs. Pause (>5s)")
    ax1.barh(y_pos + bh, vc, height=bh, color=OKABE_ITO["green"], edgecolor="white", lw=0.3, label="Bedside Care vs. Quiet")
    for yi, (aq, ap, ac) in enumerate(zip(vq, vp, vc)):
        ax1.text(aq + 0.006, yi - bh, f"{aq:.3f}", va="center", ha="left", fontsize=4.6, color=OKABE_ITO["blue"], fontweight="bold")
        ax1.text(ap + 0.006, yi, f"{ap:.3f}", va="center", ha="left", fontsize=4.6, color=OKABE_ITO["vermilion"], fontweight="bold")
        ax1.text(ac + 0.006, yi + bh, f"{ac:.3f}", va="center", ha="left", fontsize=4.6, color=OKABE_ITO["green"], fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in det_specs], fontsize=5.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.42, 1.01)
    ax1.set_ylim(len(det_specs) - 0.35, -0.60)
    ax1.set_xlabel("Strict LOPO AUROC (20,333 In-Overlap Windows)")
    ax1.set_title("(a) 3-Class TCN & Pause Risk Control AUROC", pad=50)
    ax1.grid(True, axis="x", alpha=0.22, lw=0.5)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=5.0)

    # Panel (b): Post-Hoc (beta, gamma) Pause-Safety Pareto Frontier (AUROC vs Pooled RR@80%)
    surf = b7a["pareto_surface"]
    gammas_u = sorted({float(r["gamma"]) for r in surf})
    g_cols = [OKABE_ITO["sky"], OKABE_ITO["blue"], OKABE_ITO["purple"], OKABE_ITO["vermilion"]]
    g_fmts = ["-o", "--s", ":^", "-.D"]

    all_rr = [float(r["rr80_pool"]) for r in surf]
    all_aq = [float(r["auroc_vs_quiet"]) for r in surf]
    raw_rr = float(ps["M11d_3ClassTCN_PauseRC_Raw"]["pause_rejection_ratio_80pct_pooled"])
    raw_aq = float(tq["M11d_3ClassTCN_PauseRC_Raw"]["auroc"])
    cdf_rr = float(ps["M11d_3ClassTCN_PauseRC_CDF"]["pause_rejection_ratio_80pct_pooled"])
    cdf_aq = float(tq["M11d_3ClassTCN_PauseRC_CDF"]["auroc"])
    pre_rr = float(ps["M11d_3ClassTCN_PreRegRC"]["pause_rejection_ratio_80pct_pooled"])
    pre_aq = float(tq["M11d_3ClassTCN_PreRegRC"]["auroc"])
    m11c_rr = float(ps["M11c_ApneaSafe_TCN_RBM"]["pause_rejection_ratio_80pct_pooled"])
    m11c_aq = float(tq["M11c_ApneaSafe_TCN_RBM"]["auroc"])

    x_lo = min(0.45, min(all_rr + [raw_rr, cdf_rr, pre_rr, m11c_rr]) - 0.08)
    x_hi = max(1.40, max(all_rr + [raw_rr, cdf_rr, pre_rr, m11c_rr]) + 0.10)
    ax2.axvspan(x_lo, 1.15, color="#E8F6F0", alpha=0.75, zorder=0, label=r"Pause-Safe ($\mathrm{RR}@80\% \leq 1.15\times$)")
    ax2.axvline(1.15, color=OKABE_ITO["green"], ls="--", lw=1.1, zorder=1)

    for idx_g, gv in enumerate(gammas_u):
        rows_g = sorted([r for r in surf if abs(float(r["gamma"]) - gv) < 1e-9], key=lambda r: float(r["beta"]))
        ax2.plot(
            [float(r["rr80_pool"]) for r in rows_g],
            [float(r["auroc_vs_quiet"]) for r in rows_g],
            g_fmts[idx_g % len(g_fmts)], color=g_cols[idx_g % len(g_cols)],
            lw=1.35, ms=3.8, alpha=0.90, label=rf"$\gamma={gv:g}$ ($\beta$ sweep)",
        )

    ax2.scatter([pre_rr], [pre_aq], s=110, marker="*", color=OKABE_ITO["orange"], edgecolors="#222222", lw=0.7, zorder=8, label=f"PreRegRC ({pre_rr:.2f}x)")
    ax2.scatter([raw_rr], [raw_aq], s=62, marker="X", color=OKABE_ITO["purple"], edgecolors="white", lw=0.5, zorder=7, label=f"PauseRC Raw ({raw_rr:.2f}x)")
    ax2.scatter([cdf_rr], [cdf_aq], s=62, marker="P", color=OKABE_ITO["vermilion"], edgecolors="white", lw=0.5, zorder=7, label=f"PauseRC CDF ({cdf_rr:.2f}x)")
    ax2.scatter([m11c_rr], [m11c_aq], s=55, marker="X", color=OKABE_ITO["gray"], edgecolors="white", lw=0.5, zorder=6, label=f"Stage 6 M11c ({m11c_rr:.2f}x)")

    y_lo = min(all_aq + [raw_aq, cdf_aq, pre_aq, m11c_aq]) - 0.025
    y_hi = max(all_aq + [raw_aq, cdf_aq, pre_aq, m11c_aq]) + 0.025
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_ylim(max(0.55, y_lo), min(0.95, y_hi))
    ax2.set_xlabel(r"Pooled Pause Rejection Ratio $\mathrm{RR}@80\%$ (Lower = Safer)")
    ax2.set_ylabel("Strict Outer-LOPO AUROC (Active RBM vs. Quiet)")
    ax2.set_title(r"(b) Pre-Registered vs. Fold-Varying $(\beta,\gamma)$ Pause RC", pad=50)
    ax2.grid(True, alpha=0.22, lw=0.5)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=4.5)

    # Panel (c): 3-Class Causal TCN Mean Posteriors Across Clinical Strata
    post = b7a["tcn3_stratum_posteriors"]
    st_specs = [
        ("Clean_MinMove_Valid", "Clean\nValid"),
        ("Quiet_Pause_gt5s_Valid", "Quiet\nPause>5s"),
        ("Heavy_RBM_Valid", "Heavy\nRBM"),
        ("Saturated_RBM", "Sat.\nRBM"),
        ("Annotated_Infant_Move", "Infant\nMove"),
        ("Direct_Bedside_Intervention", "Bedside\nCare"),
    ]
    xs = np.arange(len(st_specs), dtype=np.float64)
    p_cl = np.array([float(post[k]["mean_p_clean"]) for k, _ in st_specs])
    p_rb = np.array([float(post[k]["mean_p_rbm"]) for k, _ in st_specs])
    p_pa = np.array([float(post[k]["mean_p_pause"]) for k, _ in st_specs])

    bw = 0.56
    ax3.bar(xs, p_cl, width=bw, color=OKABE_ITO["green"], edgecolor="white", lw=0.4, label=r"$P(\mathrm{Clean})$")
    ax3.bar(xs, p_pa, bottom=p_cl, width=bw, color=OKABE_ITO["blue"], edgecolor="white", lw=0.4, label=r"$P(\mathrm{Quiet\text{-}Pause})$")
    ax3.bar(xs, p_rb, bottom=p_cl + p_pa, width=bw, color=OKABE_ITO["vermilion"], edgecolor="white", lw=0.4, label=r"$P(\mathrm{Active\text{-}RBM})$")

    for i in range(len(st_specs)):
        if p_cl[i] >= 0.12:
            ax3.text(xs[i], 0.5 * p_cl[i], f"{p_cl[i]:.2f}", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold")
        if p_pa[i] >= 0.12:
            ax3.text(xs[i], p_cl[i] + 0.5 * p_pa[i], f"{p_pa[i]:.2f}", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold")
        if p_rb[i] >= 0.12:
            ax3.text(xs[i], p_cl[i] + p_pa[i] + 0.5 * p_rb[i], f"{p_rb[i]:.2f}", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold")

    ax3.set_xticks(xs)
    ax3.set_xticklabels([lbl for _, lbl in st_specs], fontsize=5.8)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_ylabel("Mean OOF 3-Class Posterior Probability")
    ax3.set_title("(c) M11d 3-Class Stratum Separation", pad=50)
    ax3.grid(True, axis="y", alpha=0.22, lw=0.5)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=True, framealpha=0.95, fontsize=5.2)

    return _save_fig_pair(fig, "stage7_3class_tcn_pause_risk_control")


def plot_hybrid_switching_gated_vs_ungated(master: dict[str, Any]) -> list[str]:
    """Generate `stage7_hybrid_switching_gated_vs_ungated.{pdf,png}` (2-panel)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.65))
    fig.subplots_adjust(wspace=0.26)

    b7b = master["benchmark_7b_hybrid_switching_lopo"]
    st = b7b["strata"]
    sat_m = b7b["saturated_175_episodes"]["models"]
    ann_m = b7b["annotated_27_episodes"]["models"]

    specs = [
        ("M3_Fixed_HPSS_NLS", "M3\nR0"),
        ("M3b_Fixed_HPSS_FS8", "M3b\nFS8"),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6\nCoast14"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9\nUnif14"),
        ("M12a_SwitchingHMM_Unsup", "M12a\nSw-Uns"),
        ("M12b_SwitchingHMM_SemiSup", "M12b\nSw-Semi"),
        ("M12c_HybridTCN_Gated", "M12c\nGated"),
        ("M12c_HybridTCN_Ungated", "M12c\nUngated"),
    ]
    x = np.arange(len(specs), dtype=np.float64)
    w = 0.20

    y_all = [float(st["all_valid"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in specs]
    y_hvy = [float(st["heavy_rbm"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in specs]
    y_sat = [float(sat_m[k]["burst_excursion_rms_ep_mean_bpm"]) for k, _ in specs]
    y_ann = [float(ann_m[k]["burst_excursion_rms_ep_mean_bpm"]) for k, _ in specs]

    ax1.bar(x - 1.5 * w, y_all, width=w, color=OKABE_ITO["sky"], edgecolor="white", lw=0.4, label="All Valid 1 Hz (N=6,640)")
    ax1.bar(x - 0.5 * w, y_hvy, width=w, color=OKABE_ITO["blue"], edgecolor="white", lw=0.4, label="Heavy-RBM 1 Hz (N=1,343)")
    ax1.bar(x + 0.5 * w, y_sat, width=w, color=OKABE_ITO["purple"], edgecolor="white", lw=0.4, label="175 Sat. Burst Excursions")
    ax1.bar(x + 1.5 * w, y_ann, width=w, color=OKABE_ITO["vermilion"], edgecolor="white", lw=0.4, label="27 Ann. Clinical Episodes")

    for i in (1, 3, 5, 6, 7):
        ax1.text(x[i] - 1.5 * w, y_all[i] + 0.14, f"{y_all[i]:.2f}", ha="center", va="bottom", fontsize=5.0, rotation=90, color=OKABE_ITO["gray"], fontweight="bold")
        ax1.text(x[i] + 0.5 * w, y_sat[i] + 0.14, f"{y_sat[i]:.2f}", ha="center", va="bottom", fontsize=5.0, rotation=90, color=OKABE_ITO["purple"], fontweight="bold")

    ymax = max(y_all + y_hvy + y_sat + y_ann)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in specs], fontsize=6.0)
    ax1.set_ylim(0.0, ymax * 1.28)
    ax1.set_ylabel("Equal-Session / Episode-Mean RMSE (bpm)")
    ax1.set_title("(a) NICU LOPO & Unfiltered Burst Excursions (K=11, S=28)", pad=34)
    ax1.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=5.2)

    # Panel (b): Benchmark 7C 24.2 GHz Zero-Touch RF-Phase Transfer (D=16s, 294 traces) + Clean Tax Box
    b7c = master["benchmark_7c_phantom_transfer"]
    sars = [float(s) for s in b7c["sar_db_grid"]]
    grid = b7c["grid_summary"]
    clean = b7c["clean_phantom_zero_touch_rmse_bpm"]
    max_gt = float(b7c["max_clean_deadzone_gate_gt"])

    curve_specs = (
        ("M3b_Fixed_HPSS_FS8", "M3b FilterSafe-8 (8p)", OKABE_ITO["sky"], "--o", 1.45),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6 Joint Coast-FS14 (14p)", OKABE_ITO["purple"], ":s", 1.50),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9 Unified Two-Stage (14p)", OKABE_ITO["blue"], "-D", 1.70),
        ("M12b_SwitchingHMM_SemiSup", "M12b Switching HMM (30p)", OKABE_ITO["orange"], "-^", 1.75),
        ("M12c_HybridTCN_Gated", "M12c Hybrid Gated (32p)", OKABE_ITO["green"], "-*", 2.15),
        ("M12c_HybridTCN_Ungated", "M12c Hybrid Ungated (32p)", OKABE_ITO["vermilion"], "-.P", 1.75),
    )
    max_cy = 0.0
    for km, lbl, col, fmt, lw in curve_specs:
        ys = [float(grid[f"D16s__SAR{int(s):+d}dB"][km]["scenario_mean_rmse_all"]) for s in sars]
        max_cy = max(max_cy, max(ys))
        ax2.plot(sars, ys, fmt, color=col, lw=lw, ms=4.4, label=lbl)

    ax2.text(
        0.98, 0.97,
        f"Clean Phantom Zero-Touch (SAR=+inf):\n"
        f"M3b={clean['M3b_Fixed_HPSS_FS8']:.4f} | M6={clean['M6_Joint_DiffMSHPSS_Coasting_FS14']:.4f} | M9={clean['M9_Unified_FrameDoppler_Agile_DZCoast14']:.4f}\n"
        f"M12b={clean['M12b_SwitchingHMM_SemiSup']:.4f} | M12c-Gated={clean['M12c_HybridTCN_Gated']:.4f} (max g_t={max_gt:.1g})\n"
        f"M12c-Ungated={clean['M12c_HybridTCN_Ungated']:.4f} bpm",
        transform=ax2.transAxes, va="top", ha="right", fontsize=5.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0F9F6", ec=OKABE_ITO["green"], lw=0.65),
    )
    ax2.set_xlabel("Signal-to-Artifact Ratio SAR (dB) [D = 16 s Annotated RF-Phase Burst]")
    ax2.set_ylabel("Zero-Touch Scenario-Mean RMSE (bpm)")
    ax2.set_title("(b) 24.2 GHz Zero-Touch RF-Phase Transfer & Clean-Gate Ablation", pad=34)
    ax2.set_xlim(-21.5, 11.5)
    ax2.set_ylim(-0.04, max(1.85, max_cy * 1.32))
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=5.1)

    return _save_fig_pair(fig, "stage7_hybrid_switching_gated_vs_ungated")


def plot_stabilized_mondrian_and_aci(master: dict[str, Any]) -> list[str]:
    """Generate `stage7_stabilized_mondrian_and_aci.{pdf,png}` (3-panel)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.8))
    fig.subplots_adjust(wspace=0.32)

    b7d = master["benchmark_7d_conformal_and_aci"]
    sm_phys = b7d["stabilized_mondrian_conformal"]["physics_kinematic_gate"]["models"]
    aci_phys = b7d["shadow_mode_mondrian_aci"]["physics_kinematic_gate"]

    # Panel (a): 4-Family Stabilized Mondrian Conformal (C5_prod 80%, Active-RBM Unclipped vs Clipped Width)
    m_specs = [
        ("M3b_Fixed_HPSS_FS8", "M3b\nFS8"),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6\nCoast14"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9\nUnif14"),
        ("M12b_SwitchingHMM_SemiSup", "M12b\nSw-Semi"),
        ("M12c_HybridTCN_Gated", "M12c\nGated"),
    ]
    x = np.arange(len(m_specs), dtype=np.float64)
    w = 0.19
    fam_specs = (
        ("raw_sd", "Raw SD (Stage 6)", OKABE_ITO["vermilion"], -1.5 * w),
        ("constant_scale_c4", "Constant Scale C4", OKABE_ITO["orange"], -0.5 * w),
        ("additive_adaptive", r"Additive Adaptive ($s_0+\beta\sigma$, $\beta>0$)", OKABE_ITO["blue"], 0.5 * w),
        ("winsorized_sd", "Winsorized SD (LOOCV)", OKABE_ITO["green"], 1.5 * w),
    )
    ymax_a = 0.0
    for fkey, flbl, fcol, dx in fam_specs:
        wc = np.array([float(sm_phys[k][fkey]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_clipped_bpm"]) for k, _ in m_specs])
        wu = np.array([float(sm_phys[k][fkey]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_bpm"]) for k, _ in m_specs])
        ymax_a = max(ymax_a, float(np.max(wu)))
        ax1.bar(x + dx, wc, width=w, color=fcol, edgecolor="white", lw=0.4, label=flbl)
        ax1.bar(x + dx, np.maximum(0.0, wu - wc), bottom=wc, width=w, color=fcol, alpha=0.25, edgecolor=fcol, lw=0.6, hatch="///")
        for i in range(len(m_specs)):
            lbl_w = f"{wc[i]:.0f}\n({wu[i]:.0f})" if (wu[i] - wc[i] > 3.0) else f"{wc[i]:.0f}"
            ax1.text(x[i] + dx, wu[i] + 1.4, lbl_w, ha="center", va="bottom", fontsize=4.5, color=fcol, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in m_specs], fontsize=5.9)
    ax1.set_ylim(0.0, ymax_a * 1.30)
    ax1.set_ylabel("Mondrian RBM 80% C5_prod Width (bpm)\nSolid=[18,90] Clip | Hatch=Unclipped")
    ax1.set_title("(a) 4-Family Stabilized Mondrian Width", pad=50)
    ax1.grid(True, axis="y", alpha=0.22, lw=0.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h1.append(Patch(facecolor="#CCCCCC", alpha=0.45, edgecolor="#444444", hatch="///", label="Hatched: Unclipped tail"))
    l1.append("Hatched: Unclipped tail")
    ax1.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=4.8)

    # Panel (b): Shadow-Mode Delayed-Feedback ACI (delay 2s / 10s / 30s; M12c_HybridTCN_Gated)
    by_delay = b7d["shadow_mode_mondrian_aci"]["physics_kinematic_gate_by_delay"]
    delay_keys = ("delay_2s", "delay_10s", "delay_30s")
    delay_lbls = ("2 s (1 hop)", "10 s (monitor lag)", "30 s (non-overlap)")
    gx = np.arange(len(delay_keys), dtype=np.float64)
    m_aci_d = {dk: by_delay[dk]["models"]["M12c_HybridTCN_Gated"]["stabilized_2p5_0p5"]["0.02"] for dk in delay_keys}

    u_gap = [100.0 * float(m_aci_d[dk]["unstratified_aci"]["abs_cond_cov_gap"]) for dk in delay_keys]
    m_gap = [100.0 * float(m_aci_d[dk]["mondrian_aci"]["abs_cond_cov_gap"]) for dk in delay_keys]
    u_wc = [float(m_aci_d[dk]["unstratified_aci"]["overall"]["mean_width_clipped_bpm"]) for dk in delay_keys]
    m_wc = [float(m_aci_d[dk]["mondrian_aci"]["overall"]["mean_width_clipped_bpm"]) for dk in delay_keys]

    bw = 0.36
    ax2.bar(gx - 0.5 * bw, u_gap, width=bw, color=OKABE_ITO["vermilion"], edgecolor="white", lw=0.4, label="Unstratified ACI |Clean-RBM| Gap")
    ax2.bar(gx + 0.5 * bw, m_gap, width=bw, color=OKABE_ITO["blue"], edgecolor="white", lw=0.4, label="Mondrian ACI |Clean-RBM| Gap")
    for i in range(len(delay_keys)):
        ax2.text(gx[i] - 0.5 * bw, u_gap[i] + 0.12, f"{u_gap[i]:.2f}", ha="center", va="bottom", fontsize=5.6, color=OKABE_ITO["vermilion"], fontweight="bold")
        ax2.text(gx[i] + 0.5 * bw, m_gap[i] + 0.12, f"{m_gap[i]:.2f}", ha="center", va="bottom", fontsize=5.6, color=OKABE_ITO["blue"], fontweight="bold")

    ax2_r = ax2.twinx()
    lw1, = ax2_r.plot(gx, m_wc, "-D", color=OKABE_ITO["purple"], lw=1.5, ms=4.8, alpha=0.90, label="Mondrian Clipped Width (bpm)")
    lw2, = ax2_r.plot(gx, u_wc, "--o", color=OKABE_ITO["orange"], lw=1.3, ms=4.2, alpha=0.85, label="Unstratified Clipped Width (bpm)")
    ax2_r.set_ylabel("Clipped Mean Width (bpm)", color=OKABE_ITO["purple"], fontsize=6.9)
    ax2_r.tick_params(axis="y", colors=OKABE_ITO["purple"], labelsize=6.2)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.set_ylim(0.0, max(u_wc + m_wc) * 1.55)

    ax2.set_xticks(gx)
    ax2.set_xticklabels(delay_lbls, fontsize=6.2)
    ax2.set_ylim(0.0, max(u_gap + m_gap) * 1.42)
    ax2.set_xlabel("Shadow-Mode Reference Label Delay")
    ax2.set_ylabel("|Clean - Active-RBM| Coverage Gap (pp)")
    ax2.set_title(r"(b) Delayed-Feedback ACI Robustness (M12c, $\gamma$=0.02)", pad=50)
    ax2.grid(True, axis="y", alpha=0.22, lw=0.5)
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h2 + [lw1, lw2], l2 + ["Mondrian Width (bpm)", "Unstratified Width (bpm)"], loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=4.5)

    # Panel (c): Session 7.3 Causal Mondrian ACI Timeline (M12c_HybridTCN_Gated)
    with np.load(PRED_ARCH, allow_pickle=False) as zp:
        yh = zp["pred__M12c_HybridTCN_Gated__7.3"].astype(np.float64)
        rf = zp["ref_1hz__7.3"].astype(np.float64)
        vv = zp["valid_1hz__7.3"].astype(bool)
        rb = zp["mondrian_phys_regime__7.3"].astype(bool)
        a_tr = zp["aci73__M12c_HybridTCN_Gated__mondrian__alpha_trace"].astype(np.float64)
        rad = zp["aci73__M12c_HybridTCN_Gated__mondrian__radius_bpm"].astype(np.float64)

    t_c = 15.0 + 2.0 * np.arange(yh.size, dtype=np.float64)
    sl = t_c <= 420.0
    ts = t_c[sl]
    lo_b = np.clip(yh[sl] - rad[sl], 18.0, 90.0)
    hi_b = np.clip(yh[sl] + rad[sl], 18.0, 90.0)

    ax3.axvspan(98.0, 134.0, color="#FDEBD0", alpha=0.70, zorder=0, label="Unsettled (98-134s)")
    ax3.axvspan(170.0, 195.0, color="#FADBD8", alpha=0.75, zorder=0, label="O2-Sensor (170-195s)")
    ax3.fill_between(ts, lo_b, hi_b, color=OKABE_ITO["sky"], alpha=0.30, label="80% Mondrian ACI Tube")
    ax3.plot(ts, yh[sl], color=OKABE_ITO["blue"], lw=1.4, label="M12c Gated Estimate")
    rf_plot = np.where(vv[sl], rf[sl], np.nan)
    ax3.plot(ts, rf_plot, color=OKABE_ITO["gray"], lw=1.1, ls="--", label="1 Hz Reference (Valid)")

    ax3_r = ax3.twinx()
    rb_sl = rb[sl]
    la_cl, = ax3_r.plot(ts[~rb_sl], a_tr[sl][~rb_sl], ".", color=OKABE_ITO["green"], ms=2.2, alpha=0.80, label=r"$\alpha_{\mathrm{clean},t}$")
    la_rb, = ax3_r.plot(ts[rb_sl], a_tr[sl][rb_sl], ".", color=OKABE_ITO["vermilion"], ms=2.5, alpha=0.85, label=r"$\alpha_{\mathrm{rbm},t}$")
    ax3_r.set_ylabel(r"Online $\alpha_t$ (Shadow Mode)", color=OKABE_ITO["vermilion"], fontsize=6.9)
    ax3_r.tick_params(axis="y", colors=OKABE_ITO["vermilion"], labelsize=6.2)
    ax3_r.set_ylim(0.0, 0.55)
    ax3_r.spines["top"].set_visible(False)

    ax3.set_xlim(15.0, 415.0)
    ax3.set_ylim(16.0, 92.0)
    ax3.set_xlabel("Session 7.3 Elapsed Time (s)")
    ax3.set_ylabel("Breathing Rate & ACI Interval (bpm)")
    ax3.set_title("(c) Session 7.3 Shadow-Mode Mondrian ACI", pad=50)
    ax3.grid(True, alpha=0.22, lw=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    ax3.legend(
        h3 + [la_cl, la_rb], l3 + [r"$\alpha_{\mathrm{clean},t}$", r"$\alpha_{\mathrm{rbm},t}$"],
        loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=4.6,
    )

    return _save_fig_pair(fig, "stage7_stabilized_mondrian_and_aci")


def main() -> None:
    _configure_matplotlib()
    master = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    f1 = plot_3class_tcn_pause_risk_control(master)
    f2 = plot_hybrid_switching_gated_vs_ungated(master)
    f3 = plot_stabilized_mondrian_and_aci(master)
    print(f"[PLOT-7] Exported 3 Stage 7 figures ({len(f1 + f2 + f3)} files): {f1 + f2 + f3}")


if __name__ == "__main__":
    main()
