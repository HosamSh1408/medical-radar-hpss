"""Publication-grade Okabe-Ito figures for Stage 6 (`stage6-ai-rbm-v2`: Physics-Guided AI & Switching HMM).

Reads exclusively from ``paper_orchestra_bundle/raw_materials/metrics_stage6_ai_rbm.json``
and ``thesis/outputs/stage6_ai_rbm/pool30_stage6_predictions.npz`` (zero hard-coded arrays).

Exports dual vector ``.pdf`` and 300 DPI ``.png`` into ``paper_orchestra_bundle/raw_materials/figures/``
and mirrors them into ``thesis/figures/`` (keeping ``manuscript/`` strictly untouched):
  1. ``stage6_neural_vs_physics_rbm_masking.{pdf,png}``
  2. ``stage6_supervised_rbm_detectors_and_switching.{pdf,png}``
  3. ``stage6_mondrian_conformal_rbm_bridge.{pdf,png}``

Execution:
  MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    /opt/homebrew/bin/python3.10 -m thesis.plot_stage6_ai_rbm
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

METRICS_JSON = IO.BUNDLE_DIR / "metrics_stage6_ai_rbm.json"
PRED_ARCH = IO.ROOT / "thesis" / "outputs" / "stage6_ai_rbm" / "pool30_stage6_predictions.npz"
THESIS_FIG_DIR = IO.ROOT / "thesis" / "figures"


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 5.8,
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


def plot_neural_vs_physics_masking(master: dict[str, Any]) -> list[str]:
    """Generate `stage6_neural_vs_physics_rbm_masking.{pdf,png}`."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    fig.subplots_adjust(wspace=0.26)

    b6a = master["benchmark_6a_ai_vs_physics_lopo"]
    st = b6a["strata"]
    ca = b6a["clinical_annotation_strata"]
    specs = [
        ("M3_Fixed_HPSS_NLS", "M3\nR0"),
        ("M3b_Fixed_HPSS_FS8", "M3b\nFS8"),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6\nCoast14"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9\nUnif14"),
        ("M10a_NeuralSpecMask_2DCNN_LOPO", "M10a\nCNN"),
        ("M10a_NeuralSpecMask_FS8", "M10a\n+FS8"),
        ("M10b_PhysAug_NeuralMask_2DCNN", "M10b\nPhysAug"),
        ("M10b_PhysAug_NeuralMask_FS8", "M10b\n+FS8"),
        ("M12a_SwitchingHMM_Unsup", "M12a\nSw-Uns"),
        ("M12b_SwitchingHMM_SemiSup", "M12b\nSw-Semi"),
    ]
    x = np.arange(len(specs), dtype=np.float64)
    w = 0.20

    y_all = [float(st["all_valid"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in specs]
    y_hvy = [float(st["heavy_rbm"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in specs]
    y_inf = [float(ca["Infant_Movement"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in specs]
    y_qui = [float(ca["Clinical_Quiet"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in specs]

    ax1.bar(x - 1.5 * w, y_qui, width=w, color=OKABE_ITO["green"], edgecolor="white", lw=0.4, label="Clinical Quiet")
    ax1.bar(x - 0.5 * w, y_all, width=w, color=OKABE_ITO["sky"], edgecolor="white", lw=0.4, label="All Valid (N=6,640)")
    ax1.bar(x + 0.5 * w, y_hvy, width=w, color=OKABE_ITO["blue"], edgecolor="white", lw=0.4, label="Heavy-RBM (N=1,343)")
    ax1.bar(x + 1.5 * w, y_inf, width=w, color=OKABE_ITO["vermilion"], edgecolor="white", lw=0.4, label="Annotated Infant Move")

    for i in (1, 3, 5, 7, 9):
        ax1.text(
            x[i] - 0.5 * w, y_all[i] + 0.16, f"{y_all[i]:.2f}",
            ha="center", va="bottom", fontsize=5.2, rotation=90,
            color=OKABE_ITO["gray"], fontweight="bold",
        )

    ymax_a = max(y_all + y_hvy + y_inf + y_qui)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in specs], fontsize=6.0)
    ax1.set_ylim(0.0, ymax_a * 1.28)
    ax1.set_ylabel("Equal-Session RMSE vs. 1 Hz Trend (bpm)")
    ax1.set_title("(a) AI vs. Physics NICU LOPO Rate Tracking (K=11, S=28)")
    ax1.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=5.6)

    # Panel (b): Benchmark 6C 24.2 GHz Gleichauf Phantom Transfer (D=16s, 294 traces)
    b6c = master["benchmark_6c_phantom_transfer"]
    sars = [float(s) for s in b6c["sar_db_grid"]]
    grid = b6c["grid_summary"]
    clean = b6c["clean_phantom_zero_touch_rmse_bpm"]

    curve_specs = (
        ("M3_Fixed_HPSS_NLS", "M3 Fixed HPSS", OKABE_ITO["orange"], "--^", 1.35),
        ("M3b_Fixed_HPSS_FS8", "M3b FilterSafe-8", OKABE_ITO["sky"], "-o", 1.50),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6 Joint Coast-FS14", OKABE_ITO["purple"], ":s", 1.55),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9 Unified Two-Stage", OKABE_ITO["blue"], "-D", 1.75),
        ("M10b_PhysAug_NeuralMask_FS8", "M10b PhysAug 2D-CNN+FS8", OKABE_ITO["vermilion"], "-P", 1.85),
        ("M12b_SwitchingHMM_SemiSup", "M12b Switching HMM (30p)", OKABE_ITO["green"], "-*", 2.05),
    )
    max_curve_y = 0.0
    for km, lbl, col, fmt, lw in curve_specs:
        ys = [float(grid[f"D16s__SAR{int(s):+d}dB"][km]["scenario_mean_rmse_all"]) for s in sars]
        max_curve_y = max(max_curve_y, max(ys))
        ax2.plot(sars, ys, fmt, color=col, lw=lw, ms=4.2, label=lbl)

    ax2.text(
        0.98, 0.97,
        f"Clean Phantom (SAR=+inf):\n"
        f"M6={clean['M6_Joint_DiffMSHPSS_Coasting_FS14']:.3f} | "
        f"M10a={clean['M10a_NeuralSpecMask_2DCNN_LOPO']:.3f} | "
        f"M10b+FS8={clean['M10b_PhysAug_NeuralMask_FS8']:.3f}\n"
        f"M12a={clean['M12a_SwitchingHMM_Unsup']:.3f} | "
        f"M12b={clean['M12b_SwitchingHMM_SemiSup']:.3f} bpm",
        transform=ax2.transAxes, va="top", ha="right", fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0F9F6", ec=OKABE_ITO["green"], lw=0.6),
    )
    ax2.set_xlabel("Signal-to-Artifact Ratio SAR (dB) [D = 16 s Annotated RF-Phase Burst]")
    ax2.set_ylabel("Zero-Touch Scenario-Mean RMSE (bpm)")
    ax2.set_title("(b) 24.2 GHz Zero-Touch RF-Phase Transfer (294 Traces)")
    ax2.set_xlim(-21.5, 11.5)
    ax2.set_ylim(-0.05, max(2.45, max_curve_y * 1.18))
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.78), frameon=True, framealpha=0.95, fontsize=5.5)

    return _save_fig_pair(fig, "stage6_neural_vs_physics_rbm_masking")


def plot_supervised_detectors_and_switching(master: dict[str, Any]) -> list[str]:
    """Generate `stage6_supervised_rbm_detectors_and_switching.{pdf,png}` (3-panel layout with M11c Pareto)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.7))
    fig.subplots_adjust(wspace=0.38)

    b6b = master["benchmark_6b_supervised_detectors"]
    t_q = b6b["tasks"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]
    t_p = b6b["tasks"]["Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s"]["detectors"]
    t_c = b6b["tasks"]["Direct_Bedside_Intervention_vs_Clinical_Quiet"]["detectors"]

    det_specs = [
        ("r_P_x_r_hf_product", r"Stage 5 $r_P \cdot r_{\mathrm{hf}}$"),
        ("a_rel_log_abs", r"$|a_{\mathrm{rel,log}}|$ (unsigned)"),
        ("a_rel_log_signed", r"$a_{\mathrm{rel,log}}$ (signed)"),
        ("M11a_LogReg_L2_LOPO", "M11a LogReg (inner-C)"),
        ("M11b_HistGBT_LOPO", "M11b HistGBT (12-feat)"),
        ("M11c_CausalSeq_TCN_RBM", r"M11c TCN ($\lambda_p=0$)"),
        ("M11c_ApneaSafe_TCN_RBM", "M11c ApneaSafe (inner)"),
        ("M12b_SwitchingHMM_SemiSup_pRBM", r"M12b Switch $P(\mathrm{RBM})$"),
    ]
    y_pos = np.arange(len(det_specs), dtype=np.float64)
    bh = 0.25
    vq = [float(t_q[k]["auroc"]) for k, _ in det_specs]
    vp = [float(t_p[k]["auroc"]) for k, _ in det_specs]
    vc = [float(t_c[k]["auroc"]) for k, _ in det_specs]

    ax1.barh(y_pos - bh, vq, height=bh, color=OKABE_ITO["blue"], edgecolor="white", lw=0.3, label="Active RBM vs. Quiet")
    ax1.barh(y_pos, vp, height=bh, color=OKABE_ITO["vermilion"], edgecolor="white", lw=0.3, label="Active RBM vs. Pause (>5s)")
    ax1.barh(y_pos + bh, vc, height=bh, color=OKABE_ITO["green"], edgecolor="white", lw=0.3, label="Bedside Care vs. Quiet")

    for yi, (aq, ap, ac) in enumerate(zip(vq, vp, vc)):
        ax1.text(aq + 0.006, yi - bh, f"{aq:.3f}", va="center", ha="left", fontsize=4.8, color=OKABE_ITO["blue"], fontweight="bold")
        ax1.text(ap + 0.006, yi, f"{ap:.3f}", va="center", ha="left", fontsize=4.8, color=OKABE_ITO["vermilion"], fontweight="bold")
        ax1.text(ac + 0.006, yi + bh, f"{ac:.3f}", va="center", ha="left", fontsize=4.8, color=OKABE_ITO["green"], fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in det_specs], fontsize=6.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.42, 1.00)
    ax1.set_ylim(len(det_specs) - 0.35, -0.60)
    ax1.set_xlabel("Strict LOPO AUROC (20,333 In-Overlap Windows)")
    ax1.set_title("(a) Signed $a_{\\mathrm{rel,log}}$ & Supervised Ablations", pad=46)
    ax1.grid(True, axis="x", alpha=0.22, lw=0.5)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=5.1)

    # Panel (b): Honest M11c AUROC vs. RR@80% Pareto Frontier
    pareto = b6b["apnea_safe_pareto_curve"]
    tri_safe = b6b["three_state_pause_safety"]["M11c_ApneaSafe_TCN_RBM"]
    lams = [float(r["lambda_pause"]) for r in pareto]
    rr_pool = [float(r["pause_rejection_ratio_80pct_pooled"]) for r in pareto]
    rr_sess = [float(r["pause_rejection_ratio_80pct_within_sess"]) for r in pareto]
    auc_q = [float(r["auroc_vs_quiet"]) for r in pareto]
    auc_p = [float(r["auroc_vs_pause_gt5s"]) for r in pareto]

    x_lo = min(0.85, min(rr_pool + rr_sess) - 0.08)
    x_hi = max(1.30, max(rr_pool + rr_sess) + 0.12)
    ax2.axvspan(x_lo, 1.15, color="#E8F6F0", alpha=0.75, zorder=0, label=r"Pause-Safe ($\mathrm{RR}@80\% \leq 1.15\times$)")
    ax2.axvline(1.15, color=OKABE_ITO["green"], ls="--", lw=1.1, zorder=1)

    ax2.plot(rr_pool, auc_q, "-o", color=OKABE_ITO["blue"], lw=1.7, ms=5.0, label="vs. Quiet (Pooled RR)")
    ax2.plot(rr_pool, auc_p, "--s", color=OKABE_ITO["vermilion"], lw=1.5, ms=4.5, label="vs. Pause>5s (Pooled RR)")
    ax2.plot(rr_sess, auc_q, ":^", color=OKABE_ITO["purple"], lw=1.3, ms=4.2, label="vs. Quiet (Within-Sess RR)")

    # Inner-LOPO selected M11c_ApneaSafe operating point
    sel_rr = float(tri_safe["pause_rejection_ratio_80pct_pooled"])
    sel_aq = float(t_q["M11c_ApneaSafe_TCN_RBM"]["auroc"])
    ax2.scatter(
        [sel_rr], [sel_aq], s=95, marker="*", color=OKABE_ITO["orange"],
        edgecolors="#222222", linewidths=0.7, zorder=6,
        label=f"Inner-LOPO Selected (RR={sel_rr:.2f}x)",
    )

    # Non-overlapping lambda labels staggered cleanly away from curve points and orange star
    offsets = [(5, 6), (5, -11), (5, 6), (-22, 6), (-32, -13)]
    for idx_l, (xp, yp, lv) in enumerate(zip(rr_pool, auc_q, lams)):
        dx, dy = offsets[idx_l % len(offsets)]
        ax2.annotate(
            rf"$\lambda={int(lv)}$",
            xy=(xp, yp), xytext=(dx, dy), textcoords="offset points",
            fontsize=5.4, color=OKABE_ITO["gray"], fontweight="bold",
        )

    y_lo_p = min(auc_q + auc_p + [sel_aq]) - 0.040
    y_hi_p = max(auc_q + auc_p + [sel_aq]) + 0.042
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_ylim(max(0.50, y_lo_p), min(1.00, y_hi_p))
    ax2.set_xlabel(r"Pause Rejection Ratio $\mathrm{RR}@80\%$ (Lower = Safer)")
    ax2.set_ylabel("Strict Outer-LOPO AUROC")
    ax2.set_title(r"(b) M11c Pause-Safety Pareto Sweep ($\lambda_p$)", pad=46)
    ax2.grid(True, alpha=0.22, lw=0.5)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=4.8)

    # Panel (c): Session 7.3 Switching HMM 3-Mode Causal Regime Posteriors
    with np.load(PRED_ARCH, allow_pickle=False) as zp:
        p_clean = zp["m12b_p_clean__7.3"].astype(np.float64)
        p_rbm = zp["m12b_p_rbm__7.3"].astype(np.float64)
        p_pause = zp["m12b_p_pause__7.3"].astype(np.float64)
        a_rel = zp["a_rel_log__7.3"].astype(np.float64)

    t_c = 15.0 + 2.0 * np.arange(p_clean.size, dtype=np.float64)
    sl = t_c <= 400.0
    t_sl = t_c[sl]

    ax3.axvspan(98.0, 134.0, color="#FDEBD0", alpha=0.75, zorder=0, label="Unsettled (98-134s)")
    ax3.axvspan(170.0, 195.0, color="#FADBD8", alpha=0.80, zorder=0, label="O2-Sensor (170-195s)")
    l1, = ax3.plot(t_sl, p_rbm[sl], color=OKABE_ITO["vermilion"], lw=1.65, label=r"$P(\mathrm{Active\text{-}RBM})$")
    l2, = ax3.plot(t_sl, p_pause[sl], color=OKABE_ITO["blue"], lw=1.35, ls="--", label=r"$P(\mathrm{Quiet\text{-}Pause})$")
    l3, = ax3.plot(t_sl, p_clean[sl], color=OKABE_ITO["green"], lw=1.15, alpha=0.85, label=r"$P(\mathrm{Clean})$")
    ax3_r = ax3.twinx()
    l4, = ax3_r.plot(t_sl, a_rel[sl], color=OKABE_ITO["purple"], lw=1.0, ls=":", alpha=0.85, label=r"$a_{\mathrm{rel,log}}$")
    ax3_r.set_ylabel(r"Signed 5-min $a_{\mathrm{rel,log}}$", color=OKABE_ITO["purple"], fontsize=7.0)
    ax3_r.tick_params(axis="y", colors=OKABE_ITO["purple"], labelsize=6.2)
    ax3_r.spines["top"].set_visible(False)

    ax3.set_xlim(15.0, 395.0)
    ax3.set_ylim(-0.04, 1.08)
    ax3.set_xlabel("Session 7.3 Elapsed Time (s)")
    ax3.set_ylabel("Causal Switching HMM Posterior")
    ax3.set_title("(c) M12b 3-Mode Posteriors (Session 7.3)", pad=46)
    ax3.grid(True, alpha=0.22, lw=0.5)
    h_a, lb_a = ax3.get_legend_handles_labels()
    ax3.legend(
        h_a + [l4], lb_a + [r"$a_{\mathrm{rel,log}}$"],
        loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3,
        frameon=True, framealpha=0.95, fontsize=4.8,
    )

    return _save_fig_pair(fig, "stage6_supervised_rbm_detectors_and_switching")


def plot_mondrian_conformal_bridge(master: dict[str, Any]) -> list[str]:
    """Generate `stage6_mondrian_conformal_rbm_bridge.{pdf,png}` with zero-param gate + clipped/unclipped widths."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.55))
    fig.subplots_adjust(wspace=0.26)

    b6d_root = master["benchmark_6d_mondrian_conformal"]
    b6d = b6d_root["mondrian_physics_kinematic_gate"]["models"]
    m_specs = [
        ("M3b_Fixed_HPSS_FS8", "M3b\nFS8"),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6\nCoast14"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9\nUnif14"),
        ("M10b_PhysAug_NeuralMask_FS8", "M10b\n+FS8"),
        ("M12b_SwitchingHMM_SemiSup", "M12b\nSw-Semi"),
    ]
    x = np.arange(len(m_specs), dtype=np.float64)
    w = 0.20

    u_cl_c = [100.0 * float(b6d[k]["C5_prod_80pct"]["unstratified"]["clean_stratum"]["coverage_pooled"]) for k, _ in m_specs]
    u_rb_c = [100.0 * float(b6d[k]["C5_prod_80pct"]["unstratified"]["active_rbm_stratum"]["coverage_pooled"]) for k, _ in m_specs]
    m_cl_c = [100.0 * float(b6d[k]["C5_prod_80pct"]["mondrian"]["clean_stratum"]["coverage_pooled"]) for k, _ in m_specs]
    m_rb_c = [100.0 * float(b6d[k]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["coverage_pooled"]) for k, _ in m_specs]

    ax1.bar(x - 1.5 * w, u_cl_c, width=w, color=OKABE_ITO["sky"], edgecolor="white", lw=0.4, label="Pooled C5_prod (Clean)")
    ax1.bar(x - 0.5 * w, u_rb_c, width=w, color=OKABE_ITO["vermilion"], edgecolor="white", lw=0.4, label="Pooled C5_prod (Active-RBM)")
    ax1.bar(x + 0.5 * w, m_cl_c, width=w, color=OKABE_ITO["green"], edgecolor="white", lw=0.4, label="Mondrian C5_prod (Clean)")
    ax1.bar(x + 1.5 * w, m_rb_c, width=w, color=OKABE_ITO["blue"], edgecolor="white", lw=0.4, label="Mondrian C5_prod (Active-RBM)")
    ax1.axhline(80.0, color="#222222", ls="--", lw=1.0, label="80% Target Coverage")

    for i in range(len(m_specs)):
        ax1.text(x[i] - 0.5 * w, u_rb_c[i] + 0.9, f"{u_rb_c[i]:.1f}%", ha="center", va="bottom", fontsize=5.1, rotation=90, color=OKABE_ITO["vermilion"], fontweight="bold")
        ax1.text(x[i] + 1.5 * w, m_rb_c[i] + 0.9, f"{m_rb_c[i]:.1f}%", ha="center", va="bottom", fontsize=5.1, rotation=90, color=OKABE_ITO["blue"], fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in m_specs], fontsize=6.4)
    ax1.set_ylim(50.0, 114.0)
    ax1.set_ylabel("Empirical Regime-Conditional Coverage (%)")
    ax1.set_title("(a) 80% C5_prod Coverage: Pooled vs. 0-Param Mondrian", pad=38)
    ax1.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=True, framealpha=0.95, fontsize=5.0)

    # Panel (b): Both [18, 90]-clipped (solid) and unclipped (hatched cap) Mondrian widths
    u_cl_wc = [float(b6d[k]["C5_prod_80pct"]["unstratified"]["clean_stratum"]["mean_width_clipped_bpm"]) for k, _ in m_specs]
    u_cl_wu = [float(b6d[k]["C5_prod_80pct"]["unstratified"]["clean_stratum"]["mean_width_bpm"]) for k, _ in m_specs]
    u_rb_wc = [float(b6d[k]["C5_prod_80pct"]["unstratified"]["active_rbm_stratum"]["mean_width_clipped_bpm"]) for k, _ in m_specs]
    u_rb_wu = [float(b6d[k]["C5_prod_80pct"]["unstratified"]["active_rbm_stratum"]["mean_width_bpm"]) for k, _ in m_specs]
    m_cl_wc = [float(b6d[k]["C5_prod_80pct"]["mondrian"]["clean_stratum"]["mean_width_clipped_bpm"]) for k, _ in m_specs]
    m_cl_wu = [float(b6d[k]["C5_prod_80pct"]["mondrian"]["clean_stratum"]["mean_width_bpm"]) for k, _ in m_specs]
    m_rb_wc = [float(b6d[k]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_clipped_bpm"]) for k, _ in m_specs]
    m_rb_wu = [float(b6d[k]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_bpm"]) for k, _ in m_specs]

    def _bar_clip_and_unclip(xpos: np.ndarray, wc: list[float], wu: list[float], col: str, lbl: str) -> None:
        wc_a = np.asarray(wc, dtype=np.float64)
        wu_a = np.asarray(wu, dtype=np.float64)
        ax2.bar(xpos, wc_a, width=w, color=col, edgecolor="white", lw=0.4, label=lbl)
        excess = np.maximum(0.0, wu_a - wc_a)
        ax2.bar(
            xpos, excess, bottom=wc_a, width=w,
            color=col, alpha=0.28, edgecolor=col, lw=0.7, hatch="///",
        )

    _bar_clip_and_unclip(x - 1.5 * w, u_cl_wc, u_cl_wu, OKABE_ITO["sky"], "Pooled Clean [18,90]")
    _bar_clip_and_unclip(x - 0.5 * w, u_rb_wc, u_rb_wu, OKABE_ITO["vermilion"], "Pooled RBM [18,90]")
    _bar_clip_and_unclip(x + 0.5 * w, m_cl_wc, m_cl_wu, OKABE_ITO["green"], "Mondrian Clean [18,90]")
    _bar_clip_and_unclip(x + 1.5 * w, m_rb_wc, m_rb_wu, OKABE_ITO["blue"], "Mondrian RBM [18,90]")

    ymax_w = max(u_cl_wu + u_rb_wu + m_cl_wu + m_rb_wu)
    for i in range(len(m_specs)):
        ax2.text(
            x[i] + 0.5 * w, m_cl_wu[i] + 0.015 * ymax_w,
            f"{m_cl_wc[i]:.1f} ({m_cl_wu[i]:.1f})",
            ha="center", va="bottom", fontsize=4.8, rotation=90, color=OKABE_ITO["green"], fontweight="bold",
        )
        ax2.text(
            x[i] + 1.5 * w, m_rb_wu[i] + 0.015 * ymax_w,
            f"{m_rb_wc[i]:.1f} ({m_rb_wu[i]:.1f})",
            ha="center", va="bottom", fontsize=4.8, rotation=90, color=OKABE_ITO["blue"], fontweight="bold",
        )

    m3b_macro_un = float(b6d["M3b_Fixed_HPSS_FS8"]["C5_unsplit_80pct"]["unstratified"]["patient_mean_width_bpm"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in m_specs], fontsize=6.4)
    ax2.set_ylim(0.0, ymax_w * 1.42)
    ax2.set_ylabel("Mean 80% Conformal Width (bpm): Solid=[18,90] Clip, Hatch=Unclipped")
    ax2.set_title("(b) Adaptive Widths: Clipped [18,90] & Unclipped (bpm)", pad=38)
    ax2.grid(True, axis="y", alpha=0.22, lw=0.6)
    handles, labels = ax2.get_legend_handles_labels()
    handles.append(Patch(facecolor="#CCCCCC", alpha=0.45, edgecolor="#444444", hatch="///", label="Hatched: Unclipped excess"))
    labels.append("Hatched: Unclipped excess")
    ax2.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=True, framealpha=0.95, fontsize=4.9)
    ax2.text(
        0.02, 0.97,
        f"Gate: (r_p*r_hf>=0.015)|(a_rel>=0.35) | M3b C5_unsplit macro={m3b_macro_un:.2f} bpm",
        transform=ax2.transAxes, va="top", ha="left", fontsize=5.1,
        bbox=dict(boxstyle="round,pad=0.24", fc="#F5F7FA", ec="#666666", lw=0.5),
    )

    return _save_fig_pair(fig, "stage6_mondrian_conformal_rbm_bridge")


def main() -> None:
    _configure_matplotlib()
    master = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    f1 = plot_neural_vs_physics_masking(master)
    f2 = plot_supervised_detectors_and_switching(master)
    f3 = plot_mondrian_conformal_bridge(master)
    print(f"[PLOT-6] Exported 3 Stage 6 figures ({len(f1 + f2 + f3)} files): {f1 + f2 + f3}")


if __name__ == "__main__":
    main()
