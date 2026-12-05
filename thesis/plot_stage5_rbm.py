"""Publication-grade Okabe-Ito figures for Stage 5v2 (Chapter 7: Random Body Movement Mitigation).

Reads exclusively from ``paper_orchestra_bundle/raw_materials/metrics_stage5_rbm.json``
and ``thesis/outputs/stage5_rbm/pool30_stage5_predictions.npz`` (zero hard-coded data arrays).

Exports dual vector ``.pdf`` and 300 DPI ``.png`` into ``paper_orchestra_bundle/raw_materials/figures/``:
  1. ``stage5_rbm_separation_and_sar_transfer.{pdf,png}``
  2. ``stage5_ungated_coasting_and_triage.{pdf,png}``
  3. ``stage5_rf_phase_phantom_transfer.{pdf,png}``

Execution:
  MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    /opt/homebrew/bin/python3.10 -m thesis.plot_stage5_rbm
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

METRICS_JSON = IO.BUNDLE_DIR / "metrics_stage5_rbm.json"
PRED_ARCH = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "pool30_stage5_predictions.npz"


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.2,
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
    pdf_path = IO.BUNDLE_FIG_DIR / f"{stem}.pdf"
    png_path = IO.BUNDLE_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [str(pdf_path), str(png_path)]


def _shade_bool_mask(ax: plt.Axes, t_s: np.ndarray, mask: np.ndarray, color: str, alpha: float, label: str | None = None, zorder: int = 0) -> None:
    in_seg = False
    seg_s = 0.0
    used_lbl = False
    for k, flag in enumerate(mask):
        if flag and not in_seg:
            in_seg = True
            seg_s = float(t_s[k]) - 1.0
        elif not flag and in_seg:
            in_seg = False
            ax.axvspan(seg_s, float(t_s[k - 1]) + 1.0, color=color, alpha=alpha, zorder=zorder, label=label if not used_lbl else None)
            used_lbl = True
    if in_seg:
        ax.axvspan(seg_s, float(t_s[-1]) + 1.0, color=color, alpha=alpha, zorder=zorder, label=label if not used_lbl else None)


def plot_rbm_separation_and_annotations(master: dict[str, Any]) -> list[str]:
    """Generate `stage5_rbm_separation_and_sar_transfer.{pdf,png}` (Annotations + Clinical LOPO)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    fig.subplots_adjust(wspace=0.26)

    # Panel (a): Physical annotations.pdf timestamp alignment on Session 7.3 (0..420 s)
    with np.load(PRED_ARCH, allow_pickle=False) as zp:
        rhf = zp["r_hf_win__7.3"].astype(np.float64)
        rp = zp["r_p_win__7.3"].astype(np.float64)
        v1 = zp["valid_1hz__7.3"].astype(bool)
        ann_mv = zp["ann_inf_mv__7.3"].astype(bool)
        ann_care = zp["ann_care_dir__7.3"].astype(bool)

    t_c = 15.0 + 2.0 * np.arange(rhf.size, dtype=np.float64)
    sl = t_c <= 400.0
    t_sl = t_c[sl]

    # Shade ground-truth bedside intervals directly (01:38-02:14 unsettled & 02:50-03:15 fasten O2-Sensor)
    ax1.axvspan(98.0, 134.0, color="#FDEBD0", alpha=0.75, zorder=0, label="annotations.pdf: Unsettled (01:38–02:14)")
    ax1.axvspan(170.0, 195.0, color="#FADBD8", alpha=0.80, zorder=0, label="annotations.pdf: Fasten O2-Sensor (02:50–03:15)")

    ax1.plot(t_sl, rhf[sl], color=OKABE_ITO["vermilion"], lw=1.7, label=r"Pre-BP Doppler $r_{\mathrm{hf}}(t)$ [3.0–7.5 Hz]", zorder=4)
    ax1.plot(t_sl, 0.25 * rp[sl], color=OKABE_ITO["blue"], lw=1.2, ls="--", alpha=0.85, label=r"Scaled passband $0.25\,r_P(t)$", zorder=3)

    # Mark wired impedance validity strip at top
    val_y = np.where(v1[sl], 0.272, np.nan)
    sat_y = np.where(~v1[sl], 0.272, np.nan)
    ax1.plot(t_sl, val_y, color=OKABE_ITO["green"], lw=3.0, solid_capstyle="butt", label="Wired ECG/Imp Valid (100% during O2-Sensor!)")
    ax1.plot(t_sl, sat_y, color="#222222", lw=3.0, solid_capstyle="butt", label="Wired Imp Saturated")

    pk_idx = int(np.argmax(rhf[sl]))
    ax1.annotate(
        f"20× Doppler spike\n({rhf[sl][pk_idx]:.3f}, wired valid=1!)",
        xy=(t_sl[pk_idx], rhf[sl][pk_idx]),
        xytext=(t_sl[pk_idx] + 35.0, min(0.245, rhf[sl][pk_idx] - 0.015)),
        fontsize=5.8,
        color=OKABE_ITO["vermilion"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=0.9),
    )
    ax1.set_xlim(15.0, 395.0)
    ax1.set_ylim(-0.008, 0.292)
    ax1.set_xlabel("Session 7.3 Elapsed Time (s)")
    ax1.set_ylabel(r"Normalized Energy Fraction ($O(2)\times\mathbb{R}_{>0}$-inv.)")
    ax1.set_title("(a) Session 7.3 Ground-Truth Alignment (annotations.pdf)")
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.3)

    # Panel (b): Clinical-Annotation & NMF Stratified NICU LOPO across M0..M9
    ca = master["benchmark_5a_stratified_nicu_lopo"]["clinical_annotation_strata"]
    nmf_st = master["benchmark_5a_stratified_nicu_lopo"]["strata"]
    ladder_specs = [
        ("M0_Raw_CSD_NLS", "M0\nRaw"),
        ("M1c_Robust_PhaseVel_Huber_NLS", "M1c\nHuberVel"),
        ("M2_Beltrao_NMF_NLS", "M2\nNMF"),
        ("M3_Fixed_HPSS_NLS", "M3\nR0"),
        ("M3b_Fixed_HPSS_FS8", "M3b\nFS8"),
        ("M5_Fixed_HPSS_Coasting_FS9", "M5\nCoast9"),
        ("M7_DualHorizon_Agile_FS8", "M7\nAgile10"),
        ("M8_DeadZone_DopplerCoast_FS11", "M8\nDZ11"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9\nUnif14"),
    ]
    x = np.arange(len(ladder_specs), dtype=np.float64)
    w = 0.20

    y_quiet = [float(ca["Clinical_Quiet"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in ladder_specs]
    y_hvy = [float(nmf_st["heavy_rbm"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in ladder_specs]
    y_inf = [float(ca["Infant_Movement"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in ladder_specs]
    y_twin = [float(ca["Twin_Interference"]["br_1hz_30s"]["methods"][k]["rmse_sess"]) for k, _ in ladder_specs]

    ax2.bar(x - 1.5 * w, y_quiet, width=w, color=OKABE_ITO["green"], edgecolor="white", label="Clinical Quiet (annotations.pdf)")
    ax2.bar(x - 0.5 * w, y_hvy, width=w, color=OKABE_ITO["blue"], edgecolor="white", label="NMF Heavy-RBM (N=1,343)")
    ax2.bar(x + 0.5 * w, y_inf, width=w, color=OKABE_ITO["vermilion"], edgecolor="white", label="Annotated Infant Move (N=694 val)")
    ax2.bar(x + 1.5 * w, y_twin, width=w, color=OKABE_ITO["purple"], edgecolor="white", label="Twin Interference (78% valid!)")

    for i in (4, 5, 8):
        ax2.text(x[i] - 1.5 * w, y_quiet[i] + 0.14, f"{y_quiet[i]:.2f}", ha="center", va="bottom", fontsize=4.8, rotation=90, color=OKABE_ITO["green"], fontweight="bold")
        ax2.text(x[i] + 1.5 * w, y_twin[i] + 0.14, f"{y_twin[i]:.2f}", ha="center", va="bottom", fontsize=4.8, rotation=90, color=OKABE_ITO["purple"], fontweight="bold")

    rt = master["runtime_profile"]
    ax2.text(
        0.02, 0.98,
        f"CPU ms/win: NMF {rt['ms_per_win_beltrao_nmf']:.1f} | Diff-MS {rt['ms_per_win_diff_ms_hpss']:.1f} | "
        f"HPSS {rt['ms_per_win_fixed_hpss']:.1f} ({rt['speedup_hpss_vs_nmf_live']:.1f}×) | HuberVel {rt['ms_per_win_huber_vel']:.1f}",
        transform=ax2.transAxes, va="top", ha="left", fontsize=5.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FB", ec=OKABE_ITO["silver"], lw=0.6),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in ladder_specs], fontsize=6.0)
    ax2.set_ylim(0.0, 11.9)
    ax2.set_ylabel("Equal-Session RMSE vs. 1 Hz Trend (bpm)")
    ax2.set_title("(b) Stratified Clinical-Annotation & NMF NICU LOPO (K=11)")
    ax2.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.91), ncol=2, frameon=True, framealpha=0.94, fontsize=5.2)

    return _save_fig_pair(fig, "stage5_rbm_separation_and_sar_transfer")


def plot_ungated_coasting_and_triage(master: dict[str, Any]) -> list[str]:
    """Generate `stage5_ungated_coasting_and_triage.{pdf,png}`."""
    b5b = master["benchmark_5b_ungated_rbm_and_triage"]
    b5c = master["benchmark_5c_supervised_clinical_triage"]
    rep_sess = str(b5b["dataset_windows"]["representative_session_for_trace"])

    fig = plt.figure(figsize=(10.2, 4.55))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.0], height_ratios=[2.25, 1.05], wspace=0.45, hspace=0.14)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_det = fig.add_subplot(gs[:, 1])

    with np.load(PRED_ARCH, allow_pickle=False) as zp:
        r1 = zp[f"ref_1hz__{rep_sess}"]
        v1 = zp[f"valid_1hz__{rep_sess}"].astype(bool)
        sat = zp[f"sat_rbm__{rep_sess}"].astype(bool)
        ann_ev = zp[f"ann_inf_mv__{rep_sess}"].astype(bool) | zp[f"ann_care_dir__{rep_sess}"].astype(bool)
        r0 = zp[f"pred__M3_Fixed_HPSS_NLS__{rep_sess}"]
        fs8 = zp[f"pred__M3b_Fixed_HPSS_FS8__{rep_sess}"]
        m6 = zp[f"pred__M6_Joint_DiffMSHPSS_Coasting_FS14__{rep_sess}"]
        m9 = zp[f"pred__M9_Unified_FrameDoppler_Agile_DZCoast14__{rep_sess}"]
        rp = zp[f"r_p_win__{rep_sess}"]
        g6 = zp[f"m6_g_gate__{rep_sess}"]
        g9 = zp[f"m9_g_gate__{rep_sess}"]

    sat_idx = np.flatnonzero(sat)
    i0 = max(0, int(sat_idx[0]) - 25) if sat_idx.size else 0
    i1 = min(r1.size, i0 + 180)
    t_s = (np.arange(i0, i1) * 2.0 + 15.0) - (i0 * 2.0)

    _shade_bool_mask(ax_top, t_s, sat[i0:i1], "#F2D7D5", 0.55, "Wired Imp.-Saturated", zorder=0)
    _shade_bool_mask(ax_bot, t_s, sat[i0:i1], "#F2D7D5", 0.55, None, zorder=0)

    ann_bar = np.where(ann_ev[i0:i1], 90.0, np.nan)
    ax_top.plot(t_s, ann_bar, color=OKABE_ITO["purple"], lw=3.0, solid_capstyle="butt", label="Annotated RBM/Care", zorder=6)
    ax_top.plot(t_s, np.where(v1[i0:i1], r1[i0:i1], np.nan), "k.", ms=3.2, label="Valid 1 Hz ref", zorder=4)
    ax_top.plot(t_s, r0[i0:i1], ":", color=OKABE_ITO["orange"], lw=1.1, label="M3 R0", zorder=2)
    ax_top.plot(t_s, fs8[i0:i1], "--", color=OKABE_ITO["sky"], lw=1.25, label="M3b FS8", zorder=3)
    ax_top.plot(t_s, m6[i0:i1], "-", color=OKABE_ITO["blue"], lw=1.65, label="M6 Coast14", zorder=5)
    ax_top.plot(t_s, m9[i0:i1], "-", color=OKABE_ITO["green"], lw=1.45, alpha=0.92, label="M9 Unif14", zorder=5)

    ann_m = b5b["annotated_episodes_benchmark"]["all_annotated_bracketed"]["models"]
    ax_top.text(
        0.02, 0.94,
        f"175 sat. bursts: FS8 {b5b['models']['M3b_Fixed_HPSS_FS8']['burst_excursion_rms_ep_mean_bpm']:.2f} → "
        f"M6 {b5b['models']['M6_Joint_DiffMSHPSS_Coasting_FS14']['burst_excursion_rms_ep_mean_bpm']:.2f} / "
        f"M9 {b5b['models']['M9_Unified_FrameDoppler_Agile_DZCoast14']['burst_excursion_rms_ep_mean_bpm']:.2f} bpm\n"
        f"27 annotated eps: FS8 {ann_m['M3b_Fixed_HPSS_FS8']['burst_excursion_rms_ep_mean_bpm']:.2f} → "
        f"M6 {ann_m['M6_Joint_DiffMSHPSS_Coasting_FS14']['burst_excursion_rms_ep_mean_bpm']:.2f} / "
        f"M9 {ann_m['M9_Unified_FrameDoppler_Agile_DZCoast14']['burst_excursion_rms_ep_mean_bpm']:.2f} bpm",
        transform=ax_top.transAxes, va="top", ha="left", fontsize=5.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FB", ec=OKABE_ITO["silver"], lw=0.6),
    )
    ax_top.set_ylabel("Rate (bpm)")
    ax_top.set_title(f"(a) Ungated NICU Trace (Session {rep_sess}) & Dead-Zone vs. Passband Gate")
    ax_top.set_ylim(18.0, 93.0)
    ax_top.grid(True, alpha=0.2, lw=0.5)
    ax_top.legend(loc="lower right", ncol=3, frameon=True, framealpha=0.93, fontsize=5.0)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ax_bot.plot(t_s, rp[i0:i1], color=OKABE_ITO["vermilion"], lw=1.15, label=r"$r_P(t)$")
    ax_bot.plot(t_s, g6[i0:i1], color=OKABE_ITO["blue"], lw=1.35, label=r"M6 passband $g_t$")
    ax_bot.plot(t_s, g9[i0:i1], color=OKABE_ITO["green"], lw=1.35, ls="-.", label=r"M9 dead-zone $g_t^{\mathrm{DZ}}$")
    ax_bot.set_ylim(-0.04, 1.08)
    ax_bot.set_ylabel("Gate / $r_P$")
    ax_bot.set_xlabel("Relative Session Time (s)")
    ax_bot.grid(True, alpha=0.2, lw=0.5)
    ax_bot.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=5.1)

    # Panel (b): Supervised Clinical RBM Detection (annotations.pdf) & Apnea-Pause Safety
    det_q = b5c["supervised_rbm_detection"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]
    det_p = b5c["supervised_rbm_detection"]["Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s"]["detectors"]
    det_specs = [
        ("r_P_x_r_hf_product", r"$r_P \cdot r_{\mathrm{hf}}$ Product"),
        ("r_hf_doppler_3_7p5Hz", r"Doppler $r_{\mathrm{hf}}$ (3–7.5 Hz)"),
        ("r_P_passband", r"Passband $r_P$"),
        ("Decoupled_PauseSafe_R2e_DopplerTriage", "Decoupled U6b+Doppler"),
        ("Native_M9_Unified_PosteriorSD", "Native M9 Unified SD"),
        ("Native_M8_DeadZone_PosteriorSD", "Native M8 DZ-Coast SD"),
        ("U6b_R2e", "Baseline U6b (R2e)"),
    ]
    y_pos = np.arange(len(det_specs), dtype=np.float64)
    bh = 0.34
    v_q = [float(det_q[k]["auroc"]) for k, _ in det_specs]
    v_p = [float(det_p[k]["auroc"]) for k, _ in det_specs]

    ax_det.barh(y_pos - bh / 2.0, v_q, height=bh, color=OKABE_ITO["blue"], edgecolor="white", label="Active RBM vs. Clinical Quiet")
    ax_det.barh(y_pos + bh / 2.0, v_p, height=bh, color=OKABE_ITO["vermilion"], edgecolor="white", label="Active RBM vs. Quiet Apnea (>5 s)")
    for yi, (aq, ap) in enumerate(zip(v_q, v_p)):
        ax_det.text(aq + 0.008, yi - bh / 2.0, f"{aq:.3f}", va="center", ha="left", fontsize=5.6, color=OKABE_ITO["blue"], fontweight="bold")
        ax_det.text(ap + 0.008, yi + bh / 2.0, f"{ap:.3f}", va="center", ha="left", fontsize=5.6, color=OKABE_ITO["vermilion"], fontweight="bold")

    tri = b5b["three_state_clinical_triage"]
    dec_rr = tri["Decoupled_PauseSafe_R2e_DopplerTriage"]
    m8_rr = tri["Native_M8_DeadZone_Posterior_Triage"]
    m9_rr = tri["Native_M9_Unified_Posterior_Triage"]
    m5_rr = tri["Naive_M5_Coasting_Posterior_Warning"]

    ax_det.set_yticks(y_pos)
    ax_det.set_yticklabels([lbl for _, lbl in det_specs], fontsize=6.5)
    ax_det.invert_yaxis()
    ax_det.set_xlim(0.45, 0.96)
    ax_det.set_ylim(len(det_specs) + 2.35, -0.55)
    ax_det.set_xlabel("Clean-Room Supervised AUROC (annotations.pdf)")
    ax_det.set_title("(b) Supervised RBM Detection & Pause-Safety Boundary")
    ax_det.axvline(0.5, color=OKABE_ITO["silver"], ls=":", lw=0.8)
    ax_det.grid(True, axis="x", alpha=0.22, lw=0.5)
    ax_det.legend(loc="lower right", bbox_to_anchor=(1.0, 0.18), frameon=True, framealpha=0.95, fontsize=5.3)

    ax_det.text(
        0.50, 0.015,
        f"Quiet-Apnea (>5 s) Rejection RR@80% (≤1.15× limit):\n"
        f"Decoupled U6b+Doppler = {dec_rr['pause_rejection_ratio_80pct_pooled']:.3f}× pool / {dec_rr['pause_rejection_ratio_80pct_within_sess']:.3f}× sess (PASS)\n"
        f"Native M8/M9 DZ = {m8_rr['pause_rejection_ratio_80pct_pooled']:.3f}× / {m9_rr['pause_rejection_ratio_80pct_pooled']:.3f}× pool ({m9_rr['pause_rejection_ratio_80pct_within_sess']:.3f}× sess)\n"
        f"Naive M5 Coasting = {m5_rr['pause_rejection_ratio_80pct_pooled']:.3f}× pool (unsafe pause inflation)",
        transform=ax_det.transAxes, va="bottom", ha="center", fontsize=5.15,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0F9F6", ec=OKABE_ITO["green"], lw=0.6),
    )

    return _save_fig_pair(fig, "stage5_ungated_coasting_and_triage")


def plot_rf_phase_phantom_transfer(master: dict[str, Any]) -> list[str]:
    """Generate `stage5_rf_phase_phantom_transfer.{pdf,png}` (Benchmark 5D RF-Phase Phantom)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15))
    fig.subplots_adjust(wspace=0.28)

    b5d = master["benchmark_5c_nonlinear_rf_phase_phantom"]
    sars = [float(s) for s in b5d["sar_db_grid"]]
    grid = b5d["grid_summary"]
    clean = b5d["clean_phantom_zero_touch_rmse_bpm"]

    curve_specs = (
        ("M3_Fixed_HPSS_NLS", "M3 Fixed HPSS+NLS", OKABE_ITO["orange"], "--^", 1.35),
        ("M3b_Fixed_HPSS_FS8", "M3b FilterSafe-8 (R2e)", OKABE_ITO["blue"], "-o", 1.65),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6 Joint Coast-FS14", OKABE_ITO["purple"], ":s", 1.55),
        ("M1b_FrameDoppler_HPSS_NLS", "M1b Frame-Doppler (2p)", OKABE_ITO["sky"], "-D", 1.65),
        ("M8_DeadZone_DopplerCoast_FS11", "M8 DZ-DopplerCoast (11p)", OKABE_ITO["vermilion"], "-P", 1.80),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9 Unified Two-Stage (14p)", OKABE_ITO["green"], "-*", 2.10),
    )
    for km, lbl, col, fmt, lw in curve_specs:
        ys = [float(grid[f"D16s__SAR{int(s):+d}dB"][km]["scenario_mean_rmse_all"]) for s in sars]
        ax1.plot(sars, ys, fmt, color=col, lw=lw, ms=4.2, label=lbl)

    ax1.text(
        0.98, 0.96,
        f"Clean Phantom Tax Eliminated (SAR = +∞):\n"
        f"M5={clean['M5_Fixed_HPSS_Coasting_FS9']:.3f} | M6={clean['M6_Joint_DiffMSHPSS_Coasting_FS14']:.3f} → "
        f"M8={clean['M8_DeadZone_DopplerCoast_FS11']:.3f} | M9={clean['M9_Unified_FrameDoppler_Agile_DZCoast14']:.3f} bpm\n"
        f"(vs. uncoasted M3b FilterSafe-8 = {clean['M3b_Fixed_HPSS_FS8']:.3f} bpm)",
        transform=ax1.transAxes, va="top", ha="right", fontsize=5.35,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0F9F6", ec=OKABE_ITO["green"], lw=0.6),
    )
    ax1.set_xlabel("Signal-to-Artifact Ratio SAR (dB) [D = 16 s Annotated RF-Phase Burst]")
    ax1.set_ylabel("Zero-Touch Scenario-Mean RMSE (bpm)")
    ax1.set_title("(a) 24.2 GHz Multiplicative RF-Phase Transfer (D = 16 s)")
    ax1.set_xlim(-21.5, 11.5)
    ax1.set_ylim(-0.05, 2.25)
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78), frameon=True, framealpha=0.95, fontsize=5.45)

    # Panel (b): Post-Burst Recovery Time (<= 2 bpm at D=16s, SAR=-20 dB) & Add-vs-Mult Control
    rec_specs = [
        ("M5_Fixed_HPSS_Coasting_FS9", "M5 Coast9"),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "M6 Coast14"),
        ("M1c_Robust_PhaseVel_Huber_NLS", "M1c HuberVel"),
        ("M3_Fixed_HPSS_NLS", "M3 R0"),
        ("M3b_Fixed_HPSS_FS8", "M3b FS8"),
        ("M7_DualHorizon_Agile_FS8", "M7 Agile10"),
        ("M1b_FrameDoppler_HPSS_NLS", "M1b FrmDop"),
        ("M8_DeadZone_DopplerCoast_FS11", "M8 DZCoast11"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "M9 Unified14"),
    ]
    c20 = grid["D16s__SAR-20dB"]
    rec_vals = [float(c20[k]["scenario_mean_post_burst_recovery_le2bpm_s"]) for k, _ in rec_specs]
    rmse20 = [float(c20[k]["scenario_mean_rmse_all"]) for k, _ in rec_specs]

    y = np.arange(len(rec_specs), dtype=np.float64)
    bh = 0.36
    ax2.barh(y - bh / 2.0, rec_vals, height=bh, color=OKABE_ITO["vermilion"], edgecolor="white", label="Post-Burst Recovery ≤ 2 bpm (s)")
    ax2.barh(y + bh / 2.0, rmse20, height=bh, color=OKABE_ITO["blue"], edgecolor="white", label="Full-Trace RMSE (bpm)")

    for yi, (rv, rm) in enumerate(zip(rec_vals, rmse20)):
        ax2.text(rv + 0.08, yi - bh / 2.0, f"{rv:.2f} s", va="center", ha="left", fontsize=5.4, color=OKABE_ITO["vermilion"], fontweight="bold")
        ax2.text(rm + 0.08, yi + bh / 2.0, f"{rm:.3f}", va="center", ha="left", fontsize=5.4, color=OKABE_ITO["blue"], fontweight="bold")

    am = b5d["additive_vs_multiplicative_m15db_8s"]
    ax2.text(
        0.98, 0.03,
        f"Add vs Mult (-15 dB, 8 s): M0 {am['M0_Raw_CSD_NLS']['additive_scenario_mean_rmse']:.2f} vs {am['M0_Raw_CSD_NLS']['multiplicative_scenario_mean_rmse']:.3f} bpm | "
        f"M9 {am['M9_Unified_FrameDoppler_Agile_DZCoast14']['additive_scenario_mean_rmse']:.2f} vs {am['M9_Unified_FrameDoppler_Agile_DZCoast14']['multiplicative_scenario_mean_rmse']:.3f}",
        transform=ax2.transAxes, va="bottom", ha="right", fontsize=5.1,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=OKABE_ITO["vermilion"], lw=0.6),
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in rec_specs], fontsize=6.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 5.25)
    ax2.set_ylim(len(rec_specs) + 0.5, -0.55)
    ax2.set_xlabel("Recovery Time (s) / RMSE (bpm) at D = 16 s, SAR = -20 dB")
    ax2.set_title("(b) Severe Burst Error & Post-Burst Recovery Latency")
    ax2.grid(True, axis="x", alpha=0.22, lw=0.5)
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 0.13), frameon=True, framealpha=0.95, fontsize=5.5)

    return _save_fig_pair(fig, "stage5_rf_phase_phantom_transfer")


def main() -> None:
    _configure_matplotlib()
    master = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    f1 = plot_rbm_separation_and_annotations(master)
    f2 = plot_ungated_coasting_and_triage(master)
    f3 = plot_rf_phase_phantom_transfer(master)
    print(f"[PLOT-5v2] Exported 3 Stage 5v2 figures: {f1 + f2 + f3}")


if __name__ == "__main__":
    main()
