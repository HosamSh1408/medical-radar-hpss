#!/usr/bin/env python3
"""One-command integrity, test-suite, and headline-metric verifier for examiners.

Usage:
  python3 verify_submission.py                  # Full fresh-clone verification + pytest (43/43)
  python3 verify_submission.py --run-v1-baseline  # Also run Python 3.9.6 locked v1 checks (19/19)
  python3 verify_submission.py --skip-pytest    # Manifest + metrics summary only (< 1 s)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_FROZEN_ARCHIVE_SHA = (
    "ad33e2cc8091dc7e59dda840715be01e6e97b8d647e2f769ec8a17685ba4c682"
)
EXPECTED_FROZEN_STAGE5_ARCHIVE_SHA = (
    "7653ee54eb64bdf909e68132cff8d35a2c9aad87bdab59234929d5ac5f8c0e8b"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_manifest(manifest_path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(None, 1)
        entries.append((digest.strip(), rel.strip()))
    return entries


def check_freeze_manifest() -> tuple[int, int]:
    entries = parse_manifest(ROOT / "audit" / "thesis_freeze_manifest.sha256")
    bad: list[str] = []
    for expected, rel in entries:
        fp = ROOT / rel
        if not fp.is_file() or sha256_file(fp) != expected:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"Freeze manifest mismatch ({len(bad)} bad): {bad[:5]}")
    return len(entries), len(entries)


def check_stage5_manifest() -> tuple[int, int]:
    entries = parse_manifest(ROOT / "audit" / "stage5_rbm_manifest.sha256")
    bad: list[str] = []
    for expected, rel in entries:
        fp = ROOT / rel
        if not fp.is_file() or sha256_file(fp) != expected:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"Stage 5 manifest mismatch ({len(bad)} bad): {bad[:5]}")
    return len(entries), len(entries)


def check_baseline_subset() -> tuple[int, int, int]:
    """Verify the 154-file paper_workspace/ + beltrao_data/ subset of postfix_manifest.sha256."""
    entries = parse_manifest(ROOT / "audit" / "postfix_manifest.sha256")
    subset = [
        (d, r) for d, r in entries if r.startswith(("paper_workspace/", "beltrao_data/"))
    ]
    checked = 0
    unbundled_raw = 0
    bad: list[str] = []
    for expected, rel in subset:
        fp = ROOT / rel
        if fp.is_file():
            checked += 1
            if sha256_file(fp) != expected:
                bad.append(rel)
        elif rel.startswith(("beltrao_data/radar/", "beltrao_data/reference/")) or rel.endswith("/.DS_Store"):
            unbundled_raw += 1
        else:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"Baseline manifest mismatch ({len(bad)} bad): {bad[:5]}")
    return checked, len(subset), unbundled_raw


def detect_raw_datasets() -> tuple[bool, bool]:
    has_beltrao = (
        len(list((ROOT / "beltrao_data" / "radar").glob("*.csv"))) >= 33
        and len(list((ROOT / "beltrao_data" / "reference").glob("*.edf"))) >= 33
    )
    has_gleichauf = (
        len(list((ROOT / "external_data" / "gleichauf2024").rglob("iq_values_*.csv"))) >= 20
    )
    return has_beltrao, has_gleichauf


def run_pytest_suite(has_beltrao: bool, has_gleichauf: bool, force_all: bool = False) -> int:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLCONFIGDIR": "/tmp/mpl",
            "OMP_NUM_THREADS": "1",
        }
    )
    cmd = [sys.executable, "-m", "pytest", "--rootdir=.", "-v"]
    if not force_all:
        excluded: list[str] = []
        missing_corpora: list[str] = []
        if not has_beltrao:
            excluded.extend(
                [
                    "test_frozen_baseline_untouched",
                    "test_v2_schema_cohort_scatter_and_cleanroom_audit",
                ]
            )
            missing_corpora.append("33-session Zenodo beltrao_data")
        if not has_gleichauf:
            excluded.append("test_locked_kaiser_bandpass_provenance_and_scenario_partition")
            missing_corpora.append("20-scenario Figshare gleichauf2024")
        if excluded:
            print(
                f"  [INFO] Unbundled raw corpus absent ({', '.join(missing_corpora)}); "
                "deselecting raw-corpus provenance tests (pass --force-all-pytest to run all 43)."
            )
            cmd.extend(["-k", " and ".join(f"not {name}" for name in excluded)])
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        check=False,
    )
    return int(proc.returncode)


def run_v1_baseline() -> int:
    py39 = Path("/usr/bin/python3")
    exe = str(py39) if py39.exists() else sys.executable
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    clt = Path("/Library/Developer/CommandLineTools")
    if clt.exists():
        env.setdefault("DEVELOPER_DIR", str(clt))
    proc = subprocess.run(
        [exe, "-m", "paper_workspace.src.test_pipeline"],
        cwd=ROOT,
        env=env,
        check=False,
    )
    return int(proc.returncode)


def print_headline_metrics() -> None:
    raw_dir = ROOT / "paper_orchestra_bundle" / "raw_materials"
    s2 = json.loads((raw_dir / "metrics_stage2_complexity.json").read_text(encoding="utf-8"))
    s3 = json.loads((raw_dir / "metrics_stage3_uncertainty.json").read_text(encoding="utf-8"))
    s4 = json.loads((raw_dir / "metrics_stage4_external.json").read_text(encoding="utf-8"))

    print("\n" + "=" * 78)
    print("VERIFIED HEADLINE METRICS (loaded directly from frozen metrics_stage*.json)")
    print("=" * 78)

    print("\n1. Stage 2 NICU LOPO Complexity Ladder (pool30_sync: K=11 infants, S=28 sessions)")
    m_1hz = s2["cohorts"]["pool30_sync"]["br_1hz_30s"]["methods"]
    m_trg = s2["cohorts"]["pool30_sync"]["br_trig_bpm_lag_aligned"]["methods"]
    p_1hz = s2["cohorts"]["pool30_sync"]["br_1hz_30s"]["paired_vs_R0"]
    p_trg = s2["cohorts"]["pool30_sync"]["br_trig_bpm_lag_aligned"]["paired_vs_R0"]
    ladder = [
        ("R0  HPSS+NLS (0p)", "R0_HPSS_NLS_Locked"),
        ("R1a Fwd MMSE (3p)", "R1a_Online_Forward_MMSE_0s"),
        ("R1f Offline FB (3p)", "R1f_Offline_FB_MMSE_Inf"),
        ("R2e FilterSafe-8 (8p)", "R2e_Causal_DiffHMM_FilterSafe8"),
        ("R3c Ridge (439p)", "R3c_Ridge_Spectral_439"),
        ("R3b MLP (14.6k)", "R3b_Spectral_MLP_15k"),
        ("R3a TCN (15.8k)", "R3a_Causal_TCN_16k"),
    ]
    print(f"  {'Model':<24} {'1Hz RMSE':>9} {'p_Holm':>8}   {'Trig-10s RMSE':>13} {'p_Holm':>8}")
    for label, key in ladder:
        ph1 = f"{p_1hz[key]['p_wilcoxon_patient_holm']:.4f}" if key in p_1hz else "baseline"
        pht = f"{p_trg[key]['p_wilcoxon_patient_holm']:.4f}" if key in p_trg else "baseline"
        print(
            f"  {label:<24} {m_1hz[key]['rmse_sess']:9.4f} {ph1:>8}   "
            f"{m_trg[key]['rmse_sess']:13.4f} {pht:>8}"
        )
    if "equivariant_capacity_control_r2g" in s2:
        r2g_c = s2["equivariant_capacity_control_r2g"]["cohorts"]["pool30_sync"]
        print(
            f"  {'R2g CNN+HMM (204p ctrl)':<24} {r2g_c['br_1hz_30s']['metrics']['rmse_sess']:9.4f} {'(ctrl)':>8}   "
            f"{r2g_c['br_trig_bpm_lag_aligned']['metrics']['rmse_sess']:13.4f} {'(ctrl)':>8}"
        )

    print("\n2. Stage 3 Selective UQ, Apnea-Pause Safety & Finite-K Conformal (R2e, 1 Hz)")
    sp = s3["selective_prediction_by_cohort"]["pool30_sync"]["br_1hz_30s"][
        "R2e_Causal_DiffHMM_FilterSafe8"
    ]
    ap = s3["apnea_pause_safety_by_cohort"]["pool30_sync"]["R2e_Causal_DiffHMM_FilterSafe8"]
    ood = s3["ood_abstention_audit_pool30"]["models"]["R2e_Causal_DiffHMM_FilterSafe8"]
    for label, key in [
        ("U2 Posterior SD (0p)", "U2_Posterior_SD"),
        ("U6b Heuristic Barrier", "U6b_ZeroTuned_Geometric_SQI"),
        ("U6c 5p Regularized SQI", "U6c_LOPO_Calibrated_SQI"),
    ]:
        eaurc = sp[key]["session_macro"]["e_aurc_vs_random_rmse_sess"]
        ppat = sp[key]["session_macro"]["p_wilcoxon_patient"]
        rr80 = ap[key]["pooled_threshold_rejection"]["0.80"]["rejection_risk_ratio"]
        auroc = ood[key]["wgn_200_seed20261011"]["auroc"]
        print(
            f"  {label:<24} E-AURC={eaurc:+.4f} (raw p_pat={ppat:.4f}) | "
            f"Pause RR@80%={rr80:.4f}x | WGN AUROC={auroc:.4f}"
        )
    c95 = s3["finite_k_conformal_by_cohort"]["pool30_sync"]["br_1hz_30s"][
        "R2e_Causal_DiffHMM_FilterSafe8"
    ]["by_alpha"]["0.05"]
    c80 = s3["finite_k_conformal_by_cohort"]["pool30_sync"]["br_1hz_30s"][
        "R2e_Causal_DiffHMM_FilterSafe8"
    ]["by_alpha"]["0.20"]["regimes"]["C5_LocallyAdaptive_BayesConformal_Hierarchical_LOPO"]
    print(
        f"  Conformal K_cal=10: 95% vacuous={c95['patient_exchangeable_is_vacuous']} "
        f"(min K_cal={c95['min_cal_patients_required_for_finite_interval']}); "
        f"80% C5 cov={c80['empirical_coverage_patient_mean']:.4f}, "
        f"mean width={c80['mean_interval_width_bpm']:.2f} bpm"
    )

    print("\n3. Stage 4 Zero-Touch External Hardware Transfer (gleichauf2024, 24.2 GHz, L4)")
    inb = s4["regimes"]["steady_state_excl_sync_pulses"]["inband_ge28bpm"]
    skt = s4["regimes"]["steady_state_excl_sync_pulses"]["subband_20bpm_skirt"]
    for label, key in [
        ("R2e FilterSafe-8 (8p)", "R2e_Causal_DiffHMM_FilterSafe8"),
        ("R3c Ridge (439p)", "R3c_Ridge_Spectral_439"),
        ("R3b MLP (14.6k)", "R3b_Spectral_MLP_15k"),
        ("R3a TCN (15.8k)", "R3a_Causal_TCN_16k"),
    ]:
        slp = inb[key]["linear_slope_vs_gt"]
        print(
            f"  {label:<24} in-band={inb[key]['rmse_scen']:7.4f} bpm (slope={slp:.4f}) | "
            f"20-bpm skirt={skt[key]['rmse_scen']:7.4f} bpm"
        )
    if "equivariant_capacity_control_r2g" in s4:
        g4_st = s4["equivariant_capacity_control_r2g"]["steady_state_excl_sync_pulses"]
        g_inb = g4_st["inband_ge28bpm"]["R2g_Causal_FreqCNN_HMM204"]
        g_skt = g4_st["subband_20bpm_skirt"]["R2g_Causal_FreqCNN_HMM204"]
        print(
            f"  {'R2g CNN+HMM (204p ctrl)':<24} in-band={g_inb['rmse_scen']:7.4f} bpm (slope={g_inb['linear_slope_vs_gt']:.4f}) | "
            f"20-bpm skirt={g_skt['rmse_scen']:7.4f} bpm"
        )
    u6b_stop = s4["wp4_uncertainty_transfer"]["R2e_Causal_DiffHMM_FilterSafe8"][
        "stopband_05_10bpm_vs_inband_ood"
    ]["U6b_ZeroTuned_Geometric_SQI"]["auroc"]
    c5_ext = s4["conformal_transfer"]["primary_full_k11_frozen_quantiles"][
        "R2e_Causal_DiffHMM_FilterSafe8"
    ]["inband_ge28bpm"]["0.20"]
    print(
        f"  Zero-touch U6b stopband AUROC={u6b_stop:.4f} | "
        f"C5 80% in-band cov={c5_ext['c5_cov_scen_mean']:.4f}, "
        f"width={c5_ext['c5_mean_width_scen_mean_bpm']:.2f} bpm"
    )

    s5_path = raw_dir / "metrics_stage5_rbm.json"
    if s5_path.is_file():
        s5 = json.loads(s5_path.read_text(encoding="utf-8"))
        ann_sum = s5["annotations_corpus_summary"]
        st = s5["benchmark_5a_stratified_nicu_lopo"]["strata"]
        b5b = s5["benchmark_5b_ungated_rbm_and_triage"]
        dw = b5b["dataset_windows"]
        es_m = b5b["episode_stability"]["methods"] if "episode_stability" in b5b else b5b["models"]
        print(
            f"\n4. Stage 5v2 RBM Mitigation (EXP-5, Ch. 7; "
            f"{dw['n_impedance_saturated_in_overlap_windows']:,}/{dw['n_in_overlap_windows']:,} "
            f"= {dw['pct_in_overlap_saturated']:.2f}% saturated; "
            f"annotations.pdf: {ann_sum['n_sessions']} sess, {ann_sum['total_events']} events)"
        )
        c5c = s5["benchmark_5c_nonlinear_rf_phase_phantom"]["clean_phantom_zero_touch_rmse_bpm"]
        g16_m20 = s5["benchmark_5c_nonlinear_rf_phase_phantom"]["grid_summary"]["D16s__SAR-20dB"]
        print(
            f"  {'Model':<34} {'All 1Hz':>8} {'Hvy Trig':>8} {'Burst':>8} {'>15%':>7} {'PhClean':>8} {'16s-20dB':>8}"
        )
        for label, key in [
            ("M3  HPSS+NLS (R0, 0p)", "M3_Fixed_HPSS_NLS"),
            ("M3b FilterSafe-8 (R2e, 8p)", "M3b_Fixed_HPSS_FS8"),
            ("M1b FrameDoppler NLS (2p)", "M1b_FrameDoppler_HPSS_NLS"),
            ("M4  Diff-MS-HPSS NLS (5p)", "M4_Diff_MS_HPSS_NLS"),
            ("M5  Fixed-HPSS Coast-9 (9p)", "M5_Fixed_HPSS_Coasting_FS9"),
            ("M6  Joint Diff-MS+Coast (14p)", "M6_Joint_DiffMSHPSS_Coasting_FS14"),
            ("M7  Agile Dual-Horizon (10p)", "M7_DualHorizon_Agile_FS8"),
            ("M8  DeadZone DopplerCoast (11p)", "M8_DeadZone_DopplerCoast_FS11"),
            ("M9  Unified 2-Stage (14p)", "M9_Unified_FrameDoppler_Agile_DZCoast14"),
        ]:
            a1 = st["all_valid"]["br_1hz_30s"]["methods"][key]["rmse_sess"]
            ht = st["heavy_rbm"]["br_trig_bpm_lag_aligned"]["methods"][key]["rmse_sess"]
            br = es_m[key]["burst_excursion_rms_ep_mean_bpm"]
            g15 = es_m[key]["burst_gross_gt15_pct"]
            phc = c5c[key]
            ph20 = g16_m20[key]["scenario_mean_rmse_all"]
            print(f"  {label:<34} {a1:8.4f} {ht:8.4f} {br:8.4f} {g15:6.2f}% {phc:8.4f} {ph20:8.4f}")
        tr_dec = b5b["three_state_clinical_triage"][
            "Decoupled_PauseSafe_R2e_DopplerTriage"
        ]
        sup_q = s5["benchmark_5c_supervised_clinical_triage"]["supervised_rbm_detection"][
            "Active_RBM_ge20pct_vs_Clinical_Quiet"
        ]["detectors"]["r_P_x_r_hf_product"]["auroc"]
        sup_p = s5["benchmark_5c_supervised_clinical_triage"]["supervised_rbm_detection"][
            "Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s"
        ]["detectors"]["r_P_x_r_hf_product"]["auroc"]
        print(
            f"  Decoupled Triage: RR80={tr_dec['pause_rejection_ratio_80pct_pooled']:.4f}x/"
            f"{tr_dec['pause_rejection_ratio_80pct_within_sess']:.4f}x | "
            f"rP*rhf AUROC={sup_q:.4f} (vs Quiet), {sup_p:.4f} (vs Pause>5s)"
        )
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Master's Thesis submission integrity.")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip running pytest.")
    parser.add_argument(
        "--force-all-pytest",
        action="store_true",
        help="Run all 43 pytest tests even if unbundled raw datasets are absent.",
    )
    parser.add_argument(
        "--run-v1-baseline",
        action="store_true",
        help="Also run locked v1 paper_workspace.src.test_pipeline (19/19).",
    )
    args = parser.parse_args()

    print("Checking cryptographic manifests and frozen Stage 4/5 model archives...")
    ok_freeze, tot_freeze = check_freeze_manifest()
    print(f"  [PASS] thesis_freeze_manifest.sha256: {ok_freeze}/{tot_freeze} OK")

    ok_s5, tot_s5 = check_stage5_manifest()
    print(f"  [PASS] stage5_rbm_manifest.sha256: {ok_s5}/{tot_s5} OK")

    ok_base, tot_base, unbundled = check_baseline_subset()
    if unbundled == 0:
        print(f"  [PASS] postfix_manifest baseline subset: {ok_base}/{tot_base} OK")
    else:
        print(
            f"  [PASS] postfix_manifest tracked baseline: {ok_base}/{tot_base} OK "
            f"({unbundled} optional raw Zenodo/ignored files not bundled in git)"
        )

    arch = ROOT / "thesis" / "outputs" / "stage3_uncertainty" / "frozen_stage4_models.npz"
    if not arch.is_file() or sha256_file(arch) != EXPECTED_FROZEN_ARCHIVE_SHA:
        raise RuntimeError(f"Frozen Stage 4 archive missing or hash mismatch: {arch}")
    print(f"  [PASS] frozen_stage4_models.npz SHA-256: {EXPECTED_FROZEN_ARCHIVE_SHA[:16]}... OK")

    arch5 = ROOT / "thesis" / "outputs" / "stage5_rbm" / "frozen_stage5_rbm_models.npz"
    if not arch5.is_file() or sha256_file(arch5) != EXPECTED_FROZEN_STAGE5_ARCHIVE_SHA:
        raise RuntimeError(f"Frozen Stage 5 archive missing or hash mismatch: {arch5}")
    print(
        f"  [PASS] frozen_stage5_rbm_models.npz SHA-256: "
        f"{EXPECTED_FROZEN_STAGE5_ARCHIVE_SHA[:16]}... OK"
    )

    demo_fx = ROOT / "examples" / "session_7_3_lopo_fixture.npz"
    demo_html = ROOT / "examples" / "session_7_3_live_demo.html"
    if not demo_fx.is_file() or demo_fx.stat().st_size == 0:
        raise RuntimeError(f"Interactive demo LOPO fixture missing or empty: {demo_fx}")
    if not demo_html.is_file() or demo_html.stat().st_size == 0:
        raise RuntimeError(f"Interactive demo HTML missing or empty: {demo_html}")
    print(
        f"  [PASS] interactive Session 7.3 demo bundle: "
        f"{demo_html.name} ({demo_html.stat().st_size // 1024} KB) OK"
    )

    has_b, has_g = detect_raw_datasets()

    if not args.skip_pytest:
        if (has_b and has_g) or args.force_all_pytest:
            print("\nRunning Stages 0-5 pytest suite (expected 43/43)...")
        else:
            print(
                "\nRunning portable Stages 0-5 pytest suite "
                "(unbundled raw-corpus tests auto-deselected)..."
            )
        rc = run_pytest_suite(has_b, has_g, force_all=args.force_all_pytest)
        if rc != 0:
            raise SystemExit(rc)

    if args.run_v1_baseline:
        if not has_b:
            print(
                "\n[INFO] Full 33-session beltrao_data/ not detected; full 19/19 checks require "
                "all 33 raw CSV/EDF files (first 12 checks run on tracked Session 7.3)."
            )
        print("\nRunning locked v1 baseline suite (expected 19/19)...")
        rc = run_v1_baseline()
        if rc != 0:
            raise SystemExit(rc)

    print_headline_metrics()
    print("\nALL SUBMISSION VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
