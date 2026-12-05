"""EXP-5 Stage 5v2 (Chapter 7): Random Body Movement Mitigation via Clinical
Protocol Annotations, Intra-Window Frame-Doppler Excision, Agile Dual-Horizon
Recovery, and Dead-Zone Out-of-Band Doppler Coasting.

Strictly read-only with respect to ``paper_workspace/``, ``beltrao_data/``,
``external_data/``, and sealed Stages 0-4 artifacts
(``audit/thesis_freeze_manifest.sha256``, ``frozen_stage4_models.npz``).

Execution:
  MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    /opt/homebrew/bin/python3.10 -m thesis.exp5_stage5_rbm_mitigation --workers 6
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import signal as sig
from scipy import stats

from paper_workspace.src import config as C
from paper_workspace.src.data_loader import load_radar
from paper_workspace.src.demod import csd
from paper_workspace.src.estimation import nls_estimate
from paper_workspace.src.filtering import autocorr_coarse, bandpass
from paper_workspace.src.hpss import mitigate_hpss
from paper_workspace.src.provenance import expected_provenance
from paper_workspace.src.rbm_nmf import mitigate as mitigate_nmf
from thesis import clinical_annotations as CA
from thesis import diff_hmm_and_foils as D
from thesis import edf_extractor as EDFX
from thesis import exp1_stage1_parsimony as E1
from thesis import exp3_stage3_uncertainty as E3
from thesis import exp4_stage4_external as E4
from thesis import io_utils as IO
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import viterbi_tracker as VT
from thesis import wp3_wp4_uncertainty_conformal as UQ

SCHEMA_VERSION = "stage5-rbm-v2"
V1_CACHE_SCHEMA = "stage5-rbm-v1"
OUTPUT_DIR = IO.ROOT / "thesis" / "outputs" / "stage5_rbm"
CACHE_DIR = OUTPUT_DIR / "cache"
CACHE_V2_DIR = OUTPUT_DIR / "cache_v2"
FROZEN_STAGE5_ARCHIVE = OUTPUT_DIR / "frozen_stage5_rbm_models.npz"
PRED_ARCHIVE = OUTPUT_DIR / "pool30_stage5_predictions.npz"
PHANTOM_ARCHIVE = OUTPUT_DIR / "phantom_stage5_sar_predictions.npz"

BUNDLE_JSON = IO.BUNDLE_DIR / "metrics_stage5_rbm.json"
AUDIT_MD = IO.AUDIT_DIR / "stage5_rbm_report.md"
AUDIT_SESSIONS_CSV = IO.AUDIT_DIR / "stage5_rbm_sessions.csv"
STAGE3_UNC_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage3_uncertainty" / "pool30_uncertainty_and_conformal.npz"
STAGE2_PRED_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage2_complexity" / "pool30_predictions.npz"
STAGE2_SAL_DIR = IO.ROOT / "thesis" / "outputs" / "stage2_complexity" / "cache"
RBM_MODULE_PATH = IO.ROOT / "thesis" / "rbm_adaptive_hpss_hmm.py"

MODEL_ORDER: tuple[str, ...] = (
    "M0_Raw_CSD_NLS",
    "M1_SubWin_VelGate_NLS",
    "M1c_Robust_PhaseVel_Huber_NLS",
    "M2_Beltrao_NMF_NLS",
    "M2b_Beltrao_NMF_FS8",
    "M3_Fixed_HPSS_NLS",
    "M3b_Fixed_HPSS_FS8",
    "M1b_FrameDoppler_HPSS_NLS",
    "M4_Diff_MS_HPSS_NLS",
    "M5_Fixed_HPSS_Coasting_FS9",
    "M6_Joint_DiffMSHPSS_Coasting_FS14",
    "M7_DualHorizon_Agile_FS8",
    "M8_DeadZone_DopplerCoast_FS11",
    "M9_Unified_FrameDoppler_Agile_DZCoast14",
)

MODEL_META: dict[str, dict[str, Any]] = {
    "M0_Raw_CSD_NLS": {"n_params": 0, "front_end": "Raw CSD", "tracker": "NLS", "causal": True, "rbm_gate": False},
    "M1_SubWin_VelGate_NLS": {"n_params": 0, "front_end": "SubWin |dz/dt|", "tracker": "NLS", "causal": True, "rbm_gate": False},
    "M1c_Robust_PhaseVel_Huber_NLS": {"n_params": 0, "front_end": "Huber Phase-Vel", "tracker": "NLS", "causal": True, "rbm_gate": False},
    "M2_Beltrao_NMF_NLS": {"n_params": 0, "front_end": "Sparse NMF (K=11)", "tracker": "NLS", "causal": True, "rbm_gate": False},
    "M2b_Beltrao_NMF_FS8": {"n_params": 8, "front_end": "Sparse NMF (K=11)", "tracker": "FilterSafe-8", "causal": True, "rbm_gate": False},
    "M3_Fixed_HPSS_NLS": {"n_params": 0, "front_end": "Fixed HPSS (7x21)", "tracker": "NLS", "causal": True, "rbm_gate": False},
    "M3b_Fixed_HPSS_FS8": {"n_params": 8, "front_end": "Fixed HPSS (7x21)", "tracker": "FilterSafe-8", "causal": True, "rbm_gate": False},
    "M1b_FrameDoppler_HPSS_NLS": {"n_params": 2, "front_end": "Frame-Doppler HPSS (2p)", "tracker": "NLS", "causal": True, "rbm_gate": True},
    "M4_Diff_MS_HPSS_NLS": {"n_params": 5, "front_end": "Diff-MS-HPSS (5p)", "tracker": "NLS", "causal": True, "rbm_gate": False},
    "M5_Fixed_HPSS_Coasting_FS9": {"n_params": 9, "front_end": "Fixed HPSS (7x21)", "tracker": "Coasting FS-9", "causal": True, "rbm_gate": True},
    "M6_Joint_DiffMSHPSS_Coasting_FS14": {"n_params": 14, "front_end": "Diff-MS-HPSS (5p)", "tracker": "Coasting FS-14", "causal": True, "rbm_gate": True},
    "M7_DualHorizon_Agile_FS8": {"n_params": 10, "front_end": "Fixed HPSS + Agile-12s", "tracker": "Agile FS-10", "causal": True, "rbm_gate": True},
    "M8_DeadZone_DopplerCoast_FS11": {"n_params": 11, "front_end": "Fixed HPSS (7x21)", "tracker": "DZ-DopplerCoast FS-11", "causal": True, "rbm_gate": True},
    "M9_Unified_FrameDoppler_Agile_DZCoast14": {"n_params": 14, "front_end": "Frame-Doppler + Agile-12s", "tracker": "DZ-DopplerCoast FS-14", "causal": True, "rbm_gate": True},
}

SAR_DB_GRID: tuple[float, ...] = (-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0)
BURST_DUR_GRID_S: tuple[float, ...] = (3.0, 8.0, 16.0)
INBAND_SCENARIOS: tuple[str, ...] = (
    "30BPM_normal", "30BPM_deep", "40BPM_normal", "40BPM_deep", "45BPM_normal",
    "45BPM_deep", "50BPM_normal", "50BPM_deep", "55BPM_normal", "55BPM_deep",
    "60BPM_normal", "60BPM_deep", "80BPM_normal", "80BPM_deep",
)


def _session_cache_v1_valid(path: Path, measurement: str, radar_sha: str) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            prov = json.loads(str(z["provenance_json"].item()))
            return (
                prov.get("schema_version") == V1_CACHE_SCHEMA
                and prov.get("measurement") == measurement
                and prov.get("radar_sha256") == radar_sha
            )
    except Exception:
        return False


def _session_cache_v2_valid(path: Path, measurement: str, rbm_sha: str, radar_sha: str) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            prov = json.loads(str(z["provenance_json"].item()))
            return (
                prov.get("schema_version") == SCHEMA_VERSION
                and prov.get("measurement") == measurement
                and prov.get("rbm_sha256") == rbm_sha
                and prov.get("radar_sha256") == radar_sha
            )
    except Exception:
        return False


def _extract_session_v1_and_v2_worker(task: tuple[str, str, bool]) -> dict[str, Any]:
    """Ensure v1 Stage 5 cache exists and extract compact Stage 5v2 frame-Doppler/agile sidecar."""
    m, rbm_sha, force = task
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_V2_DIR.mkdir(parents=True, exist_ok=True)
    p1 = CACHE_DIR / f"{m}.npz"
    p2 = CACHE_V2_DIR / f"{m}.npz"
    radar_sha = expected_provenance(m)["input_sha256"]["radar_csv"]

    if (not force) and _session_cache_v1_valid(p1, m, radar_sha) and _session_cache_v2_valid(p2, m, rbm_sha, radar_sha):
        with np.load(p1, allow_pickle=False) as z1, np.load(p2, allow_pickle=False) as z2:
            t1 = json.loads(str(z1["timing_json"].item()))
            t2 = json.loads(str(z2["timing_json"].item()))
            return {**t1, **t2}

    bi, bq = load_radar(m)
    w_len = int(C.WIN_SAMPLES)
    step = int(C.UPDATE_S * C.FS_RADAR)
    starts = list(range(0, len(bi) - w_len + 1, step))
    n_win = len(starts)
    lin_op = R.build_linear_istft_kaiser_fft_operator()

    # Build v1 cache if missing or forced
    if force or not _session_cache_v1_valid(p1, m, radar_sha):
        f_band = int(R.passband_stft_indices().size)
        t_f = (w_len - int(C.STFT_WIN)) // int(C.STFT_HOP) + 1
        n_scales = len(R.SCALES_MS_HPSS)
        X_band_eq_flat = np.empty((n_win, f_band * t_f), dtype=np.complex64)
        U_scales = np.empty((n_win, n_scales, f_band, t_f), dtype=np.float32)
        r_p_frame = np.empty((n_win, t_f), dtype=np.float32)
        r_p_win = np.empty(n_win, dtype=np.float64)
        r_hf_win = np.empty(n_win, dtype=np.float64)
        est_velgate = np.empty(n_win, dtype=np.float64)
        phi_nmf_fs = np.empty((n_win, VT.BR_GRID_1BPM.size, 3), dtype=np.float32)
        est_nmf_chk = np.empty(n_win, dtype=np.float64)
        t_ms_tot = t_nmf_tot = t_hpss_tot = t_vel_tot = 0.0
        for idx, s0 in enumerate(starts):
            bw_i, bw_q = bi[s0 : s0 + w_len], bq[s0 : s0 + w_len]
            xc = csd(bw_i, bw_q)
            dr = bandpass(xc)
            t0 = time.perf_counter()
            bk = R.extract_multiscale_hpss_bank(dr, x_csd=xc, lookahead=3)
            t_ms_tot += time.perf_counter() - t0
            X_band_eq_flat[idx] = bk["X_band_eq"].ravel().astype(np.complex64)
            U_scales[idx] = bk["U_scales"].astype(np.float32)
            r_p_frame[idx] = bk["r_p_frame"].astype(np.float32)
            r_p_win[idx] = bk["r_p_win"]
            r_hf_win[idx] = bk["r_hf_win"]
            t0 = time.perf_counter()
            est_velgate[idx], _ = R.subwindow_velocity_gate_nls(bw_i, bw_q)
            t_vel_tot += time.perf_counter() - t0
            t0 = time.perf_counter()
            mitigate_hpss(dr)
            t_hpss_tot += time.perf_counter() - t0
            t0 = time.perf_counter()
            rbm = mitigate_nmf(dr)
            dh_n = bandpass(rbm["x_hat"])
            fc_n = autocorr_coarse(dh_n)
            est_nmf_chk[idx] = float(nls_estimate(dh_n, fc_n)[0])
            t_nmf_tot += time.perf_counter() - t0
            phi_nmf_full = D.extract_salience_features_window(dr, dh_n, fc_n, VT.BR_GRID_1BPM)
            phi_nmf_fs[idx] = phi_nmf_full[:, list(D.FILTERSAFE_CH_IDX)].astype(np.float32)

        locked = IO.load_locked_cache(m)
        max_nmf_diff = float(np.max(np.abs(est_nmf_chk - np.asarray(locked["est"], dtype=np.float64))))
        if max_nmf_diff > 1e-9:
            raise AssertionError(f"NMF recheck mismatch on {m}: max_diff={max_nmf_diff:.3e}")
        timing1 = {
            "measurement": m,
            "n_windows": int(n_win),
            "ms_per_win_diff_ms_hpss": float(1000.0 * t_ms_tot / max(1, n_win)),
            "ms_per_win_fixed_hpss": float(1000.0 * t_hpss_tot / max(1, n_win)),
            "ms_per_win_beltrao_nmf": float(1000.0 * t_nmf_tot / max(1, n_win)),
            "ms_per_win_velgate": float(1000.0 * t_vel_tot / max(1, n_win)),
            "locked_cache_t_nmf_ms": float(1000.0 * float(locked["t_nmf"])),
            "locked_cache_t_hpss_ms": float(1000.0 * float(locked["t_hpss"])),
            "nmf_recheck_max_diff_bpm": max_nmf_diff,
        }
        prov1 = {"schema_version": V1_CACHE_SCHEMA, "measurement": m, "rbm_sha256": rbm_sha, "radar_sha256": radar_sha}
        tmp1 = CACHE_DIR / f".{m}.tmp.npz"
        np.savez_compressed(
            tmp1,
            X_band_eq_flat=X_band_eq_flat, U_scales=U_scales, r_p_frame=r_p_frame,
            r_p_win=r_p_win, r_hf_win=r_hf_win, est_velgate=est_velgate, phi_nmf_fs=phi_nmf_fs,
            timing_json=np.array(json.dumps(timing1)), provenance_json=np.array(json.dumps(prov1, sort_keys=True)),
        )
        tmp1.replace(p1)
    else:
        with np.load(p1, allow_pickle=False) as z1:
            X_band_eq_flat = z1["X_band_eq_flat"].copy()
            U_scales = z1["U_scales"].copy()
            timing1 = json.loads(str(z1["timing_json"].item()))

    # Build fast Stage 5v2 sidecar (`r_hf_frame`, `C_pos`, `C_neg`, `phi_agile12_ch0`, `est_huber_vel`)
    t_f = (w_len - int(C.STFT_WIN)) // int(C.STFT_HOP) + 1
    freqs = np.abs(np.fft.fftfreq(int(C.STFT_NFFT), d=1.0 / float(C.FS_RADAR)))
    m_hf = (freqs > 3.0) & (freqs <= 7.5)
    m_tot = (freqs >= 0.25) & (freqs <= 7.5)

    r_hf_frame = np.empty((n_win, t_f), dtype=np.float32)
    est_huber_vel = np.empty(n_win, dtype=np.float64)
    t_hub_tot = 0.0
    t_dop_tot = 0.0
    from paper_workspace.src.rbm_nmf import stft_complex
    for idx, s0 in enumerate(starts):
        bw_i, bw_q = bi[s0 : s0 + w_len], bq[s0 : s0 + w_len]
        t0 = time.perf_counter()
        xc = csd(bw_i, bw_q)
        X_csd, _, _ = stft_complex(xc)
        p_csd = np.abs(X_csd) ** 2
        e_hf = np.sum(p_csd[m_hf, :], axis=0)
        e_tot = np.sum(p_csd[m_tot, :], axis=0)
        rhf = np.where(e_tot > 1e-28, e_hf / (e_tot + 1e-30), 0.0)
        r_hf_frame[idx] = np.clip(rhf, 0.0, 1.0).astype(np.float32)
        t_dop_tot += time.perf_counter() - t0

        t0 = time.perf_counter()
        est_huber_vel[idx], _ = R.robust_phase_vel_huber_nls(bw_i, bw_q)
        t_hub_tot += time.perf_counter() - t0

    t0 = time.perf_counter()
    C_pos, C_neg, phi_agile12_ch0 = R.compute_session_frame_basis_batch(X_band_eq_flat, U_scales, lin_op)
    t_basis_ms = 1000.0 * (time.perf_counter() - t0) / max(1, n_win)

    r_hf_lead = np.mean(r_hf_frame[:, : R.AGILE_FRAME_SPLIT], axis=1).astype(np.float64)
    r_hf_trail = np.mean(r_hf_frame[:, R.AGILE_FRAME_SPLIT :], axis=1).astype(np.float64)

    timing2 = {
        "ms_per_win_huber_vel": float(1000.0 * t_hub_tot / max(1, n_win)),
        "ms_per_win_frame_doppler": float(1000.0 * t_dop_tot / max(1, n_win) + t_basis_ms),
    }
    prov2 = {"schema_version": SCHEMA_VERSION, "measurement": m, "rbm_sha256": rbm_sha, "radar_sha256": radar_sha}
    tmp2 = CACHE_V2_DIR / f".{m}.tmp.npz"
    np.savez_compressed(
        tmp2,
        r_hf_frame=r_hf_frame,
        r_hf_lead=r_hf_lead,
        r_hf_trail=r_hf_trail,
        C_pos=C_pos.astype(np.complex64),
        C_neg=C_neg.astype(np.complex64),
        phi_agile12_ch0=phi_agile12_ch0.astype(np.float32),
        est_huber_vel=est_huber_vel,
        timing_json=np.array(json.dumps(timing2)),
        provenance_json=np.array(json.dumps(prov2, sort_keys=True)),
    )
    tmp2.replace(p2)
    return {**timing1, **timing2}


def _load_session_bank_entry(
    m: str,
    ref_seq: np.ndarray,
    valid_mask: np.ndarray,
    load_ms_tensors: bool = True,
    c_dtype: Any = np.complex64,
) -> dict[str, Any]:
    """Load Stage 2 + Stage 5v1 + Stage 5v2 session bank tensors with bounded RAM footprint."""
    with np.load(STAGE2_SAL_DIR / f"{m}.npz", allow_pickle=False) as z2:
        phi_h0_full = z2["phi_h0"]
        phi_h0_fs = np.ascontiguousarray(phi_h0_full[:, :, list(D.FILTERSAFE_CH_IDX)], dtype=np.float64)
    with np.load(CACHE_DIR / f"{m}.npz", allow_pickle=False) as z5:
        d1: dict[str, Any] = {
            "measurement": m,
            "r_p_win_seq": z5["r_p_win"].astype(np.float64),
            "r_hf_win_seq": z5["r_hf_win"].astype(np.float64),
            "phi_h0_fs": phi_h0_fs,
            "ref_seq": np.asarray(ref_seq, dtype=np.float64),
            "valid_mask": np.asarray(valid_mask, dtype=bool),
        }
        if load_ms_tensors:
            d1["X_band_eq_flat"] = z5["X_band_eq_flat"].copy()
            d1["U_scales"] = z5["U_scales"].copy()
            d1["r_p_frame"] = z5["r_p_frame"].copy()
            d1["phi_nmf_fs"] = z5["phi_nmf_fs"].astype(np.float64)
    with np.load(CACHE_V2_DIR / f"{m}.npz", allow_pickle=False) as z5v2:
        d1["r_hf_frame"] = z5v2["r_hf_frame"].astype(np.float64)
        d1["r_hf_lead"] = z5v2["r_hf_lead"].astype(np.float64)
        d1["r_hf_trail"] = z5v2["r_hf_trail"].astype(np.float64)
        d1["C_pos"] = z5v2["C_pos"].astype(c_dtype)
        d1["C_neg"] = z5v2["C_neg"].astype(c_dtype)
        d1["phi_agile12_ch0"] = z5v2["phi_agile12_ch0"].astype(np.float64)
    return d1


def _pad_phi3_to_phi6(phi_fs3: np.ndarray) -> np.ndarray:
    t_len, n_b, _ = phi_fs3.shape
    out = np.zeros((t_len, n_b, D.N_SAL_CHANNELS), dtype=np.float64)
    out[:, :, D.FILTERSAFE_CH_IDX[0]] = phi_fs3[:, :, 0]
    out[:, :, D.FILTERSAFE_CH_IDX[1]] = phi_fs3[:, :, 1]
    out[:, :, D.FILTERSAFE_CH_IDX[2]] = phi_fs3[:, :, 2]
    return out


def _fit_eval_stage5_fold_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Train/eval all parameterized Stage 5 models on one strict patient-disjoint LOPO fold."""
    patient_id = int(task["patient_id"])
    train_ms: list[str] = task["train_ms"]
    test_ms: list[str] = task["test_ms"]
    ref_1hz_map: dict[str, tuple[np.ndarray, np.ndarray]] = task["ref_1hz_map"]
    v1_fold = task.get("v1_fold")  # optional frozen fold params for deterministic v1 parity

    lin_op = R.build_linear_istft_kaiser_fft_operator()
    need_ms_train = v1_fold is None
    train_bank = [
        _load_session_bank_entry(m, *ref_1hz_map[m], load_ms_tensors=need_ms_train, c_dtype=np.complex64)
        for m in train_ms
    ]

    # --- Legacy v1 models (re-evaluated cleanly or fit if not cached) ---
    m2b = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    m4 = R.DifferentiableMultiScaleHPSSReadout(grid_bpm=VT.BR_GRID_1BPM)
    m5 = R.PercussiveGatedDiffHMM(joint_ms_hpss=False, decoder="causal_forward")
    m6 = R.PercussiveGatedDiffHMM(joint_ms_hpss=True, decoder="causal_forward")

    if v1_fold is not None:
        m2b.theta = np.asarray(v1_fold["m2b_theta"], dtype=np.float64)
        m4.psi = np.asarray(v1_fold["m4_psi"], dtype=np.float64)
        m5.params = np.asarray(v1_fold["m5_params"], dtype=np.float64)
        m6.params = np.asarray(v1_fold["m6_params"], dtype=np.float64)
    else:
        tr_nmf_data = [(_pad_phi3_to_phi6(sb["phi_nmf_fs"]), sb["ref_seq"], sb["valid_mask"]) for sb in train_bank]
        m2b.fit(tr_nmf_data, maxiter=55)
        m4.fit(train_bank, lin_op, maxiter=35)
        m5.fit(train_bank, lin_op=None, maxiter=50)
        m6.params[:9] = m5.params.copy()
        m6.params[9:14] = R.PSI0_LOCKED_HPSS.copy()
        m6.fit(train_bank, lin_op=lin_op, maxiter=25)

    # --- New Stage 5v2 models (always freshly trained on LOPO fold via L-BFGS-B BPTT) ---
    m1b = R.FrameDopplerHPSSReadout(grid_bpm=VT.BR_GRID_1BPM)
    m1b.fit(train_bank, lin_op, maxiter=35)

    m7 = R.Stage5v2RBMHMM(mode="agile_dual_horizon", decoder="causal_forward")
    m7.fit(train_bank, lin_op=None, maxiter=40)

    m8 = R.Stage5v2RBMHMM(mode="deadzone_doppler_coast", decoder="causal_forward")
    m8.fit(train_bank, lin_op=None, maxiter=40)

    # Warm-start M9 cleanly from converged M8 + M1b + M7 agile weight
    m9 = R.Stage5v2RBMHMM(mode="unified_two_stage", decoder="causal_forward")
    m9.params[:11] = m8.params.copy()
    m9.params[11:13] = m1b.theta.copy()
    m9.params[13] = float(m7.params[8])
    m9.fit(train_bank, lin_op=lin_op, maxiter=30)

    del train_bank
    test_bank = [
        _load_session_bank_entry(m, *ref_1hz_map[m], load_ms_tensors=True, c_dtype=np.complex64)
        for m in test_ms
    ]

    pred_keys = (
        "M2b_Beltrao_NMF_FS8",
        "M1b_FrameDoppler_HPSS_NLS",
        "M4_Diff_MS_HPSS_NLS",
        "M5_Fixed_HPSS_Coasting_FS9",
        "M6_Joint_DiffMSHPSS_Coasting_FS14",
        "M7_DualHorizon_Agile_FS8",
        "M8_DeadZone_DopplerCoast_FS11",
        "M9_Unified_FrameDoppler_Agile_DZCoast14",
        "M5_post_sd", "M6_post_sd", "M8_post_sd", "M9_post_sd",
        "M5_g_gate", "M6_g_gate", "M8_g_gate", "M9_g_gate",
        "M6_phi_ch0", "M8_phi_ch0", "M9_phi_ch0",
        "M7_alpha_agile", "M9_alpha_agile",
    )
    preds_te: dict[str, dict[str, np.ndarray]] = {k: {} for k in pred_keys}

    for sb in test_bank:
        m = str(sb["measurement"])
        preds_te["M2b_Beltrao_NMF_FS8"][m] = m2b.predict_session(_pad_phi3_to_phi6(sb["phi_nmf_fs"]))["est_mmse"]
        preds_te["M1b_FrameDoppler_HPSS_NLS"][m] = m1b.predict_session_nls(sb, lin_op)
        preds_te["M4_Diff_MS_HPSS_NLS"][m] = m4.predict_session_nls(sb, lin_op)

        p_m5 = m5.predict_session(sb)
        preds_te["M5_Fixed_HPSS_Coasting_FS9"][m] = p_m5["est_mmse"]
        preds_te["M5_post_sd"][m] = p_m5["post_sd_bpm"]
        preds_te["M5_g_gate"][m] = p_m5["g_rbm_gate"]

        p_m6 = m6.predict_session(sb, lin_op=lin_op)
        preds_te["M6_Joint_DiffMSHPSS_Coasting_FS14"][m] = p_m6["est_mmse"]
        preds_te["M6_post_sd"][m] = p_m6["post_sd_bpm"]
        preds_te["M6_g_gate"][m] = p_m6["g_rbm_gate"]
        preds_te["M6_phi_ch0"][m] = p_m6["phi_ch0"]

        p_m7 = m7.predict_session(sb)
        preds_te["M7_DualHorizon_Agile_FS8"][m] = p_m7["est_mmse"]
        preds_te["M7_alpha_agile"][m] = p_m7["alpha_agile"]

        p_m8 = m8.predict_session(sb)
        preds_te["M8_DeadZone_DopplerCoast_FS11"][m] = p_m8["est_mmse"]
        preds_te["M8_post_sd"][m] = p_m8["post_sd_bpm"]
        preds_te["M8_g_gate"][m] = p_m8["g_rbm_gate"]
        preds_te["M8_phi_ch0"][m] = p_m8["phi_ch0"]

        p_m9 = m9.predict_session(sb, lin_op=lin_op)
        preds_te["M9_Unified_FrameDoppler_Agile_DZCoast14"][m] = p_m9["est_mmse"]
        preds_te["M9_post_sd"][m] = p_m9["post_sd_bpm"]
        preds_te["M9_g_gate"][m] = p_m9["g_rbm_gate"]
        preds_te["M9_phi_ch0"][m] = p_m9["phi_ch0"]
        preds_te["M9_alpha_agile"][m] = p_m9["alpha_agile"]

    return {
        "patient_id": patient_id,
        "preds": preds_te,
        "m2b_theta": m2b.theta.copy(),
        "m1b_theta": m1b.theta.copy(),
        "m4_psi": m4.psi.copy(),
        "m5_params": m5.params.copy(),
        "m6_params": m6.params.copy(),
        "m7_params": m7.params.copy(),
        "m8_params": m8.params.copy(),
        "m9_params": m9.params.copy(),
        "m5_interp": m5.interpretable_params(),
        "m6_interp": m6.interpretable_params(),
        "m7_interp": m7.interpretable_params(),
        "m8_interp": m8.interpretable_params(),
        "m9_interp": m9.interpretable_params(),
    }


def _compute_stratified_metrics(
    sessions: list[str],
    preds_by_model: dict[str, dict[str, np.ndarray]],
    ref_map: dict[str, tuple[np.ndarray, np.ndarray]],
    stratum_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Evaluate all models + clustered patient Wilcoxon/Holm tests on a masked stratum."""
    masked_ref: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for m in sessions:
        r_arr, v_arr = ref_map[m]
        masked_ref[m] = (r_arr, np.asarray(v_arr, dtype=bool) & np.asarray(stratum_masks[m], dtype=bool))

    methods_out: dict[str, Any] = {}
    per_sess_map: dict[str, dict[str, dict[str, float]]] = {}
    per_pat_pooled_rmse: dict[str, dict[int, float]] = {}

    for k in MODEL_ORDER:
        agg, ps = E1._aggregate_method(sessions, preds_by_model[k], masked_ref)
        pat_errs: dict[int, list[np.ndarray]] = {}
        for m in sessions:
            r_arr, v_m = masked_ref[m]
            if not np.any(v_m):
                continue
            ev = np.asarray(preds_by_model[k][m][v_m], dtype=np.float64)
            rv = np.asarray(r_arr[v_m], dtype=np.float64)
            ok = np.isfinite(ev) & np.isfinite(rv)
            if np.any(ok):
                pat_errs.setdefault(IO.patient_id_of(m), []).append(ev[ok] - rv[ok])
        p_rmses: dict[int, float] = {}
        for pid, el in sorted(pat_errs.items()):
            cat = np.concatenate(el)
            p_rmses[pid] = float(np.sqrt(np.mean(cat * cat)))
        per_pat_pooled_rmse[k] = p_rmses
        agg["rmse_pat_pooled"] = float(np.mean(list(p_rmses.values()))) if p_rmses else float("nan")
        agg["n_patients_active"] = int(len(p_rmses))
        methods_out[k] = agg
        per_sess_map[k] = ps

    def _paired_pat_pooled(cand_k: str, ref_k: str) -> dict[str, Any]:
        common_p = sorted(set(per_pat_pooled_rmse[cand_k]) & set(per_pat_pooled_rmse[ref_k]))
        if len(common_p) < 2:
            return {"n_patients": len(common_p), "mean_delta_pat": 0.0, "p_wilcoxon_patient": 1.0}
        deltas = np.array([per_pat_pooled_rmse[cand_k][p] - per_pat_pooled_rmse[ref_k][p] for p in common_p], dtype=np.float64)
        pat_map = {p: np.array([d], dtype=np.float64) for p, d in zip(common_p, deltas)}
        boot = IO.patient_clustered_bootstrap(pat_map, n_boot=3000, seed=IO.RANDOM_SEED)
        try:
            pval = float(stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(deltas != 0.0) else 1.0
        except Exception:
            pval = 1.0
        ps_cmp = E1._paired_comparison(sessions, per_sess_map[cand_k], per_sess_map[ref_k])
        return {
            "n_patients": len(common_p),
            "n_sessions": int(ps_cmp.get("n_sessions", len(common_p))),
            "mean_delta_sess": float(ps_cmp["mean_delta"]),
            "mean_delta_pat": float(np.mean(deltas)),
            "median_delta_pat": float(np.median(deltas)),
            "wins_pat": f"{int(np.sum(deltas < 0.0))}/{len(common_p)}",
            "wins_sess": str(ps_cmp.get("wins_sess", "")),
            "ci95_lo_pat": float(boot["ci95_lo"]),
            "ci95_hi_pat": float(boot["ci95_hi"]),
            "p_wilcoxon_patient": pval,
            "p_wilcoxon_sess": float(ps_cmp["p_wilcoxon_sess"]),
        }

    chall_r0 = [k for k in MODEL_ORDER if k != "M3_Fixed_HPSS_NLS"]
    paired_vs_r0 = {k: _paired_pat_pooled(k, "M3_Fixed_HPSS_NLS") for k in chall_r0}
    E1._holm_update_paired(paired_vs_r0, chall_r0)

    chall_fs8 = [
        k for k in (
            "M2b_Beltrao_NMF_FS8",
            "M5_Fixed_HPSS_Coasting_FS9",
            "M6_Joint_DiffMSHPSS_Coasting_FS14",
            "M7_DualHorizon_Agile_FS8",
            "M8_DeadZone_DopplerCoast_FS11",
            "M9_Unified_FrameDoppler_Agile_DZCoast14",
        )
    ]
    paired_vs_fs8 = {k: _paired_pat_pooled(k, "M3b_Fixed_HPSS_FS8") for k in chall_fs8}
    E1._holm_update_paired(paired_vs_fs8, chall_fs8)

    return {
        "methods": methods_out,
        "paired_vs_M3_Fixed_HPSS_NLS": paired_vs_r0,
        "paired_vs_M3b_Fixed_HPSS_FS8": paired_vs_fs8,
    }


def _score_episode_list(
    episodes: list[dict[str, Any]],
    refs_by_sess: dict[str, dict[str, Any]],
    preds_by_model: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Compute burst excursion, jitter & recovery latency over a list of bracketed episodes."""
    if not episodes:
        return {"n_episodes": 0, "n_patients": 0, "models": {}, "paired_pat_vs_M3b_FS8": {}, "paired_pat_vs_M3_R0": {}}

    model_metrics: dict[str, Any] = {}
    ep_pat_rmses: dict[str, dict[int, float]] = {}

    for k in MODEL_ORDER:
        ep_ex_rms, ep_ex_peak, ep_jitter, ep_rec5, ep_rec3 = [], [], [], [], []
        by_pat_rms: dict[int, list[float]] = {}
        by_pat_peak: dict[int, list[float]] = {}
        all_exc = []
        for ep in episodes:
            m = ep["measurement"]
            i, j = ep["i_start"], ep["j_end"]
            yhat = np.asarray(preds_by_model[k][m][i:j], dtype=np.float64)
            bridge = np.linspace(ep["f_pre_bpm"], ep["f_post_bpm"], max(1, j - i), dtype=np.float64)
            exc = np.abs(yhat - bridge)
            all_exc.append(exc)
            erms = float(np.sqrt(np.mean(exc * exc)))
            epk = float(np.max(exc))
            ep_ex_rms.append(erms)
            ep_ex_peak.append(epk)
            by_pat_rms.setdefault(ep["patient_id"], []).append(erms)
            by_pat_peak.setdefault(ep["patient_id"], []).append(epk)
            ep_jitter.append(float(np.mean(np.abs(np.diff(yhat)))) if yhat.size > 1 else 0.0)

            r1, _ = refs_by_sess[m]["br_1hz_30s"]
            pv = ep["post_valid_indices"]
            rec5_s = 30.0
            rec3_s = 30.0
            for idx_p in pv:
                dt_s = 2.0 * float(idx_p - j)
                err_p = abs(float(preds_by_model[k][m][idx_p]) - float(r1[idx_p]))
                if err_p <= 5.0 and rec5_s == 30.0:
                    rec5_s = dt_s
                if err_p <= 3.0 and rec3_s == 30.0:
                    rec3_s = dt_s
            ep_rec5.append(rec5_s)
            ep_rec3.append(rec3_s)

        exc_cat = np.concatenate(all_exc) if all_exc else np.empty(0)
        ep_pat_rmses[k] = {p: float(np.mean(v)) for p, v in by_pat_rms.items()}
        model_metrics[k] = {
            "n_episodes": len(episodes),
            "n_patients": len(by_pat_rms),
            "burst_excursion_rms_ep_mean_bpm": float(np.mean(ep_ex_rms)),
            "burst_excursion_rms_pat_mean_bpm": float(np.mean(list(ep_pat_rmses[k].values()))),
            "burst_excursion_peak_ep_mean_bpm": float(np.mean(ep_ex_peak)),
            "burst_excursion_peak_pat_mean_bpm": float(np.mean([np.mean(v) for v in by_pat_peak.values()])),
            "burst_gross_gt15_pct": float(100.0 * np.mean(exc_cat > 15.0)) if exc_cat.size else 0.0,
            "burst_tv_jitter_bpm_per_hop": float(np.mean(ep_jitter)),
            "post_burst_recovery_le5bpm_s": float(np.mean(ep_rec5)),
            "post_burst_recovery_le3bpm_s": float(np.mean(ep_rec3)),
        }

    paired_fs8: dict[str, Any] = {}
    paired_r0: dict[str, Any] = {}
    pm_fs8 = ep_pat_rmses["M3b_Fixed_HPSS_FS8"]
    pm_r0 = ep_pat_rmses["M3_Fixed_HPSS_NLS"]
    for k in (
        "M5_Fixed_HPSS_Coasting_FS9",
        "M6_Joint_DiffMSHPSS_Coasting_FS14",
        "M7_DualHorizon_Agile_FS8",
        "M8_DeadZone_DopplerCoast_FS11",
        "M9_Unified_FrameDoppler_Agile_DZCoast14",
    ):
        pm_k = ep_pat_rmses[k]
        pats = sorted(pm_k)
        if len(pats) >= 2:
            d_fs8 = np.array([pm_k[p] - pm_fs8[p] for p in pats], dtype=np.float64)
            d_r0 = np.array([pm_k[p] - pm_r0[p] for p in pats], dtype=np.float64)
            paired_fs8[k] = {
                "mean_delta_pat_bpm": float(np.mean(d_fs8)),
                "wins_pat": f"{int(np.sum(d_fs8 < 0))}/{len(pats)}",
                "p_wilcoxon_patient": float(stats.wilcoxon(d_fs8).pvalue) if np.any(d_fs8 != 0) else 1.0,
            }
            paired_r0[k] = {
                "mean_delta_pat_bpm": float(np.mean(d_r0)),
                "wins_pat": f"{int(np.sum(d_r0 < 0))}/{len(pats)}",
                "p_wilcoxon_patient": float(stats.wilcoxon(d_r0).pvalue) if np.any(d_r0 != 0) else 1.0,
            }
    return {
        "n_episodes": len(episodes),
        "n_patients": len(pm_fs8),
        "models": model_metrics,
        "paired_pat_vs_M3b_FS8": paired_fs8,
        "paired_pat_vs_M3_R0": paired_r0,
    }


def _extract_ungated_and_annotated_episodes(
    sessions: list[str],
    refs_by_sess: dict[str, dict[str, Any]],
    preds_by_model: dict[str, dict[str, np.ndarray]],
    r_p_by_sess: dict[str, np.ndarray],
    r_hf_by_sess: dict[str, np.ndarray],
    m5_gate_by_sess: dict[str, np.ndarray],
    m6_gate_by_sess: dict[str, np.ndarray],
    m8_gate_by_sess: dict[str, np.ndarray],
    m9_gate_by_sess: dict[str, np.ndarray],
    lags_map: dict[str, dict[str, Any]],
    edf_len_1hz: dict[str, int],
) -> dict[str, Any]:
    """Benchmark 5B: Saturated bursts (`175` eps) + clinically annotated `annotations.pdf` episodes."""
    sat_episodes: list[dict[str, Any]] = []
    ann_episodes_all: list[dict[str, Any]] = []
    ann_episodes_sat: list[dict[str, Any]] = []
    ann_episodes_unsat: list[dict[str, Any]] = []

    n_tot_win = n_in_overlap = n_valid = n_imp_sat = 0
    heavy_rp, heavy_rhf, heavy_g5, heavy_g6, heavy_g8, heavy_g9 = [], [], [], [], [], []
    clean_rp, clean_rhf, clean_g5, clean_g6, clean_g8, clean_g9 = [], [], [], [], [], []
    sat_rp, sat_rhf, sat_g5, sat_g6, sat_g8, sat_g9 = [], [], [], [], [], []

    for m in sessions:
        r1, v1 = refs_by_sess[m]["br_1hz_30s"]
        nw = int(v1.size)
        n_tot_win += nw
        lag_s = int(lags_map[m]["neutral_raw_nls_lag_s"])
        centers_s = np.arange(nw, dtype=np.float64) * float(C.UPDATE_S) + float(C.WIN_S) / 2.0
        tc = centers_s - float(lag_s)
        a = np.floor(tc - float(C.WIN_S) / 2.0).astype(int)
        b = a + int(C.WIN_S)
        in_ov = (a >= 0) & (b <= int(edf_len_1hz[m]))
        sat = in_ov & (~v1)

        n_in_overlap += int(np.sum(in_ov))
        n_valid += int(np.sum(v1))
        n_imp_sat += int(np.sum(sat))

        locked = IO.load_locked_cache(m)
        mm = np.asarray(locked["minmove"], dtype=bool)
        for grp, mask in (
            ((clean_rp, clean_rhf, clean_g5, clean_g6, clean_g8, clean_g9), v1 & mm),
            ((heavy_rp, heavy_rhf, heavy_g5, heavy_g6, heavy_g8, heavy_g9), v1 & (~mm)),
            ((sat_rp, sat_rhf, sat_g5, sat_g6, sat_g8, sat_g9), sat),
        ):
            if np.any(mask):
                grp[0].append(r_p_by_sess[m][mask])
                grp[1].append(r_hf_by_sess[m][mask])
                grp[2].append(m5_gate_by_sess[m][mask])
                grp[3].append(m6_gate_by_sess[m][mask])
                grp[4].append(m8_gate_by_sess[m][mask])
                grp[5].append(m9_gate_by_sess[m][mask])

        # 1. Impedance-saturated episodes (exact backward compatibility with Stage 5v1: 175 episodes)
        i = 0
        while i < nw:
            if not sat[i]:
                i += 1
                continue
            j = i
            while j < nw and sat[j]:
                j += 1
            dur_w = j - i
            if 2 <= dur_w <= 60:
                pre_idx = [k for k in range(max(0, i - 7), i) if v1[k]]
                post_idx = [k for k in range(j, min(nw, j + 7)) if v1[k]]
                if pre_idx and post_idx:
                    f_pre = float(np.median(r1[pre_idx[-3:]]))
                    f_post = float(np.median(r1[post_idx[:3]]))
                    if abs(f_pre - f_post) <= 15.0:
                        sat_episodes.append(
                            {
                                "measurement": m,
                                "patient_id": IO.patient_id_of(m),
                                "i_start": int(i),
                                "j_end": int(j),
                                "n_windows": int(dur_w),
                                "f_pre_bpm": f_pre,
                                "f_post_bpm": f_post,
                                "post_valid_indices": [k for k in range(j, min(nw, j + 15)) if v1[k]],
                            }
                        )
            i = j

        # 2. Clinically annotated RBM / Care-Intervention / Twin episodes (`annotations.pdf`)
        for aep in CA.extract_annotated_episodes(m):
            # Convert clinical interval [start_s, end_s] (radar clock) to overlapping centered window indices
            idx_hits = np.flatnonzero((centers_s + 15.0 > aep["start_s"]) & (centers_s - 15.0 < aep["end_s"]))
            if idx_hits.size < 2:
                continue
            ii = int(idx_hits[0])
            jj = int(idx_hits[-1]) + 1
            if (jj - ii) > 75:
                continue
            pre_idx = [k for k in range(max(0, ii - 7), ii) if v1[k]]
            post_idx = [k for k in range(jj, min(nw, jj + 7)) if v1[k]]
            if not (pre_idx and post_idx):
                continue
            f_pre = float(np.median(r1[pre_idx[-3:]]))
            f_post = float(np.median(r1[post_idx[:3]]))
            if abs(f_pre - f_post) > 15.0:
                continue
            sat_frac = float(np.mean(sat[ii:jj]))
            ep_rec = {
                "measurement": m,
                "patient_id": IO.patient_id_of(m),
                "i_start": ii,
                "j_end": jj,
                "n_windows": int(jj - ii),
                "start_s": float(aep["start_s"]),
                "end_s": float(aep["end_s"]),
                "sat_frac": sat_frac,
                "f_pre_bpm": f_pre,
                "f_post_bpm": f_post,
                "post_valid_indices": [k for k in range(jj, min(nw, jj + 15)) if v1[k]],
                "categories": list(aep["categories"]),
            }
            ann_episodes_all.append(ep_rec)
            if sat_frac >= 0.50:
                ann_episodes_sat.append(ep_rec)
            elif sat_frac <= 0.10:
                ann_episodes_unsat.append(ep_rec)

    sat_scored = _score_episode_list(sat_episodes, refs_by_sess, preds_by_model)
    ann_all_scored = _score_episode_list(ann_episodes_all, refs_by_sess, preds_by_model)
    ann_sat_scored = _score_episode_list(ann_episodes_sat, refs_by_sess, preds_by_model)
    ann_unsat_scored = _score_episode_list(ann_episodes_unsat, refs_by_sess, preds_by_model)

    def _stratum_gate_stats(grp: tuple[list[np.ndarray], ...]) -> dict[str, float]:
        if not grp[0]:
            return {"n_windows": 0, "mean_r_p": 0.0, "mean_r_hf": 0.0, "mean_g_m5": 1.0, "mean_g_m6": 1.0, "mean_g_m8": 1.0, "mean_g_m9": 1.0}
        return {
            "n_windows": int(sum(x.size for x in grp[0])),
            "mean_r_p": float(np.mean(np.concatenate(grp[0]))),
            "mean_r_hf": float(np.mean(np.concatenate(grp[1]))),
            "mean_g_m5": float(np.mean(np.concatenate(grp[2]))),
            "mean_g_m6": float(np.mean(np.concatenate(grp[3]))),
            "mean_g_m8": float(np.mean(np.concatenate(grp[4]))),
            "mean_g_m9": float(np.mean(np.concatenate(grp[5]))),
        }

    ep_counts_by_sess: dict[str, int] = {}
    for ep in sat_episodes:
        ep_counts_by_sess[ep["measurement"]] = ep_counts_by_sess.get(ep["measurement"], 0) + 1
    rep_sess = max(ep_counts_by_sess.items(), key=lambda kv: (kv[1], kv[0]))[0] if ep_counts_by_sess else "7.3"

    return {
        "dataset_windows": {
            "n_total_windows": int(n_tot_win),
            "n_in_overlap_windows": int(n_in_overlap),
            "n_out_of_overlap_windows": int(n_tot_win - n_in_overlap),
            "n_valid_windows": int(n_valid),
            "n_nonvalid_total_windows": int(n_tot_win - n_valid),
            "n_impedance_saturated_in_overlap_windows": int(n_imp_sat),
            "pct_in_overlap_saturated": float(100.0 * n_imp_sat / max(1, n_in_overlap)),
            "n_bracketed_stable_episodes": int(len(sat_episodes)),
            "n_bracketed_infants": int(sat_scored["n_patients"]),
            "representative_session_for_trace": rep_sess,
        },
        "models": sat_scored["models"],
        "paired_pat_vs_M3b_FS8": sat_scored["paired_pat_vs_M3b_FS8"],
        "paired_pat_vs_M3_R0": sat_scored["paired_pat_vs_M3_R0"],
        "annotated_episodes_benchmark": {
            "all_annotated_bracketed": ann_all_scored,
            "saturated_annotated_episodes": ann_sat_scored,
            "unsaturated_annotated_episodes": ann_unsat_scored,
        },
        "percussive_gate_operating_point": {
            "clean_min_move": _stratum_gate_stats((clean_rp, clean_rhf, clean_g5, clean_g6, clean_g8, clean_g9)),
            "heavy_rbm_valid": _stratum_gate_stats((heavy_rp, heavy_rhf, heavy_g5, heavy_g6, heavy_g8, heavy_g9)),
            "ungated_impedance_saturated": _stratum_gate_stats((sat_rp, sat_rhf, sat_g5, sat_g6, sat_g8, sat_g9)),
        },
        "episodes_summary": [{k: v for k, v in ep.items() if k != "post_valid_indices"} for ep in sat_episodes[:25]],
    }


def _auprc(y_neg: np.ndarray, y_pos: np.ndarray) -> float:
    """Exact rank-based Average Precision Score without sklearn dependency."""
    s_neg = np.asarray(y_neg, dtype=np.float64).ravel()
    s_pos = np.asarray(y_pos, dtype=np.float64).ravel()
    s_neg = s_neg[np.isfinite(s_neg)]
    s_pos = s_pos[np.isfinite(s_pos)]
    if s_neg.size == 0 or s_pos.size == 0:
        return float("nan")
    scores = np.concatenate([s_pos, s_neg])
    labels = np.concatenate([np.ones(s_pos.size, dtype=np.float64), np.zeros(s_neg.size, dtype=np.float64)])
    order = np.argsort(-scores, kind="mergesort")
    lbl_ord = labels[order]
    tp = np.cumsum(lbl_ord)
    ranks = np.arange(1, lbl_ord.size + 1, dtype=np.float64)
    prec = tp / ranks
    return float(np.sum(prec * lbl_ord) / float(s_pos.size))


def _compute_supervised_clinical_triage_benchmark(
    p30_sessions: list[str],
    ann_labels: dict[str, dict[str, Any]],
    in_overlap_map: dict[str, np.ndarray],
    valid_map_1hz: dict[str, np.ndarray],
    sat_rbm_map: dict[str, np.ndarray],
    pause_map: dict[str, np.ndarray],
    masks_heavy: dict[str, np.ndarray],
    r_p_by_sess: dict[str, np.ndarray],
    r_hf_by_sess: dict[str, np.ndarray],
    max_frm_rhf_by_sess: dict[str, np.ndarray],
    u6b_r2e_by_sess: dict[str, np.ndarray],
    decoupled_u_by_sess: dict[str, np.ndarray],
    m8_post_sd_by_sess: dict[str, np.ndarray],
    m9_post_sd_by_sess: dict[str, np.ndarray],
    nmf_rej_count_by_sess: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Benchmark 5C: Clinical annotation crosstab & supervised RBM vs. Quiet / Apnea detection."""
    in_ov = np.concatenate([in_overlap_map[m] for m in p30_sessions])
    val = np.concatenate([valid_map_1hz[m] for m in p30_sessions])[in_ov]
    sat = np.concatenate([sat_rbm_map[m] for m in p30_sessions])[in_ov]
    hvy = np.concatenate([masks_heavy[m] for m in p30_sessions])[in_ov]
    pau = np.concatenate([pause_map[m] for m in p30_sessions])[in_ov]

    def _cat(k: str) -> np.ndarray:
        return np.concatenate([ann_labels[m][k] for m in p30_sessions])[in_ov]

    quiet = _cat("is_clinical_quiet")
    inf_mv = _cat("is_infant_movement")
    voc_pure = _cat("is_pure_vocal_transient")
    care_dir = _cat("is_direct_bedside")
    care_all = _cat("is_care_intervention")
    twin = _cat("is_twin_interference")
    active_rbm = _cat("is_active_rbm")
    active_gt20 = _cat("is_active_rbm_gt20pct")

    def _row(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        n_v = int(np.sum(mask & val))
        n_s = int(np.sum(mask & sat))
        n_vh = int(np.sum(mask & val & hvy))
        return {
            "n_in_overlap": n,
            "pct_of_in_overlap": float(100.0 * n / max(1, in_ov.sum())),
            "n_valid": n_v,
            "n_saturated": n_s,
            "pct_saturated": float(100.0 * n_s / max(1, n)),
            "n_valid_heavy_nmf": n_vh,
            "pct_valid_heavy_nmf": float(100.0 * n_vh / max(1, n_v)),
        }

    crosstab = {
        "n_in_overlap_total": int(np.sum(in_ov)),
        "Clinical_Quiet": _row(quiet),
        "Infant_Movement": _row(inf_mv),
        "Pure_Vocal_Transient": _row(voc_pure),
        "Direct_Bedside_Intervention": _row(care_dir),
        "All_Care_Intervention": _row(care_all),
        "Twin_Interference": _row(twin),
        "Any_Active_Annotated_RBM": _row(active_rbm),
        "Active_Annotated_RBM_ge20pct": _row(active_gt20),
    }

    # Feature bank aligned to in-overlap windows
    feat_bank = {
        "r_P_passband": np.concatenate([r_p_by_sess[m] for m in p30_sessions])[in_ov],
        "r_hf_doppler_3_7p5Hz": np.concatenate([r_hf_by_sess[m] for m in p30_sessions])[in_ov],
        "max_frame_r_hf": np.concatenate([max_frm_rhf_by_sess[m] for m in p30_sessions])[in_ov],
        "r_P_x_r_hf_product": np.concatenate([r_p_by_sess[m] * r_hf_by_sess[m] for m in p30_sessions])[in_ov],
        "NMF_HeavyRBM_flag": np.concatenate([nmf_rej_count_by_sess[m] for m in p30_sessions])[in_ov],
        "U6b_R2e": np.concatenate([u6b_r2e_by_sess[m] for m in p30_sessions])[in_ov],
        "Decoupled_PauseSafe_R2e_DopplerTriage": np.concatenate([decoupled_u_by_sess[m] for m in p30_sessions])[in_ov],
        "Native_M8_DeadZone_PosteriorSD": np.concatenate([m8_post_sd_by_sess[m] / UQ.UNIFORM_GRID_SD_1BPM for m in p30_sessions])[in_ov],
        "Native_M9_Unified_PosteriorSD": np.concatenate([m9_post_sd_by_sess[m] / UQ.UNIFORM_GRID_SD_1BPM for m in p30_sessions])[in_ov],
    }

    tasks = {
        "Active_RBM_ge20pct_vs_Clinical_Quiet": (quiet, active_gt20),
        "Direct_Bedside_Intervention_vs_Clinical_Quiet": (quiet, care_dir),
        "Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s": (val & pau & quiet, active_gt20),
    }
    detection: dict[str, Any] = {}
    for tname, (m_neg, m_pos) in tasks.items():
        tdict: dict[str, Any] = {"n_neg": int(np.sum(m_neg)), "n_pos": int(np.sum(m_pos)), "detectors": {}}
        for fk, arr in feat_bank.items():
            roc = UQ.exact_auroc_and_fpr95(arr[m_neg], arr[m_pos])
            roc["auprc"] = _auprc(arr[m_neg], arr[m_pos])
            tdict["detectors"][fk] = roc
        detection[tname] = tdict

    return {"annotation_vs_saturation_crosstab": crosstab, "supervised_rbm_detection": detection}


def extract_real_nicu_rbm_phase_bank(n_waveforms: int = 14, max_len_samples: int = 256) -> dict[str, Any]:
    """Extract 14 high-energy 16-s NICU RBM phase waveforms strictly from annotated clinical intervals."""
    candidates: list[tuple[float, str, int, list[str], list[str], np.ndarray]] = []
    p30 = IO.get_cohort_sessions("pool30_sync", include_zero_valid=False)
    for m in p30:
        a_eps = CA.extract_annotated_episodes(
            m, include_categories=("infant_movement", "care_intervention"), exclude_ambient_room=True
        )
        if not a_eps:
            continue
        bi, bq = load_radar(m)
        best_for_sess: tuple[float, int, list[str], list[str], np.ndarray] | None = None
        for ep in a_eps:
            mid_s = 0.5 * (float(ep["start_s"]) + float(ep["end_s"]))
            s0 = int(round(mid_s * float(C.FS_RADAR))) - max_len_samples // 2
            s0 = max(0, min(len(bi) - max_len_samples, s0))
            z = csd(bi[s0 : s0 + max_len_samples], bq[s0 : s0 + max_len_samples])
            if float(np.sum(np.abs(z) ** 2)) < 1e-20:
                continue
            ph = np.unwrap(np.angle(z + 1e-12 * np.mean(np.abs(z))))
            b_hp, a_hp = sig.butter(2, 0.15 / (0.5 * C.FS_RADAR), btype="highpass")
            ph_hp = sig.filtfilt(b_hp, a_hp, ph)
            sd_ph = float(np.std(ph_hp))
            if sd_ph > 1e-6:
                energy = float(np.mean(np.abs(np.diff(z)) ** 2))
                if best_for_sess is None or energy > best_for_sess[0]:
                    best_for_sess = (energy, s0, list(ep["categories"]), list(ep["labels"]), (ph_hp / sd_ph).astype(np.float64))
        if best_for_sess is not None:
            candidates.append((best_for_sess[0], m, best_for_sess[1], best_for_sess[2], best_for_sess[3], best_for_sess[4]))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    chosen = candidates[:n_waveforms]
    while len(chosen) < n_waveforms:
        chosen.append(chosen[len(chosen) % len(candidates)])
    waveforms = np.stack([x[5] for x in chosen], axis=0)
    meta = [
        {
            "measurement": x[1],
            "start_sample": int(x[2]),
            "start_s": float(x[2] / float(C.FS_RADAR)),
            "annotation_categories": x[3],
            "annotation_labels": x[4],
            "raw_energy": float(x[0]),
        }
        for x in chosen
    ]
    return {"waveforms": waveforms, "meta": meta}


def _evaluate_phantom_scenario_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Benchmark 5D worker: zero-touch evaluation of all 14 frozen models across SAR x D."""
    scen: str = task["scen"]
    rbm_wf: np.ndarray = task["rbm_wf"]
    frozen: dict[str, Any] = task["frozen"]

    f_nom, amp_mode = E4.parse_scenario_metadata(scen)
    iq_csv = E4.EXT_DIR / scen / f"iq_values_{scen}.csv"
    laser_csv = E4.EXT_DIR / scen / f"laser_{scen}.csv"
    import pandas as pd
    df_iq = pd.read_csv(
        iq_csv, usecols=["%time", "field.I", "field.Q"],
        dtype={"%time": np.int64, "field.I": np.float64, "field.Q": np.float64},
    )
    t_s = (df_iq["%time"].to_numpy(dtype=np.int64) - int(df_iq["%time"].iloc[0])).astype(np.float64) * 1e-9
    i16, q16, _ = E4.decimate_iq_to_16hz(t_s, df_iq["field.I"].to_numpy(), df_iq["field.Q"].to_numpy())
    laser_rate_bpm = float(E4.extract_laser_steady_rate(laser_csv)["laser_f_mid_bpm"])

    s_start = int(120.0 * C.FS_RADAR)
    seg_len = int(120.0 * C.FS_RADAR)
    bi_seg = i16[s_start : s_start + seg_len]
    bq_seg = q16[s_start : s_start + seg_len]
    z_clean = csd(bi_seg, bq_seg)
    sig_phi_resp = float(np.std(np.unwrap(np.angle(z_clean - np.mean(z_clean) + 1e-12))))
    sig_amp_clean = float(np.sqrt(np.mean(np.abs(bandpass(z_clean)) ** 2)))

    w_len = int(C.WIN_SAMPLES)
    hop = int(C.UPDATE_S * C.FS_RADAR)
    win_starts = np.arange(0, seg_len - w_len + 1, hop, dtype=int)
    n_win = int(win_starts.size)
    win_centers_s = (win_starts.astype(np.float64) + 0.5 * float(w_len)) / float(C.FS_RADAR)

    lin_op = R.build_linear_istft_kaiser_fft_operator()
    m2b = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    m2b.theta = np.asarray(frozen["m2b_full_theta"], dtype=np.float64)
    fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    fs8.theta = np.asarray(frozen["r2e_full_theta"], dtype=np.float64)
    m1b = R.FrameDopplerHPSSReadout()
    m1b.theta = np.asarray(frozen["m1b_full_theta"], dtype=np.float64)
    m4 = R.DifferentiableMultiScaleHPSSReadout()
    m4.psi = np.asarray(frozen["m4_full_psi"], dtype=np.float64)
    m5 = R.PercussiveGatedDiffHMM(joint_ms_hpss=False, decoder="causal_forward")
    m5.params = np.asarray(frozen["m5_full_params"], dtype=np.float64)
    m6 = R.PercussiveGatedDiffHMM(joint_ms_hpss=True, decoder="causal_forward")
    m6.params = np.asarray(frozen["m6_full_params"], dtype=np.float64)
    m7 = R.Stage5v2RBMHMM(mode="agile_dual_horizon", decoder="causal_forward")
    m7.params = np.asarray(frozen["m7_full_params"], dtype=np.float64)
    m8 = R.Stage5v2RBMHMM(mode="deadzone_doppler_coast", decoder="causal_forward")
    m8.params = np.asarray(frozen["m8_full_params"], dtype=np.float64)
    m9 = R.Stage5v2RBMHMM(mode="unified_two_stage", decoder="causal_forward")
    m9.params = np.asarray(frozen["m9_full_params"], dtype=np.float64)

    def _run_trace_models(bi_tr: np.ndarray, bq_tr: np.ndarray) -> dict[str, np.ndarray]:
        phi_h0 = np.empty((n_win, VT.BR_GRID_1BPM.size, D.N_SAL_CHANNELS), dtype=np.float64)
        phi_nmf = np.empty((n_win, VT.BR_GRID_1BPM.size, 3), dtype=np.float64)
        est_m0 = np.empty(n_win, dtype=np.float64)
        est_m1 = np.empty(n_win, dtype=np.float64)
        est_m1c = np.empty(n_win, dtype=np.float64)
        est_m2 = np.empty(n_win, dtype=np.float64)
        est_m3 = np.empty(n_win, dtype=np.float64)
        banks, v2s = [], []
        for idx, s0 in enumerate(win_starts):
            bw_i, bw_q = bi_tr[s0 : s0 + w_len], bq_tr[s0 : s0 + w_len]
            xc = csd(bw_i, bw_q)
            dr = bandpass(xc)
            est_m0[idx] = float(nls_estimate(dr, autocorr_coarse(dr))[0])
            est_m1[idx], _ = R.subwindow_velocity_gate_nls(bw_i, bw_q)
            est_m1c[idx], _ = R.robust_phase_vel_huber_nls(bw_i, bw_q)

            rbm_n = mitigate_nmf(dr)
            dh_n = bandpass(rbm_n["x_hat"])
            fc_n = autocorr_coarse(dh_n)
            est_m2[idx] = float(nls_estimate(dh_n, fc_n)[0])
            phi_nmf[idx] = D.extract_salience_features_window(dr, dh_n, fc_n, VT.BR_GRID_1BPM)[:, list(D.FILTERSAFE_CH_IDX)]

            dh_h = bandpass(mitigate_hpss(dr)["x_hat"])
            fc_h = autocorr_coarse(dh_h)
            est_m3[idx] = float(nls_estimate(dh_h, fc_h)[0])
            phi_h0[idx] = D.extract_salience_features_window(dr, dh_h, fc_h, VT.BR_GRID_1BPM)

            v2 = R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3)
            banks.append(v2["bank"])
            v2s.append(v2)

        sb = {
            "X_band_eq_flat": np.stack([b["X_band_eq"].ravel() for b in banks], axis=0),
            "U_scales": np.stack([b["U_scales"] for b in banks], axis=0),
            "r_p_frame": np.stack([b["r_p_frame"] for b in banks], axis=0),
            "r_p_win_seq": np.array([b["r_p_win"] for b in banks], dtype=np.float64),
            "r_hf_win_seq": np.array([b["r_hf_win"] for b in banks], dtype=np.float64),
            "r_hf_frame": np.stack([x["r_hf_frame"] for x in v2s], axis=0),
            "r_hf_lead": np.array([x["r_hf_lead"] for x in v2s], dtype=np.float64),
            "r_hf_trail": np.array([x["r_hf_trail"] for x in v2s], dtype=np.float64),
            "C_pos": np.stack([x["C_pos"] for x in v2s], axis=0),
            "C_neg": np.stack([x["C_neg"] for x in v2s], axis=0),
            "phi_agile12_ch0": np.stack([x["phi_agile12_ch0"] for x in v2s], axis=0),
            "phi_h0_fs": np.ascontiguousarray(phi_h0[:, :, list(D.FILTERSAFE_CH_IDX)], dtype=np.float64),
        }
        return {
            "M0_Raw_CSD_NLS": est_m0,
            "M1_SubWin_VelGate_NLS": est_m1,
            "M1c_Robust_PhaseVel_Huber_NLS": est_m1c,
            "M2_Beltrao_NMF_NLS": est_m2,
            "M2b_Beltrao_NMF_FS8": m2b.predict_session(_pad_phi3_to_phi6(phi_nmf))["est_mmse"],
            "M3_Fixed_HPSS_NLS": est_m3,
            "M3b_Fixed_HPSS_FS8": fs8.predict_session(phi_h0)["est_mmse"],
            "M1b_FrameDoppler_HPSS_NLS": m1b.predict_session_nls(sb, lin_op),
            "M4_Diff_MS_HPSS_NLS": m4.predict_session_nls(sb, lin_op),
            "M5_Fixed_HPSS_Coasting_FS9": m5.predict_session(sb)["est_mmse"],
            "M6_Joint_DiffMSHPSS_Coasting_FS14": m6.predict_session(sb, lin_op=lin_op)["est_mmse"],
            "M7_DualHorizon_Agile_FS8": m7.predict_session(sb)["est_mmse"],
            "M8_DeadZone_DopplerCoast_FS11": m8.predict_session(sb)["est_mmse"],
            "M9_Unified_FrameDoppler_Agile_DZCoast14": m9.predict_session(sb, lin_op=lin_op)["est_mmse"],
        }

    clean_preds = _run_trace_models(bi_seg, bq_seg)
    clean_rmse = {k: float(np.sqrt(np.mean((clean_preds[k] - laser_rate_bpm) ** 2))) for k in MODEL_ORDER}

    grid_res: dict[str, dict[str, Any]] = {}
    add_control: dict[str, Any] = {}
    for dur_s in BURST_DUR_GRID_S:
        n_b = int(round(dur_s * C.FS_RADAR))
        tuk = sig.windows.tukey(n_b, alpha=0.30)
        wf_rs = np.interp(np.linspace(0.0, 1.0, n_b), np.linspace(0.0, 1.0, rbm_wf.size), rbm_wf)
        burst_unit = tuk * wf_rs
        burst_unit /= max(1e-9, float(np.std(burst_unit[n_b // 6 : -n_b // 6])))

        phi_burst = np.zeros(seg_len, dtype=np.float64)
        burst_sample_mask = np.zeros(seg_len, dtype=bool)
        burst_ends: list[float] = []
        for center_s in (40.0, 90.0):
            c_idx = int(round(center_s * C.FS_RADAR))
            a = c_idx - n_b // 2
            b = a + n_b
            phi_burst[a:b] += burst_unit
            burst_sample_mask[a:b] = True
            burst_ends.append(float(b) / float(C.FS_RADAR))

        win_has_burst = np.array([bool(np.any(burst_sample_mask[s0 : s0 + w_len])) for s0 in win_starts], dtype=bool)

        for sar_db in SAR_DB_GRID:
            alpha_sar = sig_phi_resp * (10.0 ** (-float(sar_db) / 20.0))
            z_hyb = z_clean * np.exp(1j * alpha_sar * phi_burst)
            preds = _run_trace_models(z_hyb.real, z_hyb.imag)

            cell_key = f"D{int(dur_s)}s__SAR{int(sar_db):+d}dB"
            cell_dict: dict[str, Any] = {}
            for k in MODEL_ORDER:
                err = preds[k] - laser_rate_bpm
                # Post-burst recovery after bursts end (window end time after burst_end -> err <= 2.0 bpm)
                rec_times = []
                for be in burst_ends:
                    # Windows ending at or right after burst end (tc + 15 >= be and <= be + 30)
                    cand_idx = np.flatnonzero((win_centers_s + 15.0 >= be) & (win_centers_s + 15.0 <= be + 30.0))
                    rec_s = 30.0
                    for ci in cand_idx:
                        if abs(float(err[ci])) <= 2.0:
                            rec_s = max(0.0, float(win_centers_s[ci] + 15.0 - be))
                            break
                    rec_times.append(rec_s)
                cell_dict[k] = {
                    "rmse_all": float(np.sqrt(np.mean(err ** 2))),
                    "rmse_burst_wins": float(np.sqrt(np.mean(err[win_has_burst] ** 2))) if np.any(win_has_burst) else 0.0,
                    "rmse_clean_wins": float(np.sqrt(np.mean(err[~win_has_burst] ** 2))) if np.any(~win_has_burst) else 0.0,
                    "peak_abs_err": float(np.max(np.abs(err))),
                    "gross_gt5_pct": float(100.0 * np.mean(np.abs(err) > 5.0)),
                    "post_burst_recovery_le2bpm_s": float(np.mean(rec_times)),
                }
            grid_res[cell_key] = cell_dict

            if abs(float(dur_s) - 8.0) < 1e-6 and abs(float(sar_db) + 15.0) < 1e-6:
                add_scale = sig_amp_clean * (10.0 ** (15.0 / 20.0))
                z_add = z_clean + add_scale * (phi_burst * np.exp(1j * 0.7))
                preds_add = _run_trace_models(z_add.real, z_add.imag)
                add_control = {
                    k: {
                        "additive_rmse_all": float(np.sqrt(np.mean((preds_add[k] - laser_rate_bpm) ** 2))),
                        "multiplicative_rmse_all": cell_dict[k]["rmse_all"],
                    }
                    for k in MODEL_ORDER
                }

    return {
        "scenario": scen,
        "f_nom_bpm": float(f_nom),
        "amp_mode": amp_mode,
        "laser_rate_bpm": laser_rate_bpm,
        "clean_phantom_rmse": clean_rmse,
        "grid_cells": grid_res,
        "additive_vs_multiplicative_m15db_8s": add_control,
    }


def _model_param_summary(folds: list[dict[str, Any]], full_obj: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, fkey, full_key in (
        ("M5_Fixed_HPSS_Coasting_FS9", "m5_interp", "m5_full_interp"),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "m6_interp", "m6_full_interp"),
        ("M7_DualHorizon_Agile_FS8", "m7_interp", "m7_full_interp"),
        ("M8_DeadZone_DopplerCoast_FS11", "m8_interp", "m8_full_interp"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "m9_interp", "m9_full_interp"),
    ):
        names = list(folds[0][fkey].keys())
        out[key] = {
            nm: {
                "lopo_mean": float(np.mean([float(f[fkey][nm]) for f in folds])),
                "lopo_sd": float(np.std([float(f[fkey][nm]) for f in folds], ddof=1)),
                "lopo_min": float(np.min([float(f[fkey][nm]) for f in folds])),
                "lopo_max": float(np.max([float(f[fkey][nm]) for f in folds])),
                "full_cohort_k11": float(full_obj[full_key][nm]),
            }
            for nm in names
        }
    m4_folds = np.stack([f["m4_psi"] for f in folds], axis=0)
    m4_names = ("gamma_1_short_5x15", "gamma_2_nom_7x21", "gamma_3_long_13x31", "beta_M_margin", "kappa_frm_gate")
    out["M4_Diff_MS_HPSS_NLS"] = {
        nm: {
            "lopo_mean": float(np.mean(m4_folds[:, j])),
            "lopo_sd": float(np.std(m4_folds[:, j], ddof=1)),
            "lopo_min": float(np.min(m4_folds[:, j])),
            "lopo_max": float(np.max(m4_folds[:, j])),
            "full_cohort_k11": float(full_obj["m4_full_psi"][j]),
        }
        for j, nm in enumerate(m4_names)
    }
    m1b_folds = np.stack([f["m1b_theta"] for f in folds], axis=0)
    out["M1b_FrameDoppler_HPSS_NLS"] = {
        nm: {
            "lopo_mean": float(np.mean(m1b_folds[:, j])),
            "lopo_sd": float(np.std(m1b_folds[:, j], ddof=1)),
            "lopo_min": float(np.min(m1b_folds[:, j])),
            "lopo_max": float(np.max(m1b_folds[:, j])),
            "full_cohort_k11": float(full_obj["m1b_full_theta"][j]),
        }
        for j, nm in enumerate(("lambda_hf", "tau_hf"))
    }
    return out


def _compute_stage5_triage_bundle(
    p30_sessions: list[str],
    r_p_by_sess: dict[str, np.ndarray],
    r_hf_by_sess: dict[str, np.ndarray],
    m5_post_sd_by_sess: dict[str, np.ndarray],
    m6_post_sd_by_sess: dict[str, np.ndarray],
    m8_post_sd_by_sess: dict[str, np.ndarray],
    m9_post_sd_by_sess: dict[str, np.ndarray],
    phi_h0_ch0_by_sess: dict[str, np.ndarray],
    m6_phi_ch0_by_sess: dict[str, np.ndarray],
    valid_map_1hz: dict[str, np.ndarray],
    pause_map: dict[str, np.ndarray],
    sat_rbm_map: dict[str, np.ndarray],
    heavy_rbm_map: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Compute decoupled pause-safe Doppler triage + naive M5/M6 + native M8/M9 Dead-Zone posterior triage."""
    triage_decoupled: dict[str, dict[str, np.ndarray]] = {}
    triage_prod: dict[str, dict[str, np.ndarray]] = {}
    triage_m5_naive: dict[str, dict[str, np.ndarray]] = {}
    triage_m6_naive: dict[str, dict[str, np.ndarray]] = {}
    triage_m8_native: dict[str, dict[str, np.ndarray]] = {}
    triage_m9_native: dict[str, dict[str, np.ndarray]] = {}
    u6b_r2e_by_sess: dict[str, np.ndarray] = {}

    with np.load(STAGE3_UNC_ARCHIVE, allow_pickle=False) as s3_npz:
        for m in p30_sessions:
            u6b_r2e = s3_npz[f"u__R2e_Causal_DiffHMM_FilterSafe8__U6b_ZeroTuned_Geometric_SQI__{m}"].astype(np.float64)
            u6b_r2e_by_sess[m] = u6b_r2e
            h_mix_5 = UQ.causal_temporal_spectral_entropy(
                _pad_phi3_to_phi6(np.stack([phi_h0_ch0_by_sess[m]] * 3, axis=-1)), history_hops=3
            )
            h_mix_6 = UQ.causal_temporal_spectral_entropy(
                _pad_phi3_to_phi6(np.stack([m6_phi_ch0_by_sess[m]] * 3, axis=-1)), history_hops=3
            )
            b_ood_5 = np.clip((h_mix_5 - 0.90) / 0.10, 0.0, 1.0)
            b_ood_6 = np.clip((h_mix_6 - 0.90) / 0.10, 0.0, 1.0)

            triage_decoupled[m] = R.compute_decoupled_pause_safe_triage(
                r_p_by_sess[m], r_hf_by_sess[m], u6b_r2e, b_ood_5, tau_perc_hf=0.025
            )
            triage_prod[m] = {
                "u_rbm_triage": np.clip(r_p_by_sess[m] * r_hf_by_sess[m], 0.0, 1.0),
                "state_id": triage_decoupled[m]["state_id"],
            }
            u2_m5 = np.clip(m5_post_sd_by_sess[m] / UQ.UNIFORM_GRID_SD_1BPM, 0.0, 1.0)
            u2_m6 = np.clip(m6_post_sd_by_sess[m] / UQ.UNIFORM_GRID_SD_1BPM, 0.0, 1.0)
            u2_m8 = np.clip(m8_post_sd_by_sess[m] / UQ.UNIFORM_GRID_SD_1BPM, 0.0, 1.0)
            u2_m9 = np.clip(m9_post_sd_by_sess[m] / UQ.UNIFORM_GRID_SD_1BPM, 0.0, 1.0)
            triage_m5_naive[m] = R.compute_rbm_aware_triage_scores(r_p_by_sess[m], r_hf_by_sess[m], u2_m5, b_ood_5, tau_perc_hf=0.025)
            triage_m6_naive[m] = R.compute_rbm_aware_triage_scores(r_p_by_sess[m], r_hf_by_sess[m], u2_m6, b_ood_6, tau_perc_hf=0.025)
            triage_m8_native[m] = R.compute_rbm_aware_triage_scores(r_p_by_sess[m], r_hf_by_sess[m], u2_m8, b_ood_5, tau_perc_hf=0.025)
            triage_m9_native[m] = R.compute_rbm_aware_triage_scores(r_p_by_sess[m], r_hf_by_sess[m], u2_m9, b_ood_5, tau_perc_hf=0.025)

    triage_eval = {
        "Decoupled_PauseSafe_R2e_DopplerTriage": R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, triage_decoupled, valid_map_1hz, pause_map, sat_rbm_map, heavy_rbm_map
        ),
        "Standalone_DopplerPercussive_Product": R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, triage_prod, valid_map_1hz, pause_map, sat_rbm_map, heavy_rbm_map
        ),
        "Native_M8_DeadZone_Posterior_Triage": R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, triage_m8_native, valid_map_1hz, pause_map, sat_rbm_map, heavy_rbm_map
        ),
        "Native_M9_Unified_Posterior_Triage": R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, triage_m9_native, valid_map_1hz, pause_map, sat_rbm_map, heavy_rbm_map
        ),
        "Naive_M5_Coasting_Posterior_Warning": R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, triage_m5_naive, valid_map_1hz, pause_map, sat_rbm_map, heavy_rbm_map
        ),
        "Naive_M6_Coasting_Posterior_Warning": R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, triage_m6_naive, valid_map_1hz, pause_map, sat_rbm_map, heavy_rbm_map
        ),
    }
    return triage_eval, triage_decoupled, triage_m5_naive, triage_m6_naive, u6b_r2e_by_sess


def _write_stage5_markdown_report(payload: dict[str, Any]) -> None:
    lines = [
        "# Stage 5v2 (`EXP-5`) Random Body Movement Mitigation Report",
        "",
        f"- **Schema:** `{payload['schema_version']}`",
        f"- **Git Head:** `{payload['git_head']['head_commit']}` | Python `{payload['git_head']['python_version']}`",
        f"- **Total Runtime:** `{payload['total_runtime_s']:.1f} s`",
        "",
        "## Benchmark 5A: NMF-Stratified & Clinical-Annotation-Stratified NICU LOPO (`pool30_sync`, K=11, S=28)",
        "",
        "| Model | `All 1Hz` Sess | `Heavy-RBM` 1Hz Sess | `Infant_Move` 1Hz Sess | `Care_Interv` 1Hz Sess | `Quiet` 1Hz Sess |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    b5a = payload["benchmark_5a_stratified_nicu_lopo"]
    st = b5a["strata"]
    ca = b5a["clinical_annotation_strata"]
    for k in MODEL_ORDER:
        a1 = st["all_valid"]["br_1hz_30s"]["methods"][k]["rmse_sess"]
        h1 = st["heavy_rbm"]["br_1hz_30s"]["methods"][k]["rmse_sess"]
        im = ca["Infant_Movement"]["br_1hz_30s"]["methods"][k]["rmse_sess"]
        ci = ca["Care_Intervention"]["br_1hz_30s"]["methods"][k]["rmse_sess"]
        cq = ca["Clinical_Quiet"]["br_1hz_30s"]["methods"][k]["rmse_sess"]
        lines.append(f"| `{k}` | {a1:.4f} | {h1:.4f} | {im:.4f} | {ci:.4f} | {cq:.4f} |")

    lines.extend([
        "",
        "## Benchmark 5B: Saturated Bursts (`175` eps) & Annotated Clinical Episodes",
        "",
        "| Model | Sat Burst RMS | Sat `>15%` | Sat Rec5s | Ann-All RMS | Ann-Unsat RMS | Clean Phantom RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    b5b = payload["benchmark_5b_ungated_rbm_and_triage"]
    ann_all = b5b["annotated_episodes_benchmark"]["all_annotated_bracketed"]["models"]
    ann_unsat = b5b["annotated_episodes_benchmark"]["unsaturated_annotated_episodes"]["models"]
    c5d = payload["benchmark_5c_nonlinear_rf_phase_phantom"]["clean_phantom_zero_touch_rmse_bpm"]
    for k in MODEL_ORDER:
        mm = b5b["models"][k]
        aa = ann_all.get(k, {}).get("burst_excursion_rms_ep_mean_bpm", float("nan"))
        au = ann_unsat.get(k, {}).get("burst_excursion_rms_ep_mean_bpm", float("nan"))
        lines.append(
            f"| `{k}` | {mm['burst_excursion_rms_ep_mean_bpm']:.4f} | {mm['burst_gross_gt15_pct']:.2f}% | "
            f"{mm['post_burst_recovery_le5bpm_s']:.2f}s | {aa:.4f} | {au:.4f} | {c5d[k]:.4f} |"
        )
    IO.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="EXP-5 Stage 5v2 Random Body Movement Mitigation")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--refit-all", action="store_true", help="Refit M2b/M4/M5/M6 from scratch instead of reusing Stage 5v1 frozen parameters.")
    args = parser.parse_args()

    print("[EXP-5v2] Verifying frozen baseline caches & clinical annotation protocol parity...")
    IO.verify_all_baseline_caches()
    ann_summary = CA.summarize_cohort_annotations()
    print(
        f"[EXP-5v2] Digitized annotations.pdf: {ann_summary['n_sessions']} sessions, "
        f"{ann_summary['total_events']} events ({ann_summary['total_interventions']} interventions, "
        f"{ann_summary['total_transients']} transients), protocol_parity={ann_summary['protocol_parity']}"
    )
    rbm_sha = IO.sha256_file(RBM_MODULE_PATH)

    p30_sessions = IO.get_cohort_sessions("pool30_sync", include_zero_valid=False)
    lags_map = IO.load_locked_neutral_lags()

    w_sess = max(1, int(args.workers))
    print(f"[EXP-5v2] Preparing Stage 5v1+v2 feature caches for {len(p30_sessions)} sessions (workers={w_sess}, spawn)...")
    tasks_s5 = [(m, rbm_sha, bool(args.force_cache)) for m in p30_sessions]
    if w_sess > 1:
        with ProcessPoolExecutor(max_workers=w_sess, mp_context=mp.get_context("spawn")) as ex:
            timings = list(ex.map(_extract_session_v1_and_v2_worker, tasks_s5))
    else:
        timings = [_extract_session_v1_and_v2_worker(t) for t in tasks_s5]

    mean_timing = {
        "ms_per_win_diff_ms_hpss": float(np.mean([t["ms_per_win_diff_ms_hpss"] for t in timings])),
        "ms_per_win_fixed_hpss": float(np.mean([t["ms_per_win_fixed_hpss"] for t in timings])),
        "ms_per_win_beltrao_nmf": float(np.mean([t["ms_per_win_beltrao_nmf"] for t in timings])),
        "ms_per_win_velgate": float(np.mean([t["ms_per_win_velgate"] for t in timings])),
        "ms_per_win_huber_vel": float(np.mean([t["ms_per_win_huber_vel"] for t in timings])),
        "ms_per_win_frame_doppler": float(np.mean([t["ms_per_win_frame_doppler"] for t in timings])),
        "speedup_hpss_vs_nmf_live": float(np.mean([t["ms_per_win_beltrao_nmf"] for t in timings]) / np.mean([t["ms_per_win_fixed_hpss"] for t in timings])),
        "speedup_ms_hpss_vs_nmf_live": float(np.mean([t["ms_per_win_beltrao_nmf"] for t in timings]) / np.mean([t["ms_per_win_diff_ms_hpss"] for t in timings])),
        "speedup_huber_vel_vs_nmf": float(np.mean([t["ms_per_win_beltrao_nmf"] for t in timings]) / np.mean([t["ms_per_win_huber_vel"] for t in timings])),
    }
    print(
        f"[EXP-5v2] Timing ms/win: NMF={mean_timing['ms_per_win_beltrao_nmf']:.2f}, "
        f"Fixed-HPSS={mean_timing['ms_per_win_fixed_hpss']:.2f}, "
        f"HuberVel={mean_timing['ms_per_win_huber_vel']:.2f}, "
        f"FrameDoppler={mean_timing['ms_per_win_frame_doppler']:.2f}."
    )

    refs_by_sess: dict[str, dict[str, Any]] = {}
    ref_1hz_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ref_tla_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    masks_all: dict[str, np.ndarray] = {}
    masks_heavy: dict[str, np.ndarray] = {}
    masks_minmove: dict[str, np.ndarray] = {}
    pause_map: dict[str, np.ndarray] = {}
    edf_len_1hz: dict[str, int] = {}
    in_overlap_map: dict[str, np.ndarray] = {}
    ann_labels: dict[str, dict[str, Any]] = {}
    nmf_rej_count_by_sess: dict[str, np.ndarray] = {}

    preds_by_model: dict[str, dict[str, np.ndarray]] = {k: {} for k in MODEL_ORDER}
    r_p_by_sess: dict[str, np.ndarray] = {}
    r_hf_by_sess: dict[str, np.ndarray] = {}
    max_frm_rhf_by_sess: dict[str, np.ndarray] = {}
    phi_h0_ch0_by_sess: dict[str, np.ndarray] = {}

    s2_preds_npz = np.load(STAGE2_PRED_ARCHIVE, allow_pickle=False)
    for m in p30_sessions:
        c = IO.load_locked_cache(m)
        nw = int(len(c["ref"]))
        lag_s = int(lags_map[m]["neutral_raw_nls_lag_s"])
        ext = E3._fast_extract_all_refs_and_pauses(m, nw, lag_s)
        refs_by_sess[m] = ext
        r1, v1 = ext["br_1hz_30s"]
        ref_1hz_map[m] = (r1, v1)
        ref_tla_map[m] = ext["br_trig_bpm_lag_aligned"]
        pause_map[m] = np.asarray(ext["pause_gt5s_mask"], dtype=bool)
        edf_len_1hz[m] = int(len(EDFX.load_edf_recording(m).resp_rate_1hz))

        tc_edf = (np.arange(nw, dtype=np.float64) * 2.0 + 15.0) - float(lag_s)
        a_ov = np.floor(tc_edf - 15.0).astype(int)
        in_overlap_map[m] = (a_ov >= 0) & ((a_ov + 30) <= edf_len_1hz[m])
        ann_labels[m] = CA.label_session_windows(m, nw)

        mm = np.asarray(c["minmove"], dtype=bool)
        masks_all[m] = np.ones(nw, dtype=bool)
        masks_heavy[m] = ~mm
        masks_minmove[m] = mm
        nmf_rej_count_by_sess[m] = (~mm).astype(np.float64)

        preds_by_model["M0_Raw_CSD_NLS"][m] = np.asarray(c["est_nls"], dtype=np.float64)
        preds_by_model["M2_Beltrao_NMF_NLS"][m] = np.asarray(c["est"], dtype=np.float64)
        preds_by_model["M3_Fixed_HPSS_NLS"][m] = np.asarray(c["est_hpss"], dtype=np.float64)
        preds_by_model["M3b_Fixed_HPSS_FS8"][m] = np.asarray(s2_preds_npz[f"pred__R2e_Causal_DiffHMM_FilterSafe8__{m}"], dtype=np.float64)

        with np.load(CACHE_DIR / f"{m}.npz", allow_pickle=False) as z5:
            preds_by_model["M1_SubWin_VelGate_NLS"][m] = z5["est_velgate"].astype(np.float64)
            r_p_by_sess[m] = z5["r_p_win"].astype(np.float64)
            r_hf_by_sess[m] = z5["r_hf_win"].astype(np.float64)
        with np.load(CACHE_V2_DIR / f"{m}.npz", allow_pickle=False) as z5v2:
            preds_by_model["M1c_Robust_PhaseVel_Huber_NLS"][m] = z5v2["est_huber_vel"].astype(np.float64)
            max_frm_rhf_by_sess[m] = np.max(z5v2["r_hf_frame"].astype(np.float64), axis=1)
        with np.load(STAGE2_SAL_DIR / f"{m}.npz", allow_pickle=False) as z2:
            phi_h0_ch0_by_sess[m] = z2["phi_h0"][:, :, 0].astype(np.float64)

    # Optionally load frozen Stage 5v1 M2b/M4/M5/M6 fold & full params so M4/M5/M6 retain bit-exact Stage 5v1 LOPO weights
    v1_folds_by_idx: list[dict[str, Any] | None] = [None] * 11
    v1_full_params: dict[str, np.ndarray] | None = None
    if (not args.refit_all) and FROZEN_STAGE5_ARCHIVE.exists():
        with np.load(FROZEN_STAGE5_ARCHIVE, allow_pickle=False) as zf5:
            if all(k in zf5.files for k in ("lopo_m2b_thetas", "lopo_m4_psis", "lopo_m5_params", "lopo_m6_params", "m5_full_params", "m6_full_params")):
                for fi in range(11):
                    v1_folds_by_idx[fi] = {
                        "m2b_theta": zf5["lopo_m2b_thetas"][fi].copy(),
                        "m4_psi": zf5["lopo_m4_psis"][fi].copy(),
                        "m5_params": zf5["lopo_m5_params"][fi].copy(),
                        "m6_params": zf5["lopo_m6_params"][fi].copy(),
                    }
                v1_full_params = {
                    "m2b_full_theta": zf5["m2b_full_theta"].copy(),
                    "m4_full_psi": zf5["m4_full_psi"].copy(),
                    "m5_full_params": zf5["m5_full_params"].copy(),
                    "m6_full_params": zf5["m6_full_params"].copy(),
                }
                print("[EXP-5v2] Loaded frozen Stage 5v1 LOPO/K=11 weights for M2b/M4/M5/M6 (0.0 bpm continuity).")

    folds = list(IO.iter_lopo_folds("pool30_sync"))
    fold_tasks = [
        {
            "patient_id": f.patient_id,
            "train_ms": list(f.train_sessions),
            "test_ms": list(f.test_sessions),
            "ref_1hz_map": ref_1hz_map,
            "v1_fold": v1_folds_by_idx[fi],
        }
        for fi, f in enumerate(folds)
    ]
    w_lopo = min(2, w_sess)
    print(f"[EXP-5v2] Running {len(folds)}-fold LOPO (training M1b/M7/M8/M9; eval M2b..M9) with workers={w_lopo} (spawn)...")
    if w_lopo > 1:
        with ProcessPoolExecutor(max_workers=w_lopo, mp_context=mp.get_context("spawn")) as ex:
            fold_res = list(ex.map(_fit_eval_stage5_fold_worker, fold_tasks))
    else:
        fold_res = [_fit_eval_stage5_fold_worker(t) for t in fold_tasks]

    post_sd_maps: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("M5", "M6", "M8", "M9")}
    gate_maps: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("M5", "M6", "M8", "M9")}
    phi_ch0_maps: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("M6", "M8", "M9")}
    alpha_ag_maps: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("M7", "M9")}

    learned_models = (
        "M2b_Beltrao_NMF_FS8", "M1b_FrameDoppler_HPSS_NLS", "M4_Diff_MS_HPSS_NLS",
        "M5_Fixed_HPSS_Coasting_FS9", "M6_Joint_DiffMSHPSS_Coasting_FS14",
        "M7_DualHorizon_Agile_FS8", "M8_DeadZone_DopplerCoast_FS11",
        "M9_Unified_FrameDoppler_Agile_DZCoast14",
    )
    for fr in fold_res:
        for k in learned_models:
            preds_by_model[k].update(fr["preds"][k])
        for mk in ("M5", "M6", "M8", "M9"):
            post_sd_maps[mk].update(fr["preds"][f"{mk}_post_sd"])
            gate_maps[mk].update(fr["preds"][f"{mk}_g_gate"])
        for mk in ("M6", "M8", "M9"):
            phi_ch0_maps[mk].update(fr["preds"][f"{mk}_phi_ch0"])
        for mk in ("M7", "M9"):
            alpha_ag_maps[mk].update(fr["preds"][f"{mk}_alpha_agile"])

    # Full-cohort (K=11) refit for zero-touch Benchmark 5D
    print("[EXP-5v2] Fitting full-cohort (K=11) frozen Stage 5v2 models (M1b/M7/M8/M9)...")
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    full_bank = [
        _load_session_bank_entry(m, *ref_1hz_map[m], load_ms_tensors=(v1_full_params is None), c_dtype=np.complex64)
        for m in p30_sessions
    ]

    m2b_full = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    m4_full = R.DifferentiableMultiScaleHPSSReadout(grid_bpm=VT.BR_GRID_1BPM)
    m5_full = R.PercussiveGatedDiffHMM(joint_ms_hpss=False, decoder="causal_forward")
    m6_full = R.PercussiveGatedDiffHMM(joint_ms_hpss=True, decoder="causal_forward")
    if v1_full_params is not None:
        m2b_full.theta = v1_full_params["m2b_full_theta"]
        m4_full.psi = v1_full_params["m4_full_psi"]
        m5_full.params = v1_full_params["m5_full_params"]
        m6_full.params = v1_full_params["m6_full_params"]
    else:
        m2b_full.fit([(_pad_phi3_to_phi6(sb["phi_nmf_fs"]), sb["ref_seq"], sb["valid_mask"]) for sb in full_bank], maxiter=55)
        m4_full.fit(full_bank, lin_op, maxiter=35)
        m5_full.fit(full_bank, lin_op=None, maxiter=50)
        m6_full.params[:9] = m5_full.params.copy()
        m6_full.params[9:14] = R.PSI0_LOCKED_HPSS.copy()
        m6_full.fit(full_bank, lin_op=lin_op, maxiter=25)

    m1b_full = R.FrameDopplerHPSSReadout(grid_bpm=VT.BR_GRID_1BPM).fit(full_bank, lin_op, maxiter=35)
    m7_full = R.Stage5v2RBMHMM(mode="agile_dual_horizon", decoder="causal_forward").fit(full_bank, lin_op=None, maxiter=40)
    m8_full = R.Stage5v2RBMHMM(mode="deadzone_doppler_coast", decoder="causal_forward").fit(full_bank, lin_op=None, maxiter=40)
    m9_full = R.Stage5v2RBMHMM(mode="unified_two_stage", decoder="causal_forward")
    m9_full.params[:11] = m8_full.params.copy()
    m9_full.params[11:13] = m1b_full.theta.copy()
    m9_full.params[13] = float(m7_full.params[8])
    m9_full.fit(full_bank, lin_op=lin_op, maxiter=30)
    m9_full.params[11:13] = m1b_full.theta.copy()
    m9_full.params[13] = float(m7_full.params[8])
    m9_full.fit(full_bank, lin_op=lin_op, maxiter=50)

    with np.load(E4.FROZEN_STAGE4_ARCHIVE, allow_pickle=False) as zf4:
        r2e_full_theta = zf4["r2e_full_refit_theta"].copy()

    frozen_dict = {
        "m2b_full_theta": m2b_full.theta.copy(),
        "r2e_full_theta": r2e_full_theta,
        "m1b_full_theta": m1b_full.theta.copy(),
        "m4_full_psi": m4_full.psi.copy(),
        "m5_full_params": m5_full.params.copy(),
        "m6_full_params": m6_full.params.copy(),
        "m7_full_params": m7_full.params.copy(),
        "m8_full_params": m8_full.params.copy(),
        "m9_full_params": m9_full.params.copy(),
        "m5_full_interp": m5_full.interpretable_params(),
        "m6_full_interp": m6_full.interpretable_params(),
        "m7_full_interp": m7_full.interpretable_params(),
        "m8_full_interp": m8_full.interpretable_params(),
        "m9_full_interp": m9_full.interpretable_params(),
    }
    param_summary = _model_param_summary(fold_res, frozen_dict)
    print(
        f"[EXP-5v2] K=11 params: M8 (eta_dop={m8_full.params[8]:.3f}, tau_dop={m8_full.params[9]:.4f}, eta_p={m8_full.params[10]:.3f}); "
        f"M9 (eta_dop={m9_full.params[8]:.3f}, lam_hf={m9_full.params[11]:.2f}, tau_hf={m9_full.params[12]:.4f}, rho_ag={m9_full.params[13]:.3f})"
    )

    # Benchmark 5A: NMF-Stratified + Clinical-Annotation-Stratified NICU LOPO
    print("[EXP-5v2] Computing Benchmark 5A (NMF + Clinical Annotation Stratified LOPO)...")
    strata_results = {
        sname: {
            "br_1hz_30s": _compute_stratified_metrics(p30_sessions, preds_by_model, ref_1hz_map, smasks),
            "br_trig_bpm_lag_aligned": _compute_stratified_metrics(p30_sessions, preds_by_model, ref_tla_map, smasks),
        }
        for sname, smasks in (("all_valid", masks_all), ("heavy_rbm", masks_heavy), ("min_move", masks_minmove))
    }

    clin_mask_specs = (
        ("Clinical_Quiet", {m: ann_labels[m]["is_clinical_quiet"] for m in p30_sessions}),
        ("Infant_Movement", {m: ann_labels[m]["is_infant_movement"] for m in p30_sessions}),
        ("Vocal_Transient", {m: ann_labels[m]["is_vocal_transient"] for m in p30_sessions}),
        ("Care_Intervention", {m: ann_labels[m]["is_care_intervention"] for m in p30_sessions}),
        ("Direct_Bedside_Intervention", {m: ann_labels[m]["is_direct_bedside"] for m in p30_sessions}),
        ("Twin_Interference", {m: ann_labels[m]["is_twin_interference"] for m in p30_sessions}),
        ("Any_Annotated_Event", {m: ann_labels[m]["is_any_annotated_event"] for m in p30_sessions}),
    )
    clinical_strata_results = {
        cname: {
            "br_1hz_30s": _compute_stratified_metrics(p30_sessions, preds_by_model, ref_1hz_map, cmasks),
            "br_trig_bpm_lag_aligned": _compute_stratified_metrics(p30_sessions, preds_by_model, ref_tla_map, cmasks),
        }
        for cname, cmasks in clin_mask_specs
    }

    # Benchmark 5B: Saturated Bursts + Annotated Clinical Episodes
    print("[EXP-5v2] Computing Benchmark 5B (175 Saturated Bursts + Annotated Clinical Episodes)...")
    b5b_metrics = _extract_ungated_and_annotated_episodes(
        p30_sessions, refs_by_sess, preds_by_model, r_p_by_sess, r_hf_by_sess,
        gate_maps["M5"], gate_maps["M6"], gate_maps["M8"], gate_maps["M9"], lags_map, edf_len_1hz
    )

    valid_map_1hz = {m: ref_1hz_map[m][1] for m in p30_sessions}
    sat_rbm_map = {m: in_overlap_map[m] & (~valid_map_1hz[m]) for m in p30_sessions}
    heavy_rbm_map = {m: masks_heavy[m] for m in p30_sessions}

    # Benchmark 5C: 3-State Clinical Triage + Supervised Clinical RBM Detection
    print("[EXP-5v2] Computing Benchmark 5C (3-State Pause Safety & Supervised Clinical RBM Detection)...")
    triage_eval, triage_decoupled, triage_m5, triage_m6, u6b_r2e_by_sess = _compute_stage5_triage_bundle(
        p30_sessions, r_p_by_sess, r_hf_by_sess,
        post_sd_maps["M5"], post_sd_maps["M6"], post_sd_maps["M8"], post_sd_maps["M9"],
        phi_h0_ch0_by_sess, phi_ch0_maps["M6"], valid_map_1hz, pause_map, sat_rbm_map, heavy_rbm_map
    )
    decoupled_u_by_sess = {m: triage_decoupled[m]["u_rbm_triage"] for m in p30_sessions}
    b5c_supervised = _compute_supervised_clinical_triage_benchmark(
        p30_sessions, ann_labels, in_overlap_map, valid_map_1hz, sat_rbm_map, pause_map, masks_heavy,
        r_p_by_sess, r_hf_by_sess, max_frm_rhf_by_sess, u6b_r2e_by_sess, decoupled_u_by_sess,
        post_sd_maps["M8"], post_sd_maps["M9"], nmf_rej_count_by_sess
    )

    # Benchmark 5D: Annotated-Burst Zero-Touch Nonlinear RF-Phase Phantom Transfer
    print(f"[EXP-5v2] Running Benchmark 5D (14 gleichauf2024 scenarios x annotated RBM bursts, workers={w_sess})...")
    rbm_bank = extract_real_nicu_rbm_phase_bank(n_waveforms=len(INBAND_SCENARIOS))
    frozen_serial = {
        k: frozen_dict[k]
        for k in (
            "m2b_full_theta", "r2e_full_theta", "m1b_full_theta", "m4_full_psi",
            "m5_full_params", "m6_full_params", "m7_full_params", "m8_full_params", "m9_full_params",
        )
    }
    p5d_tasks = [{"scen": scen, "rbm_wf": rbm_bank["waveforms"][i], "frozen": frozen_serial} for i, scen in enumerate(INBAND_SCENARIOS)]
    if w_sess > 1:
        with ProcessPoolExecutor(max_workers=w_sess, mp_context=mp.get_context("spawn")) as ex:
            p5d_rows = list(ex.map(_evaluate_phantom_scenario_worker, p5d_tasks))
    else:
        p5d_rows = [_evaluate_phantom_scenario_worker(t) for t in p5d_tasks]

    clean_phantom_summary = {k: float(np.mean([r["clean_phantom_rmse"][k] for r in p5d_rows])) for k in MODEL_ORDER}
    sar_grid_summary: dict[str, dict[str, Any]] = {}
    for dur_s in BURST_DUR_GRID_S:
        for sar_db in SAR_DB_GRID:
            ck = f"D{int(dur_s)}s__SAR{int(sar_db):+d}dB"
            sar_grid_summary[ck] = {
                k: {
                    "scenario_mean_rmse_all": float(np.mean([r["grid_cells"][ck][k]["rmse_all"] for r in p5d_rows])),
                    "scenario_mean_rmse_burst": float(np.mean([r["grid_cells"][ck][k]["rmse_burst_wins"] for r in p5d_rows])),
                    "scenario_mean_rmse_clean": float(np.mean([r["grid_cells"][ck][k]["rmse_clean_wins"] for r in p5d_rows])),
                    "scenario_mean_peak_err": float(np.mean([r["grid_cells"][ck][k]["peak_abs_err"] for r in p5d_rows])),
                    "scenario_mean_gross_gt5_pct": float(np.mean([r["grid_cells"][ck][k]["gross_gt5_pct"] for r in p5d_rows])),
                    "scenario_mean_post_burst_recovery_le2bpm_s": float(np.mean([r["grid_cells"][ck][k]["post_burst_recovery_le2bpm_s"] for r in p5d_rows])),
                }
                for k in MODEL_ORDER
            }
    add_vs_mult_summary = {
        k: {
            "additive_scenario_mean_rmse": float(np.mean([r["additive_vs_multiplicative_m15db_8s"][k]["additive_rmse_all"] for r in p5d_rows])),
            "multiplicative_scenario_mean_rmse": float(np.mean([r["additive_vs_multiplicative_m15db_8s"][k]["multiplicative_rmse_all"] for r in p5d_rows])),
        }
        for k in MODEL_ORDER
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FROZEN_STAGE5_ARCHIVE,
        **frozen_serial,
        rbm_waveforms=rbm_bank["waveforms"],
        lopo_m2b_thetas=np.stack([f["m2b_theta"] for f in fold_res], axis=0),
        lopo_m1b_thetas=np.stack([f["m1b_theta"] for f in fold_res], axis=0),
        lopo_m4_psis=np.stack([f["m4_psi"] for f in fold_res], axis=0),
        lopo_m5_params=np.stack([f["m5_params"] for f in fold_res], axis=0),
        lopo_m6_params=np.stack([f["m6_params"] for f in fold_res], axis=0),
        lopo_m7_params=np.stack([f["m7_params"] for f in fold_res], axis=0),
        lopo_m8_params=np.stack([f["m8_params"] for f in fold_res], axis=0),
        lopo_m9_params=np.stack([f["m9_params"] for f in fold_res], axis=0),
    )

    pred_save: dict[str, Any] = {"sessions": np.array(p30_sessions), "models": np.array(MODEL_ORDER)}
    for m in p30_sessions:
        for k in MODEL_ORDER:
            pred_save[f"pred__{k}__{m}"] = preds_by_model[k][m]
        pred_save[f"ref_1hz__{m}"] = ref_1hz_map[m][0]
        pred_save[f"valid_1hz__{m}"] = ref_1hz_map[m][1]
        pred_save[f"ref_tla__{m}"] = ref_tla_map[m][0]
        pred_save[f"valid_tla__{m}"] = ref_tla_map[m][1]
        pred_save[f"minmove__{m}"] = masks_minmove[m]
        pred_save[f"pause__{m}"] = pause_map[m]
        pred_save[f"sat_rbm__{m}"] = sat_rbm_map[m]
        pred_save[f"ann_quiet__{m}"] = ann_labels[m]["is_clinical_quiet"]
        pred_save[f"ann_inf_mv__{m}"] = ann_labels[m]["is_infant_movement"]
        pred_save[f"ann_care_dir__{m}"] = ann_labels[m]["is_direct_bedside"]
        pred_save[f"ann_twin__{m}"] = ann_labels[m]["is_twin_interference"]
        pred_save[f"r_p_win__{m}"] = r_p_by_sess[m]
        pred_save[f"r_hf_win__{m}"] = r_hf_by_sess[m]
        pred_save[f"max_frm_rhf__{m}"] = max_frm_rhf_by_sess[m]
        for mk in ("M5", "M6", "M8", "M9"):
            pred_save[f"{mk.lower()}_g_gate__{m}"] = gate_maps[mk][m]
            pred_save[f"{mk.lower()}_post_sd__{m}"] = post_sd_maps[mk][m]
        for mk in ("M7", "M9"):
            pred_save[f"{mk.lower()}_alpha_agile__{m}"] = alpha_ag_maps[mk][m]
        pred_save[f"decoupled_u_triage__{m}"] = triage_decoupled[m]["u_rbm_triage"]
        pred_save[f"decoupled_state_id__{m}"] = triage_decoupled[m]["state_id"]
        pred_save[f"m5_u_triage__{m}"] = triage_m5[m]["u_rbm_triage"]
        pred_save[f"m6_u_triage__{m}"] = triage_m6[m]["u_rbm_triage"]
    np.savez_compressed(PRED_ARCHIVE, **pred_save)

    IO.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_SESSIONS_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = [
            "M1c_HuberVel", "M2_Beltrao_NMF_NLS", "M3_Fixed_HPSS_NLS", "M3b_Fixed_HPSS_FS8",
            "M1b_FrameDoppler_HPSS_NLS", "M5_Fixed_HPSS_Coasting_FS9", "M7_DualHorizon_Agile_FS8",
            "M8_DeadZone_DopplerCoast_FS11", "M9_Unified_FrameDoppler_Agile_DZCoast14",
        ]
        w.writerow(["measurement", "patient_id", "n_valid", "n_heavy_rbm", "n_ann_inf_mv", *cols])
        for m in p30_sessions:
            r1, v1 = ref_1hz_map[m]
            key_list = [
                "M1c_Robust_PhaseVel_Huber_NLS", "M2_Beltrao_NMF_NLS", "M3_Fixed_HPSS_NLS",
                "M3b_Fixed_HPSS_FS8", "M1b_FrameDoppler_HPSS_NLS", "M5_Fixed_HPSS_Coasting_FS9",
                "M7_DualHorizon_Agile_FS8", "M8_DeadZone_DopplerCoast_FS11", "M9_Unified_FrameDoppler_Agile_DZCoast14",
            ]
            w.writerow([
                m, IO.patient_id_of(m), int(np.sum(v1)), int(np.sum(v1 & masks_heavy[m])),
                int(np.sum(ann_labels[m]["is_infant_movement"])),
                *[f"{float(np.sqrt(np.mean((preds_by_model[k][m][v1] - r1[v1]) ** 2))):.4f}" for k in key_list]
            ])

    total_s = time.perf_counter() - t0
    payload = {
        "schema_version": SCHEMA_VERSION,
        "git_head": IO.git_head_info(),
        "total_runtime_s": float(total_s),
        "annotations_corpus_summary": ann_summary,
        "model_order": list(MODEL_ORDER),
        "model_meta": MODEL_META,
        "runtime_profile": mean_timing,
        "learned_parameter_summary": param_summary,
        "benchmark_5a_stratified_nicu_lopo": {
            "strata": strata_results,
            "clinical_annotation_strata": clinical_strata_results,
        },
        "benchmark_5b_ungated_rbm_and_triage": {
            **b5b_metrics,
            "three_state_clinical_triage": triage_eval,
        },
        "benchmark_5c_supervised_clinical_triage": b5c_supervised,
        "benchmark_5c_nonlinear_rf_phase_phantom": {
            "n_scenarios": len(INBAND_SCENARIOS),
            "scenarios": list(INBAND_SCENARIOS),
            "sar_db_grid": list(SAR_DB_GRID),
            "burst_duration_grid_s": list(BURST_DUR_GRID_S),
            "rbm_source_segments_meta": rbm_bank["meta"],
            "clean_phantom_zero_touch_rmse_bpm": clean_phantom_summary,
            "additive_vs_multiplicative_m15db_8s": add_vs_mult_summary,
            "grid_summary": sar_grid_summary,
            "per_scenario": p5d_rows,
        },
        "frozen_stage5_archive_sha256": IO.sha256_file(FROZEN_STAGE5_ARCHIVE),
    }

    BUNDLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with BUNDLE_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    _write_stage5_markdown_report(payload)
    print(f"[EXP-5v2] Done in {total_s:.1f} s! Wrote {BUNDLE_JSON}")


if __name__ == "__main__":
    main()
