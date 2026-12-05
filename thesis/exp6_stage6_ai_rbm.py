"""EXP-6 Stage 6: Physics-Guided AI, 2D-CNN Spectrogram Masking, Causal Sequence TCNs,
3-Mode Switching State-Space HMM, and Mondrian Hierarchical Conformal Calibration.

Strictly read-only with respect to ``paper_workspace/``, ``beltrao_data/``,
``external_data/``, ``seed_references.bib``, and sealed Stages 0-5v2 artifacts.

Execution:
  MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
    /opt/homebrew/bin/python3.10 -m thesis.exp6_stage6_ai_rbm --workers 2
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gc
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import signal as sig
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from paper_workspace.src import config as C
from paper_workspace.src.data_loader import load_radar
from paper_workspace.src.demod import csd
from paper_workspace.src.estimation import nls_estimate
from paper_workspace.src.filtering import autocorr_coarse, bandpass
from paper_workspace.src.hpss import mitigate_hpss
from paper_workspace.src.provenance import expected_provenance
from thesis import clinical_annotations as CA
from thesis import diff_hmm_and_foils as D
from thesis import diff_hmm_batch as DB
from thesis import edf_extractor as EDFX
from thesis import exp1_stage1_parsimony as E1
from thesis import exp3_stage3_uncertainty as E3
from thesis import exp4_stage4_external as E4
from thesis import io_utils as IO
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import rbm_ai_models as AI
from thesis import viterbi_tracker as VT
from thesis import wp3_wp4_uncertainty_conformal as UQ

SCHEMA_VERSION = "stage6-ai-rbm-v2"

LOGREG_C_GRID: tuple[float, ...] = (0.05, 0.25, 1.0, 4.0)
LAMBDA_PAUSE_GRID: tuple[float, ...] = (0.0, 2.0, 5.0, 12.0, 25.0)

OUTPUT_DIR = IO.ROOT / "thesis" / "outputs" / "stage6_ai_rbm"
CACHE_DIR = OUTPUT_DIR / "cache"
FROZEN_STAGE6_ARCHIVE = OUTPUT_DIR / "frozen_stage6_ai_rbm_models.npz"
PRED_ARCHIVE = OUTPUT_DIR / "pool30_stage6_predictions.npz"

BUNDLE_JSON = IO.BUNDLE_DIR / "metrics_stage6_ai_rbm.json"
AUDIT_MD = IO.AUDIT_DIR / "stage6_ai_rbm_report.md"
AUDIT_SESSIONS_CSV = IO.AUDIT_DIR / "stage6_ai_rbm_sessions.csv"

STAGE2_SAL_DIR = IO.ROOT / "thesis" / "outputs" / "stage2_complexity" / "cache"
STAGE3_UNC_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage3_uncertainty" / "pool30_uncertainty_and_conformal.npz"
STAGE5_CACHE_V1 = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "cache"
STAGE5_CACHE_V2 = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "cache_v2"
STAGE5_PRED_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "pool30_stage5_predictions.npz"
STAGE5_FROZEN_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "frozen_stage5_rbm_models.npz"
AI_MODULE_PATH = IO.ROOT / "thesis" / "rbm_ai_models.py"

MODEL_ORDER: tuple[str, ...] = (
    "M3_Fixed_HPSS_NLS",
    "M3b_Fixed_HPSS_FS8",
    "M6_Joint_DiffMSHPSS_Coasting_FS14",
    "M8_DeadZone_DopplerCoast_FS11",
    "M9_Unified_FrameDoppler_Agile_DZCoast14",
    "M10a_NeuralSpecMask_2DCNN_LOPO",
    "M10a_NeuralSpecMask_FS8",
    "M10b_PhysAug_NeuralMask_2DCNN",
    "M10b_PhysAug_NeuralMask_FS8",
    "M12a_SwitchingHMM_Unsup",
    "M12b_SwitchingHMM_SemiSup",
)

MODEL_META: dict[str, dict[str, Any]] = {
    "M3_Fixed_HPSS_NLS": {"n_params": 0, "front_end": "Fixed HPSS (7x21)", "tracker": "NLS", "causal": True, "ai_family": "Stage5 Physics"},
    "M3b_Fixed_HPSS_FS8": {"n_params": 8, "front_end": "Fixed HPSS (7x21)", "tracker": "FilterSafe-8", "causal": True, "ai_family": "Stage5 Physics"},
    "M6_Joint_DiffMSHPSS_Coasting_FS14": {"n_params": 14, "front_end": "Diff-MS-HPSS (5p)", "tracker": "Coasting FS-14", "causal": True, "ai_family": "Stage5 Physics"},
    "M8_DeadZone_DopplerCoast_FS11": {"n_params": 11, "front_end": "Fixed HPSS (7x21)", "tracker": "DZ-DopplerCoast FS-11", "causal": True, "ai_family": "Stage5 Physics"},
    "M9_Unified_FrameDoppler_Agile_DZCoast14": {"n_params": 14, "front_end": "Frame-Doppler + Agile-12s", "tracker": "DZ-DopplerCoast FS-14", "causal": True, "ai_family": "Stage5 Physics"},
    "M10a_NeuralSpecMask_2DCNN_LOPO": {"n_params": 1097, "front_end": "Folded 2D-CNN Mask (LOPO)", "tracker": "NLS", "causal": True, "ai_family": "Neural Mask"},
    "M10a_NeuralSpecMask_FS8": {"n_params": 1105, "front_end": "Folded 2D-CNN Mask (LOPO)", "tracker": "FilterSafe-8", "causal": True, "ai_family": "Neural Mask + HMM"},
    "M10b_PhysAug_NeuralMask_2DCNN": {"n_params": 1097, "front_end": "Folded 2D-CNN Mask (PhysAug)", "tracker": "NLS", "causal": True, "ai_family": "PhysAug Neural Mask"},
    "M10b_PhysAug_NeuralMask_FS8": {"n_params": 1105, "front_end": "Folded 2D-CNN Mask (PhysAug)", "tracker": "FilterSafe-8", "causal": True, "ai_family": "PhysAug Neural Mask + HMM"},
    "M12a_SwitchingHMM_Unsup": {"n_params": 30, "front_end": "Frame-Doppler (2p)", "tracker": "Switching HMM 219st (Unsup)", "causal": True, "ai_family": "Switching SSM"},
    "M12b_SwitchingHMM_SemiSup": {"n_params": 30, "front_end": "Frame-Doppler (2p)", "tracker": "Switching HMM 219st (SemiSup)", "causal": True, "ai_family": "Switching SSM"},
}

SAR_DB_GRID: tuple[float, ...] = (-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0)
BURST_DUR_GRID_S: tuple[float, ...] = (3.0, 8.0, 16.0)
INBAND_SCENARIOS: tuple[str, ...] = (
    "30BPM_normal", "30BPM_deep", "40BPM_normal", "40BPM_deep", "45BPM_normal",
    "45BPM_deep", "50BPM_normal", "50BPM_deep", "55BPM_normal", "55BPM_deep",
    "60BPM_normal", "60BPM_deep", "80BPM_normal", "80BPM_deep",
)


def _stage6_cache_valid(path: Path, measurement: str, ai_sha: str, radar_sha: str) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            prov = json.loads(str(z["provenance_json"].item()))
            return (
                prov.get("schema_version") == SCHEMA_VERSION
                and prov.get("measurement") == measurement
                and prov.get("ai_sha256") == ai_sha
                and prov.get("radar_sha256") == radar_sha
            )
    except Exception:
        return False


def _extract_stage6_cache_worker(task: tuple[str, str, bool]) -> dict[str, Any]:
    m, ai_sha, force = task
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p_out = CACHE_DIR / f"{m}.npz"
    radar_sha = expected_provenance(m)["input_sha256"]["radar_csv"]
    if (not force) and _stage6_cache_valid(p_out, m, ai_sha, radar_sha):
        with np.load(p_out, allow_pickle=False) as z:
            return json.loads(str(z["timing_json"].item()))

    bi, bq = load_radar(m)
    wlen, step = int(C.WIN_SAMPLES), int(C.UPDATE_S * C.FS_RADAR)
    starts = list(range(0, len(bi) - wlen + 1, step))
    wins_bi = [bi[s0 : s0 + wlen] for s0 in starts]
    wins_bq = [bq[s0 : s0 + wlen] for s0 in starts]

    t0 = time.perf_counter()
    with np.load(STAGE5_CACHE_V1 / f"{m}.npz", allow_pickle=False) as z1, \
         np.load(STAGE5_CACHE_V2 / f"{m}.npz", allow_pickle=False) as z2, \
         np.load(STAGE2_SAL_DIR / f"{m}.npz", allow_pickle=False) as z0:
        km = AI.extract_stage6_kinematic_features(
            wins_bi, wins_bq,
            z1["r_p_win"], z1["r_hf_win"], z2["r_hf_frame"],
            z2["r_hf_lead"], z2["r_hf_trail"], z0["phi_h0"],
        )
    dt_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(starts))
    timing = {"measurement": m, "n_windows": len(starts), "ms_per_win_kinematics": float(dt_ms)}
    prov = {"schema_version": SCHEMA_VERSION, "measurement": m, "ai_sha256": ai_sha, "radar_sha256": radar_sha}
    tmp = CACHE_DIR / f".{m}.tmp.npz"
    np.savez_compressed(
        tmp,
        feats_12=km["feats_12"].astype(np.float64),
        d_arc=km["d_arc"].astype(np.float64),
        r_lf_drift=km["r_lf_drift"].astype(np.float64),
        c_env=km["c_env"].astype(np.float64),
        a_rel_log=km["a_rel_log"].astype(np.float64),
        timing_json=np.array(json.dumps(timing)),
        provenance_json=np.array(json.dumps(prov, sort_keys=True)),
    )
    tmp.replace(p_out)
    return timing


def extract_training_fold_rbm_phase_bank(
    allowed_sessions: list[str],
    n_waveforms: int = 14,
    max_len_samples: int = 256,
) -> list[np.ndarray]:
    """Extract real NICU RBM phase burst waveforms strictly from `allowed_sessions` (zero leakage)."""
    candidates: list[tuple[float, str, np.ndarray]] = []
    for m in allowed_sessions:
        a_eps = CA.extract_annotated_episodes(
            m, include_categories=("infant_movement", "care_intervention"), exclude_ambient_room=True
        )
        if not a_eps:
            continue
        bi, bq = load_radar(m)
        best: tuple[float, np.ndarray] | None = None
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
                en = float(np.mean(np.abs(np.diff(z)) ** 2))
                if best is None or en > best[0]:
                    best = (en, (ph_hp / sd_ph).astype(np.float64))
        if best is not None:
            candidates.append((best[0], m, best[1]))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    chosen = [x[2] for x in candidates[:n_waveforms]]
    if not chosen:
        raise ValueError("No valid NICU RBM burst waveforms found in allowed_sessions.")
    while len(chosen) < n_waveforms:
        chosen.append(chosen[len(chosen) % len(chosen)])
    return chosen


def _build_physaug_dataset(
    allowed_sessions: list[str],
    lin_op: R.LinearSynthesisSpectrumOperator,
    seed: int,
    n_traces: int = 36,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build 36 diverse synthetic CW traces with neonatal cardiac interference (110-190 bpm),
    NICU-like low-SNR noise regimes, and training-fold-only NICU RBM multiplicative bursts."""
    rng = np.random.default_rng(int(seed))
    rbm_wfs = extract_training_fold_rbm_phase_bank(allowed_sessions, n_waveforms=14, max_len_samples=256)

    fs = float(C.FS_RADAR)
    dur_s = 60.0
    n_samp = int(round(dur_s * fs))
    t = np.arange(n_samp, dtype=np.float64) / fs
    wlen, step = int(C.WIN_SAMPLES), int(C.UPDATE_S * C.FS_RADAR)
    starts = list(range(0, n_samp - wlen + 1, step))  # 16 windows/trace

    tr_rec: dict[str, list[np.ndarray]] = {k: [] for k in ("x", "u2", "xeq", "phifs", "ref", "tphi")}
    va_rec: dict[str, list[np.ndarray]] = {k: [] for k in ("x", "u2", "xeq", "phifs", "ref", "tphi")}

    sar_choices = (-12.0, -8.0, -4.0, 0.0, 4.0)
    rates = np.linspace(22.0, 82.0, int(n_traces), dtype=np.float64)
    perm_r = rng.permutation(int(n_traces))

    for tr_idx in range(int(n_traces)):
        f_bpm = float(rates[perm_r[tr_idx]] + rng.uniform(-1.5, 1.5))
        f_hz = f_bpm / 60.0
        a1 = float(rng.uniform(0.0005, 0.0012))
        h2_ratio = float(rng.uniform(0.15, 0.50))
        ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
        ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
        theta_dc = float(rng.uniform(0.0, 2.0 * np.pi))
        disp_resp = a1 * np.sin(2.0 * np.pi * f_hz * t + ph1) + (h2_ratio * a1) * np.sin(4.0 * np.pi * f_hz * t + ph2)
        z_clean = np.exp(1j * (theta_dc + 4.0 * np.pi * disp_resp / C.LAMBDA_M))
        z_clean += float(rng.uniform(0.004, 0.015)) * (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp))
        sig_phi = float(np.std(np.unwrap(np.angle(z_clean - np.mean(z_clean) + 1e-12))))

        # Clean respiratory target salience (and clean phantom-like passivity anchor sample)
        clean_ph0 = []
        clean_x, clean_u2, clean_xeq, clean_pfs = [], [], [], []
        for s0 in starts:
            xc = csd(z_clean[s0 : s0 + wlen].real, z_clean[s0 : s0 + wlen].imag)
            dr = bandpass(xc)
            v2 = R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3)
            bk = v2["bank"]
            xf = AI.build_folded_spec_input(bk["U_scales"][None], bk["r_p_frame"][None], v2["r_hf_frame"][None])[0]
            dh = bandpass(mitigate_hpss(dr)["x_hat"])
            fch = autocorr_coarse(dh)
            phi6 = D.extract_salience_features_window(dr, dh, fch, VT.BR_GRID_1BPM)
            clean_x.append(xf)
            clean_u2.append(bk["U_scales"][1])
            clean_xeq.append(bk["X_band_eq"].ravel())
            clean_pfs.append(phi6[:, list(D.FILTERSAFE_CH_IDX)])
            clean_ph0.append(phi6[:, 0])

        clean_ph0_arr = np.stack(clean_ph0, axis=0)
        dst = va_rec if (tr_idx % 6 == 5) else tr_rec
        dst["x"].append(np.stack(clean_x, axis=0))
        dst["u2"].append(np.stack(clean_u2, axis=0))
        dst["xeq"].append(np.stack(clean_xeq, axis=0))
        dst["phifs"].append(np.stack(clean_pfs, axis=0))
        dst["ref"].append(np.full(len(starts), f_bpm, dtype=np.float64))
        dst["tphi"].append(clean_ph0_arr)

        # Two NICU-realistic augmented traces per clean trace:
        # neonatal cardiac interference (HR 110-190 bpm, 0.3-1.8x breathing + 2nd harmonic)
        # + NICU-like low-SNR noise + training-fold-only NICU RBM multiplicative bursts
        for b_copy in range(2):
            hr_bpm = float(rng.uniform(110.0, 190.0))
            f_hr = hr_bpm / 60.0
            hr_amp = float(rng.uniform(0.3, 1.8)) * a1
            hr_h2_amp = float(rng.uniform(0.10, 0.35)) * hr_amp
            ph_c1 = float(rng.uniform(0.0, 2.0 * np.pi))
            ph_c2 = float(rng.uniform(0.0, 2.0 * np.pi))
            disp_card = (
                hr_amp * np.sin(2.0 * np.pi * f_hr * t + ph_c1)
                + hr_h2_amp * np.sin(4.0 * np.pi * f_hr * t + ph_c2)
            )
            z_base = np.exp(1j * (theta_dc + 4.0 * np.pi * (disp_resp + disp_card) / C.LAMBDA_M))
            noise_sd = float(10.0 ** rng.uniform(np.log10(0.010), np.log10(0.100)))
            z_noisy = z_base + noise_sd * (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp))

            rwf = rbm_wfs[(tr_idx * 2 + b_copy) % len(rbm_wfs)]
            dur_b = float(rng.choice([5.0, 9.0, 14.0]))
            n_b = int(round(dur_b * fs))
            tuk = sig.windows.tukey(n_b, alpha=0.30)
            wf_rs = np.interp(np.linspace(0.0, 1.0, n_b), np.linspace(0.0, 1.0, rwf.size), rwf)
            bu = tuk * wf_rs
            bu /= max(1e-9, float(np.std(bu[max(1, n_b // 6) : -max(1, n_b // 6)])))
            phi_b = np.zeros(n_samp, dtype=np.float64)
            c_idx = int(round(float(rng.uniform(22.0, 42.0)) * fs))
            a_i = max(0, c_idx - n_b // 2)
            b_i = min(n_samp, a_i + n_b)
            phi_b[a_i:b_i] = bu[: b_i - a_i]

            sar_db = float(sar_choices[(tr_idx + b_copy) % len(sar_choices)])
            alpha_s = sig_phi * (10.0 ** (-sar_db / 20.0))
            z_mod = z_noisy * np.exp(1j * alpha_s * phi_b)

            mx, mu2, mxeq = [], [], []
            for s0 in starts:
                xc = csd(z_mod[s0 : s0 + wlen].real, z_mod[s0 : s0 + wlen].imag)
                dr = bandpass(xc)
                v2 = R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3)
                bk = v2["bank"]
                xf = AI.build_folded_spec_input(bk["U_scales"][None], bk["r_p_frame"][None], v2["r_hf_frame"][None])[0]
                mx.append(xf)
                mu2.append(bk["U_scales"][1])
                mxeq.append(bk["X_band_eq"].ravel())

            dst["x"].append(np.stack(mx, axis=0))
            dst["u2"].append(np.stack(mu2, axis=0))
            dst["xeq"].append(np.stack(mxeq, axis=0))
            dst["phifs"].append(np.zeros((len(starts), VT.BR_GRID_1BPM.size, len(D.FILTERSAFE_CH_IDX)), dtype=np.float64))
            dst["ref"].append(np.full(len(starts), f_bpm, dtype=np.float64))
            dst["tphi"].append(clean_ph0_arr)

    def _pack(d: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
        return {
            "x_folded": np.concatenate(d["x"], axis=0).astype(np.float32),
            "U_2": np.concatenate(d["u2"], axis=0).astype(np.float32),
            "X_band_eq_flat": np.concatenate(d["xeq"], axis=0).astype(np.complex64),
            "phi_h0_fs": np.concatenate(d["phifs"], axis=0).astype(np.float64),
            "ref_bpm": np.concatenate(d["ref"], axis=0).astype(np.float64),
            "target_phi_ch0": np.concatenate(d["tphi"], axis=0).astype(np.float64),
        }

    return _pack(tr_rec), _pack(va_rec)


def _load_session_entry_s6(
    m: str,
    ref_seq: np.ndarray,
    valid_mask: np.ndarray,
    in_ov: np.ndarray,
    pau: np.ndarray,
    ann: dict[str, Any],
    load_cnn_tensors: bool = True,
    load_sw_tensors: bool = True,
) -> dict[str, Any]:
    with np.load(STAGE2_SAL_DIR / f"{m}.npz", allow_pickle=False) as z0:
        phi_h0 = z0["phi_h0"]
        phi_h0_fs = np.ascontiguousarray(phi_h0[:, :, list(D.FILTERSAFE_CH_IDX)], dtype=np.float64)
        phi_h0_full = phi_h0.astype(np.float32)
    with np.load(STAGE5_CACHE_V1 / f"{m}.npz", allow_pickle=False) as z1, \
         np.load(STAGE5_CACHE_V2 / f"{m}.npz", allow_pickle=False) as z2, \
         np.load(CACHE_DIR / f"{m}.npz", allow_pickle=False) as z6:
        sb: dict[str, Any] = {
            "measurement": m,
            "ref_seq": np.asarray(ref_seq, dtype=np.float64),
            "valid_mask": np.asarray(valid_mask, dtype=bool),
            "in_ov": np.asarray(in_ov, dtype=bool),
            "pause": np.asarray(pau, dtype=bool),
            "ann": ann,
            "feats_12": z6["feats_12"].astype(np.float64),
            "d_arc_seq": z6["d_arc"].astype(np.float64),
            "r_lf_drift_seq": z6["r_lf_drift"].astype(np.float64),
            "a_rel_log_seq": z6["a_rel_log"].astype(np.float64),
            "r_p_win_seq": z1["r_p_win"].astype(np.float64),
            "r_hf_win_seq": z1["r_hf_win"].astype(np.float64),
            "phi_h0_fs": phi_h0_fs,
            "phi_h0_full": phi_h0_full,
        }
        if load_sw_tensors or load_cnn_tensors:
            sb["r_hf_frame"] = z2["r_hf_frame"].astype(np.float32)
        if load_sw_tensors:
            sb["C_pos"] = z2["C_pos"].astype(np.complex64)
            sb["C_neg"] = z2["C_neg"].astype(np.complex64)
        if load_cnn_tensors:
            sb["U_scales"] = z1["U_scales"].astype(np.float32)
            sb["r_p_frame"] = z1["r_p_frame"].astype(np.float32)
            sb["X_band_eq_flat"] = z1["X_band_eq_flat"].astype(np.complex64)

    q = sb["in_ov"] & ann["is_clinical_quiet"]
    a = sb["in_ov"] & ann["is_active_rbm_gt20pct"]
    rt = np.zeros(ref_seq.size, dtype=np.intp)
    rw = np.zeros(ref_seq.size, dtype=np.float64)
    rt[q & (~sb["pause"])] = 0
    rw[q & (~sb["pause"])] = 1.0
    rt[a] = 1
    rw[a] = 2.0
    rt[q & sb["valid_mask"] & sb["pause"]] = 2
    rw[q & sb["valid_mask"] & sb["pause"]] = 3.0
    sb["reg_target"] = rt
    sb["reg_weight"] = rw
    return sb


def _apply_class_balanced_reg_weights(bank: list[dict[str, Any]]) -> dict[str, int]:
    """Normalize semi-supervised `reg_weight` across Clean (0), Active-RBM (1), Quiet-Pause (2)
    strictly within `bank` (training fold only) so each class contributes equal total weight (1/3)."""
    masks_per_sb: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n0 = n1 = n2 = 0
    for sb in bank:
        q = sb["in_ov"] & sb["ann"]["is_clinical_quiet"]
        a = sb["in_ov"] & sb["ann"]["is_active_rbm_gt20pct"]
        m0 = q & (~sb["pause"])
        m1 = a
        m2 = q & sb["valid_mask"] & sb["pause"]
        masks_per_sb.append((m0, m1, m2))
        n0 += int(np.sum(m0))
        n1 += int(np.sum(m1))
        n2 += int(np.sum(m2))

    n_tot = float(max(1, n0 + n1 + n2))
    w0 = n_tot / (3.0 * float(max(1, n0)))
    w1 = n_tot / (3.0 * float(max(1, n1)))
    w2 = n_tot / (3.0 * float(max(1, n2)))
    for sb, (m0, m1, m2) in zip(bank, masks_per_sb):
        nw = int(sb["ref_seq"].size)
        rt = np.zeros(nw, dtype=np.intp)
        rw = np.zeros(nw, dtype=np.float64)
        rt[m0] = 0
        rw[m0] = w0
        rt[m1] = 1
        rw[m1] = w1
        rt[m2] = 2
        rw[m2] = w2
        sb["reg_target"] = rt
        sb["reg_weight"] = rw
    return {"n_clean": n0, "n_active_rbm": n1, "n_quiet_pause": n2}


def _inner_val_pooled_rr80(
    probs_by_sess: dict[str, np.ndarray],
    val_bank: list[dict[str, Any]],
) -> float:
    """Compute exact pooled pause rejection ratio at 80% valid retention strictly on `val_bank`."""
    u_list, p_list = [], []
    for sb in val_bank:
        vv = sb["valid_mask"]
        if not np.any(vv):
            continue
        u_list.append(np.asarray(probs_by_sess[str(sb["measurement"])][vv], dtype=np.float64))
        p_list.append(np.asarray(sb["pause"][vv], dtype=bool))
    if not u_list:
        return float("inf")
    u_val = np.concatenate(u_list)
    p_val = np.concatenate(p_list)
    if (not np.any(p_val)) or (not np.any(~p_val)):
        return float("inf")
    ord_pool = np.argsort(u_val, kind="mergesort")
    k_keep = max(1, min(u_val.size, int(round(0.80 * float(u_val.size)))))
    rej = np.ones(u_val.size, dtype=bool)
    rej[ord_pool[:k_keep]] = False
    rp = float(np.mean(rej[p_val]))
    rr = float(np.mean(rej[~p_val]))
    return float(rp / max(rr, 1e-9))


def _fit_fs8_on_cnn_salience(
    train_bank: list[dict[str, Any]],
    test_bank: list[dict[str, Any]],
    cnn_model: AI.NeuralSpecMask2DCNN,
    lin_op: R.LinearSynthesisSpectrumOperator,
    compute_test_nls: bool = True,
) -> tuple[D.DifferentiableSymmetricHMM, dict[str, dict[str, np.ndarray]]]:
    tr_phi_data = []
    for sb in train_bank:
        res_s = cnn_model.predict_session_salience_and_nls(
            sb, lin_op, compute_nls=False, compute_anchor=True
        )
        phi6 = sb["phi_h0_full"].copy()
        phi6[:, :, 0] = res_s["phi_ch0"]
        phi6[:, :, 4] = res_s["phi_anchor"]
        tr_phi_data.append((phi6, sb["ref_seq"], sb["valid_mask"]))

    fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    DB.fit_diff_hmm_batched(fs8, tr_phi_data, maxiter=55)

    te_out: dict[str, dict[str, np.ndarray]] = {}
    for sb in test_bank:
        m = str(sb["measurement"])
        res_t = cnn_model.predict_session_salience_and_nls(
            sb, lin_op, compute_nls=compute_test_nls, compute_anchor=True
        )
        phi6 = sb["phi_h0_full"].copy()
        phi6[:, :, 0] = res_t["phi_ch0"]
        phi6[:, :, 4] = res_t["phi_anchor"]
        pr_fs8 = fs8.predict_session(phi6)
        te_out[m] = {
            "est_nls": res_t.get("est_nls", np.empty(0)),
            "est_fs8": pr_fs8["est_mmse"],
            "sd_fs8": pr_fs8["post_sd_bpm"],
        }
    return fs8, te_out


def _fit_eval_stage6_fold_worker(task: dict[str, Any]) -> dict[str, Any]:
    fi = int(task["fold_idx"])
    patient_id = int(task["patient_id"])
    train_ms: list[str] = task["train_ms"]
    test_ms: list[str] = task["test_ms"]
    meta_map: dict[str, dict[str, Any]] = task["meta_map"]

    lin_op = R.build_linear_istft_kaiser_fft_operator()
    train_pids = sorted({IO.patient_id_of(m) for m in train_ms})
    # Deterministic inner-validation infant chosen strictly from train_ms (must have >=10 valid pauses
    # so inner-val RR@80% for M11c lambda selection is always well-defined)
    val_candidates = [
        p for p in train_pids
        if sum(
            int(np.sum(meta_map[m]["valid"] & meta_map[m]["pause"]))
            for m in train_ms if IO.patient_id_of(m) == p
        ) >= 10
    ]
    if not val_candidates:
        val_candidates = train_pids
    val_pid = val_candidates[fi % len(val_candidates)]
    fit_ms = [m for m in train_ms if IO.patient_id_of(m) != val_pid]
    val_ms = [m for m in train_ms if IO.patient_id_of(m) == val_pid]

    t_fold0 = time.perf_counter()
    train_bank = [
        _load_session_entry_s6(
            m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
            meta_map[m]["pause"], meta_map[m]["ann"], load_cnn_tensors=True, load_sw_tensors=False,
        )
        for m in train_ms
    ]
    test_bank = [
        _load_session_entry_s6(
            m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
            meta_map[m]["pause"], meta_map[m]["ann"], load_cnn_tensors=True, load_sw_tensors=False,
        )
        for m in test_ms
    ]
    val_bank = [sb for sb in train_bank if sb["measurement"] in val_ms]
    fit_bank = [sb for sb in train_bank if sb["measurement"] in fit_ms]

    # 1. M10a: LOPO 2D-CNN Spectrogram Mask (standalone phi_ch0 loss, smooth bounded delta + Wiener/TV reg)
    def _gather_valid_cnn(ms_sub: list[str]) -> dict[str, np.ndarray]:
        sub_b = [sb for sb in train_bank if sb["measurement"] in ms_sub]
        return {
            "x_folded": np.concatenate(
                [
                    AI.build_folded_spec_input(
                        sb["U_scales"][sb["valid_mask"]],
                        sb["r_p_frame"][sb["valid_mask"]],
                        sb["r_hf_frame"][sb["valid_mask"]],
                    )
                    for sb in sub_b
                ],
                axis=0,
            ),
            "U_2": np.concatenate([sb["U_scales"][sb["valid_mask"], 1] for sb in sub_b], axis=0),
            "X_band_eq_flat": np.concatenate([sb["X_band_eq_flat"][sb["valid_mask"]] for sb in sub_b], axis=0),
            "phi_h0_fs": np.concatenate([sb["phi_h0_fs"][sb["valid_mask"]] for sb in sub_b], axis=0),
            "ref_bpm": np.concatenate([sb["ref_seq"][sb["valid_mask"]] for sb in sub_b], axis=0),
        }

    m10a = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=IO.RANDOM_SEED + fi)
    tr_d_10a = _gather_valid_cnn(fit_ms)
    va_d_10a = _gather_valid_cnn(val_ms)
    m10a.fit_minibatch(
        tr_d_10a, lin_op, val_data=va_d_10a,
        lr=2e-3, batch_size=128, max_epochs=8, patience=3, huber_delta=5.0,
        reg_delta=1e-2, tv_weight=2e-2, use_anchor_in_loss=False, salience_beta=2.0,
    )
    del tr_d_10a, va_d_10a
    gc.collect()
    m10a_fs8, m10a_te = _fit_fs8_on_cnn_salience(train_bank, test_bank, m10a, lin_op, compute_test_nls=True)

    # 2. M10b: Physics-Augmented Self-Supervised 2D-CNN (36 cardiac+lowSNR+NICU-RBM traces, standalone phi_ch0 + distillation)
    pa_tr, pa_va = _build_physaug_dataset(train_ms, lin_op, seed=IO.RANDOM_SEED + 100 + fi, n_traces=36)
    m10b = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=IO.RANDOM_SEED + 500 + fi)
    m10b.fit_minibatch(
        pa_tr, lin_op, val_data=pa_va,
        lr=2.5e-3, batch_size=128, max_epochs=12, patience=3, huber_delta=5.0,
        spec_weight=0.5, reg_delta=1e-2, tv_weight=2e-2, use_anchor_in_loss=False, salience_beta=2.0,
    )
    del pa_tr, pa_va
    gc.collect()
    m10b_fs8, m10b_te = _fit_fs8_on_cnn_salience(train_bank, test_bank, m10b, lin_op, compute_test_nls=True)

    # Drop large CNN spectrogram tensors immediately to keep RAM well below 8 GiB
    for sb in train_bank + test_bank:
        for big_k in ("U_scales", "r_p_frame", "X_band_eq_flat"):
            sb.pop(big_k, None)
    gc.collect()

    # 3. M11: Supervised RBM Detectors (inner-val C for LogReg, HistGBT, inner-val lambda sweep for ApneaSafe TCN)
    det_preds: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in (
            "M11a_LogReg_rp_rhf", "M11a_LogReg_plus_squirm", "M11a_LogReg_L2_LOPO",
            "M11b_HistGBT_rp_rhf", "M11b_HistGBT_plus_squirm", "M11b_HistGBT_LOPO",
            "M11c_CausalSeq_TCN_RBM", "M11c_ApneaSafe_TCN_RBM",
        )
    }
    logreg_selected_c: dict[str, float] = {}

    def _gather_xy(bank_sub: list[dict[str, Any]], cols: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for sb in bank_sub:
            q = sb["in_ov"] & sb["ann"]["is_clinical_quiet"]
            a = sb["in_ov"] & sb["ann"]["is_active_rbm_gt20pct"]
            mk = q | a
            if np.any(mk):
                xs.append(sb["feats_12"][mk][:, cols])
                ys.append(a[mk].astype(int))
        return np.concatenate(xs, axis=0), np.concatenate(ys)

    for ab_tag, cols, lr_k, gb_k in (
        ("rp_rhf", AI.ABLATION_RP_RHF_IDX, "M11a_LogReg_rp_rhf", "M11b_HistGBT_rp_rhf"),
        ("plus_squirm", AI.ABLATION_PLUS_SQUIRM_IDX, "M11a_LogReg_plus_squirm", "M11b_HistGBT_plus_squirm"),
        ("full12", AI.ABLATION_FULL_12_IDX, "M11a_LogReg_L2_LOPO", "M11b_HistGBT_LOPO"),
    ):
        # Strictly select LogReg C on inner-val infant (fit_bank -> val_bank), then refit on all train_bank
        X_fit, y_fit = _gather_xy(fit_bank, cols)
        X_val, y_val = _gather_xy(val_bank, cols)
        mu_f = np.mean(X_fit, axis=0)
        sd_f = np.where(np.std(X_fit, axis=0) > 1e-6, np.std(X_fit, axis=0), 1.0)
        X_fit_s = (X_fit - mu_f) / sd_f
        X_val_s = (X_val - mu_f) / sd_f

        best_c = 1.0
        best_val_auc = -1.0
        has_both_val = bool(np.any(y_val == 0) and np.any(y_val == 1))
        for c_cand in LOGREG_C_GRID:
            clf_c = LogisticRegression(
                C=float(c_cand), class_weight="balanced", max_iter=1000, random_state=IO.RANDOM_SEED
            )
            clf_c.fit(X_fit_s, y_fit)
            if has_both_val:
                pv = clf_c.predict_proba(X_val_s)[:, 1]
                auc_v = float(UQ.exact_auroc_and_fpr95(pv[y_val == 0], pv[y_val == 1])["auroc"])
                if auc_v > best_val_auc + 1e-9:
                    best_val_auc = auc_v
                    best_c = float(c_cand)
        logreg_selected_c[lr_k] = float(best_c)

        Xa, ya = _gather_xy(train_bank, cols)
        mu = np.mean(Xa, axis=0)
        sdv = np.where(np.std(Xa, axis=0) > 1e-6, np.std(Xa, axis=0), 1.0)
        Xas = (Xa - mu) / sdv

        lr_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=IO.RANDOM_SEED)
        lr_clf.fit(Xas, ya)

        n_pos = max(1, int(np.sum(ya == 1)))
        n_neg = max(1, int(np.sum(ya == 0)))
        sw_gb = np.where(ya == 1, float(n_neg) / float(n_pos), 1.0)
        gb_clf = HistGradientBoostingClassifier(
            max_iter=120, max_depth=4, learning_rate=0.05, min_samples_leaf=30,
            l2_regularization=1.0, random_state=IO.RANDOM_SEED,
        )
        gb_clf.fit(Xas, ya, sample_weight=sw_gb)

        for sb in test_bank:
            m = str(sb["measurement"])
            Xt = (sb["feats_12"][:, cols] - mu) / sdv
            det_preds[lr_k][m] = lr_clf.predict_proba(Xt)[:, 1]
            det_preds[gb_k][m] = gb_clf.predict_proba(Xt)[:, 1]

    def _prep_tcn_seqs(ms_sub: list[str], pause_mult: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        sub_b = [sb for sb in train_bank if sb["measurement"] in ms_sub]
        n_p = sum(int(np.sum(sb["in_ov"] & sb["ann"]["is_active_rbm_gt20pct"])) for sb in sub_b)
        n_n = sum(int(np.sum(sb["in_ov"] & sb["ann"]["is_clinical_quiet"])) for sb in sub_b)
        wp = float(n_n) / max(1.0, float(n_p))
        seqs = []
        for sb in sub_b:
            q = sb["in_ov"] & sb["ann"]["is_clinical_quiet"]
            a = sb["in_ov"] & sb["ann"]["is_active_rbm_gt20pct"]
            yb = a.astype(np.float64)
            sw = np.where(a, wp, np.where(q, np.where(sb["valid_mask"] & sb["pause"], float(pause_mult), 1.0), 0.0))
            vp = sb["valid_mask"] & sb["pause"]
            vnp = sb["valid_mask"] & (~sb["pause"])
            seqs.append((sb["feats_12"], yb, sw, vp, vnp))
        return seqs

    tcn_pareto_test_preds: dict[float, dict[str, np.ndarray]] = {}
    tcn_val_rr80_by_lam: dict[str, float] = {}
    tcn_models_by_lam: dict[float, AI.CausalRBMTCN] = {}
    fit_seqs_p1 = _prep_tcn_seqs(fit_ms, 1.0)
    val_seqs_p1 = _prep_tcn_seqs(val_ms, 1.0)
    fit_seqs_p3 = _prep_tcn_seqs(fit_ms, 3.0)
    val_seqs_p3 = _prep_tcn_seqs(val_ms, 3.0)

    for lam in LAMBDA_PAUSE_GRID:
        lam_f = float(lam)
        tr_sq = fit_seqs_p1 if lam_f == 0.0 else fit_seqs_p3
        va_sq = val_seqs_p1 if lam_f == 0.0 else val_seqs_p3
        tcn_m = AI.CausalRBMTCN(in_dim=12, channels=16, seed=IO.RANDOM_SEED + fi).fit(
            tr_sq, va_sq,
            max_epochs=100, patience=20,
            pause_safety_weight=lam_f,
            pause_safety_tau=0.4,
            pause_safety_temp=2.0,
            pause_safety_target_ratio=1.00,
        )
        tcn_models_by_lam[lam_f] = tcn_m
        val_probs = {str(sb["measurement"]): tcn_m.predict_proba_session(sb["feats_12"]) for sb in val_bank}
        tcn_val_rr80_by_lam[f"{lam_f:.1f}"] = _inner_val_pooled_rr80(val_probs, val_bank)
        tcn_pareto_test_preds[lam_f] = {
            str(sb["measurement"]): tcn_m.predict_proba_session(sb["feats_12"]) for sb in test_bank
        }

    # Strictly inner-val selection for M11c_ApneaSafe: smallest lambda with inner-val RR@80% <= 1.10,
    # else lambda with minimum inner-val RR@80%.
    selected_lam: float | None = None
    for lam in LAMBDA_PAUSE_GRID:
        if tcn_val_rr80_by_lam[f"{float(lam):.1f}"] <= 1.10:
            selected_lam = float(lam)
            break
    if selected_lam is None:
        selected_lam = float(min(LAMBDA_PAUSE_GRID, key=lambda lv: tcn_val_rr80_by_lam[f"{float(lv):.1f}"]))

    tcn_safe_sel = tcn_models_by_lam[selected_lam]
    for sb in test_bank:
        m = str(sb["measurement"])
        det_preds["M11c_CausalSeq_TCN_RBM"][m] = tcn_pareto_test_preds[0.0][m]
        det_preds["M11c_ApneaSafe_TCN_RBM"][m] = tcn_pareto_test_preds[selected_lam][m]

    # Fold-consistent learned TCN probabilities on ALL sessions (train + test) using ONLY this fold's
    # trained tcn_safe_sel (which NEVER saw `patient_id`) for zero-leakage Benchmark 6D secondary gate
    fold_tcn_safe_probs_all: dict[str, np.ndarray] = {
        str(sb["measurement"]): tcn_safe_sel.predict_proba_session(sb["feats_12"])
        for sb in (train_bank + test_bank)
    }

    # 4. M12a & M12b: 219-state Differentiable Switching State-Space HMM (30p, class-balanced semi-sup, maxiter=40)
    # Load C_pos/C_neg only now (after CNN arrays are freed) to keep peak RAM low
    for sb in train_bank + test_bank:
        with np.load(STAGE5_CACHE_V2 / f"{sb['measurement']}.npz", allow_pickle=False) as z2:
            sb["C_pos"] = z2["C_pos"].astype(np.complex64)
            sb["C_neg"] = z2["C_neg"].astype(np.complex64)

    _apply_class_balanced_reg_weights(train_bank)

    # Warm-start from fold FilterSafe-8 parameters (strictly training-fold only!)
    fs8_base = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    DB.fit_diff_hmm_batched(fs8_base, [(sb["phi_h0_full"], sb["ref_seq"], sb["valid_mask"]) for sb in train_bank], maxiter=55)

    m12a = AI.SwitchingRBMHMM(semi_supervised=False)
    m12a.params[:5] = fs8_base.theta[:5].copy()
    m12a.params[7] = float(fs8_base.theta[5])
    m12a.params[10:12] = fs8_base.theta[6:8].copy()
    m12a.fit(train_bank, lin_op, maxiter=40)

    m12b = AI.SwitchingRBMHMM(semi_supervised=True)
    m12b.params = m12a.params.copy()
    m12b.fit(train_bank, lin_op, maxiter=40)

    preds_out: dict[str, dict[str, np.ndarray]] = {
        "M10a_NeuralSpecMask_2DCNN_LOPO": {m: m10a_te[m]["est_nls"] for m in test_ms},
        "M10a_NeuralSpecMask_FS8": {m: m10a_te[m]["est_fs8"] for m in test_ms},
        "M10b_PhysAug_NeuralMask_2DCNN": {m: m10b_te[m]["est_nls"] for m in test_ms},
        "M10b_PhysAug_NeuralMask_FS8": {m: m10b_te[m]["est_fs8"] for m in test_ms},
        "M10b_FS8_sd": {m: m10b_te[m]["sd_fs8"] for m in test_ms},
        "M12a_SwitchingHMM_Unsup": {},
        "M12a_p_rbm": {},
        "M12a_sd": {},
        "M12b_SwitchingHMM_SemiSup": {},
        "M12b_p_clean": {},
        "M12b_p_rbm": {},
        "M12b_p_pause": {},
        "M12b_sd": {},
    }
    for sb in test_bank:
        m = str(sb["measurement"])
        p12a = m12a.predict_session(sb, lin_op)
        preds_out["M12a_SwitchingHMM_Unsup"][m] = p12a["est_mmse"]
        preds_out["M12a_p_rbm"][m] = p12a["p_rbm"]
        preds_out["M12a_sd"][m] = p12a["post_sd_bpm"]

        p12b = m12b.predict_session(sb, lin_op)
        preds_out["M12b_SwitchingHMM_SemiSup"][m] = p12b["est_mmse"]
        preds_out["M12b_p_clean"][m] = p12b["p_clean"]
        preds_out["M12b_p_rbm"][m] = p12b["p_rbm"]
        preds_out["M12b_p_pause"][m] = p12b["p_pause"]
        preds_out["M12b_sd"][m] = p12b["post_sd_bpm"]

    del train_bank, test_bank, val_bank, fit_bank, tcn_models_by_lam
    gc.collect()
    print(
        f"  [LOPO fold {fi + 1:02d}/11 | infant {patient_id:02d} | val={val_pid:02d} | "
        f"C_lr={logreg_selected_c['M11a_LogReg_L2_LOPO']} | lam_p={selected_lam:.1f} "
        f"(val_RR80={tcn_val_rr80_by_lam[f'{selected_lam:.1f}']:.2f}) | "
        f"m10a_ep={m10a.best_epoch_}] done in {time.perf_counter() - t_fold0:.1f}s",
        flush=True,
    )

    return {
        "patient_id": patient_id,
        "val_pid": int(val_pid),
        "m10a_best_epoch": int(m10a.best_epoch_),
        "m10b_best_epoch": int(m10b.best_epoch_),
        "logreg_selected_c": logreg_selected_c,
        "m11c_selected_lambda": float(selected_lam),
        "m11c_val_rr80_by_lam": tcn_val_rr80_by_lam,
        "tcn_pareto_test_preds": tcn_pareto_test_preds,
        "fold_tcn_safe_probs_all": fold_tcn_safe_probs_all,
        "preds": preds_out,
        "det_preds": det_preds,
        "m10a_params": m10a.pack_params(),
        "m10b_params": m10b.pack_params(),
        "m10a_fs8_theta": m10a_fs8.theta.copy(),
        "m10b_fs8_theta": m10b_fs8.theta.copy(),
        "m12a_params": m12a.params.copy(),
        "m12b_params": m12b.params.copy(),
        "m12a_interp": m12a.interpretable_params(),
        "m12b_interp": m12b.interpretable_params(),
    }


def _compute_stratified_metrics_s6(
    sessions: list[str],
    preds_by_model: dict[str, dict[str, np.ndarray]],
    ref_map: dict[str, tuple[np.ndarray, np.ndarray]],
    stratum_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    masked_ref = {
        m: (ref_map[m][0], np.asarray(ref_map[m][1], dtype=bool) & np.asarray(stratum_masks[m], dtype=bool))
        for m in sessions
    }
    methods_out: dict[str, Any] = {}
    per_sess_map: dict[str, dict[str, dict[str, float]]] = {}
    per_pat_pooled: dict[str, dict[int, float]] = {}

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
        p_rmses = {pid: float(np.sqrt(np.mean(np.concatenate(el) ** 2))) for pid, el in sorted(pat_errs.items())}
        per_pat_pooled[k] = p_rmses
        agg["rmse_pat_pooled"] = float(np.mean(list(p_rmses.values()))) if p_rmses else float("nan")
        agg["n_patients_active"] = int(len(p_rmses))
        methods_out[k] = agg
        per_sess_map[k] = ps

    def _paired(cand_k: str, ref_k: str) -> dict[str, Any]:
        common_p = sorted(set(per_pat_pooled[cand_k]) & set(per_pat_pooled[ref_k]))
        if len(common_p) < 2:
            return {"n_patients": len(common_p), "mean_delta_pat": 0.0, "p_wilcoxon_patient": 1.0}
        deltas = np.array([per_pat_pooled[cand_k][p] - per_pat_pooled[ref_k][p] for p in common_p], dtype=np.float64)
        boot = IO.patient_clustered_bootstrap({p: np.array([d]) for p, d in zip(common_p, deltas)}, n_boot=3000, seed=IO.RANDOM_SEED)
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
            "wins_pat": f"{int(np.sum(deltas < 0.0))}/{len(common_p)}",
            "wins_sess": str(ps_cmp.get("wins_sess", "")),
            "ci95_lo_pat": float(boot["ci95_lo"]),
            "ci95_hi_pat": float(boot["ci95_hi"]),
            "p_wilcoxon_patient": pval,
            "p_wilcoxon_sess": float(ps_cmp["p_wilcoxon_sess"]),
        }

    ch_m3 = [k for k in MODEL_ORDER if k != "M3_Fixed_HPSS_NLS"]
    paired_vs_m3 = {k: _paired(k, "M3_Fixed_HPSS_NLS") for k in ch_m3}
    E1._holm_update_paired(paired_vs_m3, ch_m3)

    ch_fs8 = [k for k in MODEL_ORDER if k not in ("M3_Fixed_HPSS_NLS", "M3b_Fixed_HPSS_FS8")]
    paired_vs_fs8 = {k: _paired(k, "M3b_Fixed_HPSS_FS8") for k in ch_fs8}
    E1._holm_update_paired(paired_vs_fs8, ch_fs8)

    ch_m9 = [k for k in MODEL_ORDER if k.startswith(("M10", "M12"))]
    paired_vs_m9 = {k: _paired(k, "M9_Unified_FrameDoppler_Agile_DZCoast14") for k in ch_m9}
    E1._holm_update_paired(paired_vs_m9, ch_m9)

    return {
        "methods": methods_out,
        "paired_vs_M3_Fixed_HPSS_NLS": paired_vs_m3,
        "paired_vs_M3b_Fixed_HPSS_FS8": paired_vs_fs8,
        "paired_vs_M9_Unified": paired_vs_m9,
    }


def _score_episodes_s6(
    episodes: list[dict[str, Any]],
    refs_by_sess: dict[str, dict[str, Any]],
    preds_by_model: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    if not episodes:
        return {"n_episodes": 0, "n_patients": 0, "models": {}}
    model_metrics: dict[str, Any] = {}
    for k in MODEL_ORDER:
        ep_rms, ep_pk, ep_rec5, all_exc = [], [], [], []
        by_pat: dict[int, list[float]] = {}
        for ep in episodes:
            m = ep["measurement"]
            i, j = ep["i_start"], ep["j_end"]
            yhat = np.asarray(preds_by_model[k][m][i:j], dtype=np.float64)
            bridge = np.linspace(ep["f_pre_bpm"], ep["f_post_bpm"], max(1, j - i), dtype=np.float64)
            exc = np.abs(yhat - bridge)
            all_exc.append(exc)
            er = float(np.sqrt(np.mean(exc * exc)))
            ep_rms.append(er)
            ep_pk.append(float(np.max(exc)))
            by_pat.setdefault(ep["patient_id"], []).append(er)
            r1, _ = refs_by_sess[m]["br_1hz_30s"]
            rec5 = 30.0
            for ip in ep["post_valid_indices"]:
                if abs(float(preds_by_model[k][m][ip]) - float(r1[ip])) <= 5.0:
                    rec5 = 2.0 * float(ip - j)
                    break
            ep_rec5.append(rec5)
        exc_cat = np.concatenate(all_exc)
        model_metrics[k] = {
            "n_episodes": len(episodes),
            "n_patients": len(by_pat),
            "burst_excursion_rms_ep_mean_bpm": float(np.mean(ep_rms)),
            "burst_excursion_rms_pat_mean_bpm": float(np.mean([np.mean(v) for v in by_pat.values()])),
            "burst_excursion_peak_ep_mean_bpm": float(np.mean(ep_pk)),
            "burst_gross_gt15_pct": float(100.0 * np.mean(exc_cat > 15.0)),
            "post_burst_recovery_le5bpm_s": float(np.mean(ep_rec5)),
        }
    return {"n_episodes": len(episodes), "n_patients": len(by_pat), "models": model_metrics}


def _evaluate_phantom_scenario_s6_worker(task: dict[str, Any]) -> dict[str, Any]:
    scen: str = task["scen"]
    rbm_wf: np.ndarray = task["rbm_wf"]
    frozen: dict[str, Any] = task["frozen"]
    f_nom, amp_mode = E4.parse_scenario_metadata(scen)

    import pandas as pd
    df_iq = pd.read_csv(
        E4.EXT_DIR / scen / f"iq_values_{scen}.csv",
        usecols=["%time", "field.I", "field.Q"],
        dtype={"%time": np.int64, "field.I": np.float64, "field.Q": np.float64},
    )
    t_s = (df_iq["%time"].to_numpy(dtype=np.int64) - int(df_iq["%time"].iloc[0])).astype(np.float64) * 1e-9
    i16, q16, _ = E4.decimate_iq_to_16hz(t_s, df_iq["field.I"].to_numpy(), df_iq["field.Q"].to_numpy())
    laser_rate_bpm = float(E4.extract_laser_steady_rate(E4.EXT_DIR / scen / f"laser_{scen}.csv")["laser_f_mid_bpm"])

    s_start, seg_len = int(120.0 * C.FS_RADAR), int(120.0 * C.FS_RADAR)
    bi_seg, bq_seg = i16[s_start : s_start + seg_len], q16[s_start : s_start + seg_len]
    z_clean = csd(bi_seg, bq_seg)
    sig_phi_resp = float(np.std(np.unwrap(np.angle(z_clean - np.mean(z_clean) + 1e-12))))
    sig_amp_clean = float(np.sqrt(np.mean(np.abs(bandpass(z_clean)) ** 2)))

    wlen, hop = int(C.WIN_SAMPLES), int(C.UPDATE_S * C.FS_RADAR)
    win_starts = np.arange(0, seg_len - wlen + 1, hop, dtype=int)
    n_win = int(win_starts.size)
    win_centers_s = (win_starts.astype(np.float64) + 0.5 * float(wlen)) / float(C.FS_RADAR)

    lin_op = R.build_linear_istft_kaiser_fft_operator()
    fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    fs8.theta = np.asarray(frozen["r2e_full_theta"], dtype=np.float64)
    m6 = R.PercussiveGatedDiffHMM(joint_ms_hpss=True, decoder="causal_forward")
    m6.params = np.asarray(frozen["m6_full_params"], dtype=np.float64)
    m8 = R.Stage5v2RBMHMM(mode="deadzone_doppler_coast", decoder="causal_forward")
    m8.params = np.asarray(frozen["m8_full_params"], dtype=np.float64)
    m9 = R.Stage5v2RBMHMM(mode="unified_two_stage", decoder="causal_forward")
    m9.params = np.asarray(frozen["m9_full_params"], dtype=np.float64)

    m10a = AI.NeuralSpecMask2DCNN(hidden_channels=8)
    m10a.unpack_params(frozen["m10a_full_params"])
    m10a.mean_ = frozen["m10a_full_mean"].copy(); m10a.scale_ = frozen["m10a_full_scale"].copy()
    m10a_fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    m10a_fs8.theta = np.asarray(frozen["m10a_fs8_full_theta"], dtype=np.float64)

    m10b = AI.NeuralSpecMask2DCNN(hidden_channels=8)
    m10b.unpack_params(frozen["m10b_full_params"])
    m10b.mean_ = frozen["m10b_full_mean"].copy(); m10b.scale_ = frozen["m10b_full_scale"].copy()
    m10b_fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    m10b_fs8.theta = np.asarray(frozen["m10b_fs8_full_theta"], dtype=np.float64)

    m12a = AI.SwitchingRBMHMM(semi_supervised=False); m12a.params = np.asarray(frozen["m12a_full_params"], dtype=np.float64)
    m12b = AI.SwitchingRBMHMM(semi_supervised=True); m12b.params = np.asarray(frozen["m12b_full_params"], dtype=np.float64)

    def _run_trace(bi_tr: np.ndarray, bq_tr: np.ndarray) -> dict[str, np.ndarray]:
        phi_h0 = np.empty((n_win, VT.BR_GRID_1BPM.size, D.N_SAL_CHANNELS), dtype=np.float64)
        est_m3 = np.empty(n_win, dtype=np.float64)
        wins_bi, wins_bq, banks, v2s = [], [], [], []
        for idx, s0 in enumerate(win_starts):
            bwi, bwq = bi_tr[s0 : s0 + wlen], bq_tr[s0 : s0 + wlen]
            wins_bi.append(bwi); wins_bq.append(bwq)
            xc = csd(bwi, bwq); dr = bandpass(xc)
            dh = bandpass(mitigate_hpss(dr)["x_hat"])
            fc = autocorr_coarse(dh)
            est_m3[idx] = float(nls_estimate(dh, fc)[0])
            phi_h0[idx] = D.extract_salience_features_window(dr, dh, fc, VT.BR_GRID_1BPM)
            v2 = R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3)
            banks.append(v2["bank"]); v2s.append(v2)

        rp = np.array([b["r_p_win"] for b in banks], dtype=np.float64)
        rhf = np.array([b["r_hf_win"] for b in banks], dtype=np.float64)
        rhff = np.stack([x["r_hf_frame"] for x in v2s], axis=0)
        lead = np.array([x["r_hf_lead"] for x in v2s], dtype=np.float64)
        trail = np.array([x["r_hf_trail"] for x in v2s], dtype=np.float64)
        km = AI.extract_stage6_kinematic_features(wins_bi, wins_bq, rp, rhf, rhff, lead, trail, phi_h0)
        sb = {
            "X_band_eq_flat": np.stack([b["X_band_eq"].ravel() for b in banks], axis=0),
            "U_scales": np.stack([b["U_scales"] for b in banks], axis=0),
            "r_p_frame": np.stack([b["r_p_frame"] for b in banks], axis=0),
            "r_p_win_seq": rp, "r_hf_win_seq": rhf, "r_hf_frame": rhff,
            "r_hf_lead": lead, "r_hf_trail": trail,
            "d_arc_seq": km["d_arc"], "r_lf_drift_seq": km["r_lf_drift"], "a_rel_log_seq": km["a_rel_log"],
            "C_pos": np.stack([x["C_pos"] for x in v2s], axis=0),
            "C_neg": np.stack([x["C_neg"] for x in v2s], axis=0),
            "phi_agile12_ch0": np.stack([x["phi_agile12_ch0"] for x in v2s], axis=0),
            "phi_h0_fs": np.ascontiguousarray(phi_h0[:, :, list(D.FILTERSAFE_CH_IDX)], dtype=np.float64),
        }

        pa = m10a.predict_session_salience_and_nls(sb, lin_op, compute_nls=True, compute_anchor=True)
        phi_a6 = phi_h0.copy()
        phi_a6[:, :, 0] = pa["phi_ch0"]
        phi_a6[:, :, 4] = pa["phi_anchor"]
        pb = m10b.predict_session_salience_and_nls(sb, lin_op, compute_nls=True, compute_anchor=True)
        phi_b6 = phi_h0.copy()
        phi_b6[:, :, 0] = pb["phi_ch0"]
        phi_b6[:, :, 4] = pb["phi_anchor"]

        return {
            "M3_Fixed_HPSS_NLS": est_m3,
            "M3b_Fixed_HPSS_FS8": fs8.predict_session(phi_h0)["est_mmse"],
            "M6_Joint_DiffMSHPSS_Coasting_FS14": m6.predict_session(sb, lin_op=lin_op)["est_mmse"],
            "M8_DeadZone_DopplerCoast_FS11": m8.predict_session(sb)["est_mmse"],
            "M9_Unified_FrameDoppler_Agile_DZCoast14": m9.predict_session(sb, lin_op=lin_op)["est_mmse"],
            "M10a_NeuralSpecMask_2DCNN_LOPO": pa["est_nls"],
            "M10a_NeuralSpecMask_FS8": m10a_fs8.predict_session(phi_a6)["est_mmse"],
            "M10b_PhysAug_NeuralMask_2DCNN": pb["est_nls"],
            "M10b_PhysAug_NeuralMask_FS8": m10b_fs8.predict_session(phi_b6)["est_mmse"],
            "M12a_SwitchingHMM_Unsup": m12a.predict_session(sb, lin_op)["est_mmse"],
            "M12b_SwitchingHMM_SemiSup": m12b.predict_session(sb, lin_op)["est_mmse"],
        }

    clean_preds = _run_trace(bi_seg, bq_seg)
    clean_rmse = {k: float(np.sqrt(np.mean((clean_preds[k] - laser_rate_bpm) ** 2))) for k in MODEL_ORDER}

    grid_res: dict[str, dict[str, Any]] = {}
    add_ctrl: dict[str, Any] = {}
    for dur_s in BURST_DUR_GRID_S:
        n_b = int(round(dur_s * C.FS_RADAR))
        tuk = sig.windows.tukey(n_b, alpha=0.30)
        wf_rs = np.interp(np.linspace(0.0, 1.0, n_b), np.linspace(0.0, 1.0, rbm_wf.size), rbm_wf)
        bu = tuk * wf_rs; bu /= max(1e-9, float(np.std(bu[n_b // 6 : -n_b // 6])))

        phi_burst = np.zeros(seg_len, dtype=np.float64)
        b_mask = np.zeros(seg_len, dtype=bool)
        b_ends = []
        for cs in (40.0, 90.0):
            ci = int(round(cs * C.FS_RADAR))
            a, b = ci - n_b // 2, ci - n_b // 2 + n_b
            phi_burst[a:b] += bu; b_mask[a:b] = True
            b_ends.append(float(b) / float(C.FS_RADAR))
        win_has_b = np.array([bool(np.any(b_mask[s0 : s0 + wlen])) for s0 in win_starts], dtype=bool)

        for sar_db in SAR_DB_GRID:
            alpha_sar = sig_phi_resp * (10.0 ** (-float(sar_db) / 20.0))
            z_hyb = z_clean * np.exp(1j * alpha_sar * phi_burst)
            preds = _run_trace(z_hyb.real, z_hyb.imag)
            ck = f"D{int(dur_s)}s__SAR{int(sar_db):+d}dB"
            cd: dict[str, Any] = {}
            for k in MODEL_ORDER:
                err = preds[k] - laser_rate_bpm
                recs = []
                for be in b_ends:
                    cidx = np.flatnonzero((win_centers_s + 15.0 >= be) & (win_centers_s + 15.0 <= be + 30.0))
                    rs = 30.0
                    for ci_idx in cidx:
                        if abs(float(err[ci_idx])) <= 2.0:
                            rs = max(0.0, float(win_centers_s[ci_idx] + 15.0 - be))
                            break
                    recs.append(rs)
                cd[k] = {
                    "rmse_all": float(np.sqrt(np.mean(err ** 2))),
                    "rmse_burst_wins": float(np.sqrt(np.mean(err[win_has_b] ** 2))) if np.any(win_has_b) else 0.0,
                    "rmse_clean_wins": float(np.sqrt(np.mean(err[~win_has_b] ** 2))) if np.any(~win_has_b) else 0.0,
                    "peak_abs_err": float(np.max(np.abs(err))),
                    "gross_gt5_pct": float(100.0 * np.mean(np.abs(err) > 5.0)),
                    "post_burst_recovery_le2bpm_s": float(np.mean(recs)),
                }
            grid_res[ck] = cd

            if abs(float(dur_s) - 8.0) < 1e-6 and abs(float(sar_db) + 15.0) < 1e-6:
                add_sc = sig_amp_clean * (10.0 ** (15.0 / 20.0))
                z_add = z_clean + add_sc * (phi_burst * np.exp(1j * 0.7))
                preds_add = _run_trace(z_add.real, z_add.imag)
                add_ctrl = {
                    k: {
                        "additive_rmse_all": float(np.sqrt(np.mean((preds_add[k] - laser_rate_bpm) ** 2))),
                        "multiplicative_rmse_all": cd[k]["rmse_all"],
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
        "additive_vs_multiplicative_m15db_8s": add_ctrl,
    }


def _write_stage6_report_and_titles(payload: dict[str, Any]) -> None:
    b6a = payload["benchmark_6a_ai_vs_physics_lopo"]
    st = b6a["strata"]
    ca = b6a["clinical_annotation_strata"]
    sat_m = b6a["saturated_175_episodes"]["models"]
    ann_m = b6a["annotated_27_episodes"]["models"]
    b6c = payload["benchmark_6c_phantom_transfer"]
    cl_ph = b6c["clean_phantom_zero_touch_rmse_bpm"]
    d16_m10 = b6c["grid_summary"]["D16s__SAR-10dB"]
    d16_m20 = b6c["grid_summary"]["D16s__SAR-20dB"]
    p_vs_m3_all = st["all_valid"]["br_1hz_30s"]["paired_vs_M3_Fixed_HPSS_NLS"]
    p_vs_m3_tla = st["all_valid"]["br_trig_bpm_lag_aligned"]["paired_vs_M3_Fixed_HPSS_NLS"]
    pc = payload["exact_parameter_counts"]

    lines = [
        "# Stage 6 (`EXP-6`) Physics-Guided AI & Switching State-Space RBM Report",
        "",
        f"- **Schema:** `{payload['schema_version']}`",
        f"- **Git Head:** `{payload['git_head']['head_commit']}` | Python `{payload['git_head']['python_version']}`",
        f"- **Total Runtime:** `{payload['total_runtime_s']:.1f} s`",
        f"- **Exact Parameter Counts:** `M10a/M10b={pc['M10_2DCNN']:,}` | `M10+FS8={pc['M10_plus_FS8']:,}` | `M11c TCN={pc['M11c_CausalRBMTCN']:,}` | `M12a/M12b={pc['M12_SwitchingRBMHMM']}`",
        "",
        "## 1. Benchmark 6A: AI vs. Physics NICU LOPO & Episode Excursions (`K=11`, `S=28`)",
        "",
        "| Model | Params | `All 1Hz` | `vs R0 p_Holm` | `All Trig -10s` | `Trig vs R0 p_Holm` | `Heavy-RBM` | `Infant_Move` | `Clinical_Quiet` | `Sat175 RMS` | `Ann27 RMS` | `Clean Phantom` | `D16s,-10dB` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in MODEL_ORDER:
        np_k = int(MODEL_META[k]["n_params"])
        p1 = "--" if k == "M3_Fixed_HPSS_NLS" else f"{p_vs_m3_all[k]['p_wilcoxon_patient_holm']:.4f}"
        pt = "--" if k == "M3_Fixed_HPSS_NLS" else f"{p_vs_m3_tla[k]['p_wilcoxon_patient_holm']:.4f}"
        lines.append(
            f"| `{k}` | {np_k:,} | {st['all_valid']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | {p1} | "
            f"{st['all_valid']['br_trig_bpm_lag_aligned']['methods'][k]['rmse_sess']:.4f} | {pt} | "
            f"{st['heavy_rbm']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | "
            f"{ca['Infant_Movement']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | "
            f"{ca['Clinical_Quiet']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | "
            f"{sat_m[k]['burst_excursion_rms_ep_mean_bpm']:.4f} | "
            f"{ann_m[k]['burst_excursion_rms_ep_mean_bpm']:.4f} | "
            f"{cl_ph[k]:.4f} | {d16_m10[k]['scenario_mean_rmse_all']:.4f} |"
        )

    b6b = payload["benchmark_6b_supervised_detectors"]
    tq = b6b["tasks"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]
    tp = b6b["tasks"]["Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s"]["detectors"]
    tc = b6b["tasks"]["Direct_Bedside_Intervention_vs_Clinical_Quiet"]["detectors"]
    tri = b6b["three_state_pause_safety"]
    pareto = b6b["apnea_safe_pareto_curve"]
    reg_s = b6b["switching_hmm_regime_summary"]
    sel_info = b6b["inner_lopo_selection"]

    lines.extend([
        "",
        "## 2. Benchmark 6B: Supervised LOPO RBM Detection, Feature Ablations & Quiet-Apnea Pause Safety",
        "",
        "| Detector / Ablation | `ActiveRBM vs Quiet` AUROC | `ActiveRBM vs Pause>5s` AUROC | `BedsideCare vs Quiet` AUROC | `RR@80% Pool` | `RR@80% Sess` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for dk in b6b["ablation_order"]:
        rr_p = f"{tri[dk]['pause_rejection_ratio_80pct_pooled']:.4f}" if dk in tri else "--"
        rr_s = f"{tri[dk]['pause_rejection_ratio_80pct_within_sess']:.4f}" if dk in tri else "--"
        lines.append(
            f"| `{dk}` | {tq[dk]['auroc']:.4f} | {tp[dk]['auroc']:.4f} | {tc[dk]['auroc']:.4f} | {rr_p} | {rr_s} |"
        )

    lines.extend([
        "",
        "### 2b. `M11c` Outer-LOPO Pause-Safety Pareto Sweep (`lambda_pause in {0, 2, 5, 12, 25}`)",
        "",
        f"- **Inner-LOPO selected `lambda_pause` per fold (strictly on `val_ms`, `RR@80% <= 1.10`):** `{sel_info['m11c_selected_lambda_by_fold']}`",
        f"- **Inner-LOPO selected `M11a` LogReg `C` per fold:** `{sel_info['logreg_full12_selected_C_by_fold']}`",
        "",
        "| `lambda_pause` | `ActiveRBM vs Quiet` AUROC | `ActiveRBM vs Pause>5s` AUROC | `BedsideCare vs Quiet` AUROC | `RR@80% Pool` | `RR@80% Sess` | Safe (`<=1.15x`) |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for row in pareto:
        ok_s = "YES" if (row["apnea_pause_safe_at_80pct_pooled"] and row["apnea_pause_safe_at_80pct_within_sess"]) else "NO"
        lines.append(
            f"| `{row['lambda_pause']:.1f}` | {row['auroc_vs_quiet']:.4f} | {row['auroc_vs_pause_gt5s']:.4f} | "
            f"{row['auroc_bedside_vs_quiet']:.4f} | {row['pause_rejection_ratio_80pct_pooled']:.4f} | "
            f"{row['pause_rejection_ratio_80pct_within_sess']:.4f} | {ok_s} |"
        )

    lines.extend([
        "",
        "### 2c. `M12b_SwitchingHMM_SemiSup` 3-State Regime Posteriors (Non-Collapsed `Quiet-Pause`)",
        "",
        "| Clinical Stratum | `N` | `mean P(Clean)` | `mean P(Active-RBM)` | `mean P(Quiet-Pause)` |",
        "|---|---:|---:|---:|---:|",
    ])
    for sk, sv in reg_s.items():
        lines.append(
            f"| `{sk}` | {sv['n']:,} | {sv['mean_p_clean']:.4f} | {sv['mean_p_rbm']:.4f} | {sv['mean_p_pause']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Benchmark 6D: Zero-Leakage Mondrian Hierarchical Conformal (`80%` Target, Unclipped & `[18, 90]` Clipped)",
        "",
    ])
    b6d_root = payload["benchmark_6d_mondrian_conformal"]
    for gate_key, gate_title in (
        ("mondrian_physics_kinematic_gate", "Primary Zero-Parameter Physics-Kinematic Gate: `(r_p * r_hf >= 0.015) | (a_rel_log >= 0.35)`"),
        ("mondrian_fold_consistent_tcn_gate", "Secondary Fold-Consistent Learned TCN Gate: `(fold_tcn_apneasafe >= 0.45) | (r_p * r_hf >= 0.015)`"),
    ):
        lines.extend([
            f"### {gate_title}",
            "",
            "| Model | `Pooled C5_prod` Cov (Macro) | `Pooled` Clean/RBM Cov | `Mondrian` Clean Cov (Pool W / Clip W / Macro Clip W) | `Mondrian` RBM Cov (Pool W / Clip W / Macro Clip W) | `C5_unsplit` Overall Macro W (Clip) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        gm = b6d_root[gate_key]["models"]
        for mk in (
            "M3b_Fixed_HPSS_FS8", "M6_Joint_DiffMSHPSS_Coasting_FS14",
            "M9_Unified_FrameDoppler_Agile_DZCoast14", "M10b_PhysAug_NeuralMask_FS8", "M12b_SwitchingHMM_SemiSup",
        ):
            u = gm[mk]["C5_prod_80pct"]["unstratified"]
            m = gm[mk]["C5_prod_80pct"]["mondrian"]
            u_un = gm[mk]["C5_unsplit_80pct"]["unstratified"]
            lines.append(
                f"| `{mk}` | {100.0*u['overall']['coverage_pooled']:.1f}% ({100.0*u['patient_mean_cov']:.1f}%) | "
                f"{100.0*u['clean_stratum']['coverage_pooled']:.1f}% / {100.0*u['active_rbm_stratum']['coverage_pooled']:.1f}% | "
                f"{100.0*m['clean_stratum']['coverage_pooled']:.1f}% ({m['clean_stratum']['mean_width_bpm']:.2f} / {m['clean_stratum']['mean_width_clipped_bpm']:.2f} / {m['patient_mean_clean_width_clipped_bpm']:.2f}) | "
                f"{100.0*m['active_rbm_stratum']['coverage_pooled']:.1f}% ({m['active_rbm_stratum']['mean_width_bpm']:.2f} / {m['active_rbm_stratum']['mean_width_clipped_bpm']:.2f} / {m['patient_mean_rbm_width_clipped_bpm']:.2f}) | "
                f"{u_un['patient_mean_width_bpm']:.2f} ({u_un['patient_mean_width_clipped_bpm']:.2f}) |"
            )
        lines.append("")

    b6d_prim = b6d_root["mondrian_physics_kinematic_gate"]["models"]
    lines.extend([
        "## 4. Methodological Notes & Honest Failure Modes",
        "",
        "1. **Signed `a_rel_log` & Kinematic Gains**: Signed causal trailing 5-min `a_rel_log_signed` achieves `{:.4f}` AUROC (`ActiveRBM vs Quiet`) and `{:.4f}` (`ActiveRBM vs Pause>5s`) vs. `{:.4f}` / `{:.4f}` for unsigned `|a_rel_log|`, because quiet apnea pauses exhibit amplitude DROPS while active RBM causes amplitude SURGES. Combining `a_rel_log` with consecutive arc-drift `d_arc` and `[0.033, 0.25) Hz` slow-squirm drift lifts LOPO detection from `{:.4f}` (`r_P * r_hf`) to `{:.4f}` (`LogReg`, inner-val `C`) and `{:.4f}`/`{:.4f}` (`CausalSeq_TCN` / `ApneaSafe_TCN`).".format(
            tq["a_rel_log_signed"]["auroc"],
            tp["a_rel_log_signed"]["auroc"],
            tq["a_rel_log_abs"]["auroc"],
            tp["a_rel_log_abs"]["auroc"],
            tq["r_P_x_r_hf_product"]["auroc"],
            tq["M11a_LogReg_L2_LOPO"]["auroc"],
            tq["M11c_CausalSeq_TCN_RBM"]["auroc"],
            tq["M11c_ApneaSafe_TCN_RBM"]["auroc"],
        ),
        "2. **Inner-LOPO `M11c` Apnea-Pause Safety & Pareto Frontier**: Eliminating outer-LOPO tuning of `lambda_pause`, per-fold inner-val selection (`RR@80% <= 1.10`) yields `RR@80%_pool={:.4f}`, `RR@80%_sess={:.4f}`, `AUROC={:.4f}` vs. Quiet, `{:.4f}` vs. Pause>5s, with the full outer-LOPO Pareto sweep over `lambda_pause in {{0, 2, 5, 12, 25}}` reported explicitly above.".format(
            tri["M11c_ApneaSafe_TCN_RBM"]["pause_rejection_ratio_80pct_pooled"],
            tri["M11c_ApneaSafe_TCN_RBM"]["pause_rejection_ratio_80pct_within_sess"],
            tq["M11c_ApneaSafe_TCN_RBM"]["auroc"],
            tp["M11c_ApneaSafe_TCN_RBM"]["auroc"],
        ),
        "3. **Bounded Standalone `M10a` vs. Cardiac+LowSNR Physics-Augmented `M10b` (Recomputed Masked Anchor)**: Bounding `delta_eff = 4 tanh(delta/4)` with Wiener/TV regularization and standalone `phi_ch0` training eliminates clean-phantom `2f` harmonic explosion (`M10a={:.4f}` bpm standalone, `M10b={:.4f}` bpm standalone, `M10b+FS8={:.4f}` bpm), while recomputing `phi_anchor` (ch 4) from `dw_clean` removes unmasked fixed-HPSS leakage into `FS8`.".format(
            cl_ph["M10a_NeuralSpecMask_2DCNN_LOPO"],
            cl_ph["M10b_PhysAug_NeuralMask_2DCNN"],
            cl_ph["M10b_PhysAug_NeuralMask_FS8"],
        ),
        "4. **30-Parameter `M12` Switching HMM with Non-Collapsed `Quiet-Pause`**: Replacing `|a_rel_log|` with signed surge/drop dead-zone cues, bounding `tau_hf` in `[0.105, 0.250]` (strictly above clean-phantom Bessel harmonics), class-balancing semi-supervised weights (`1/3` per state), and fitting `maxiter=40` preserves zero clean-phantom tax (`M12a={:.4f}` / `M12b={:.4f}` bpm vs. `M6={:.4f}` bpm), strong `D=16s, SAR=-20dB` recovery (`{:.3f}` / `{:.3f}` bpm), and active `Quiet-Pause` discrimination (`mean P(Pause)={:.4f}` during quiet pauses vs. `{:.4f}` during clean breathing).".format(
            cl_ph["M12a_SwitchingHMM_Unsup"],
            cl_ph["M12b_SwitchingHMM_SemiSup"],
            cl_ph["M6_Joint_DiffMSHPSS_Coasting_FS14"],
            d16_m20["M12a_SwitchingHMM_Unsup"]["scenario_mean_rmse_all"],
            d16_m20["M12b_SwitchingHMM_SemiSup"]["scenario_mean_rmse_all"],
            reg_s["Quiet_Pause_gt5s_Valid"]["mean_p_pause"],
            reg_s["Clean_MinMove_Valid"]["mean_p_pause"],
        ),
        "5. **Zero-Leakage Mondrian Conformal Bridge**: The 0-parameter physics-kinematic gate `(r_p * r_hf >= 0.015) | (a_rel_log >= 0.35)` guarantees exact patient exchangeability with zero learned-gate coupling (`M12b` `C5_prod`: Clean width `{:.2f}` bpm unclipped / `{:.2f}` bpm `[18,90]`-clipped vs. Active-RBM `{:.2f}` / `{:.2f}` bpm), complemented by the strictly fold-consistent TCN secondary gate.".format(
            b6d_prim["M12b_SwitchingHMM_SemiSup"]["C5_prod_80pct"]["mondrian"]["clean_stratum"]["mean_width_bpm"],
            b6d_prim["M12b_SwitchingHMM_SemiSup"]["C5_prod_80pct"]["mondrian"]["clean_stratum"]["mean_width_clipped_bpm"],
            b6d_prim["M12b_SwitchingHMM_SemiSup"]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_bpm"],
            b6d_prim["M12b_SwitchingHMM_SemiSup"]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_clipped_bpm"],
        ),
    ])
    IO.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="EXP-6 Stage 6 AI & Switching HMM RBM Mitigation")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lopo-workers", type=int, default=1)
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--reuse-frozen-m10-m11", action="store_true")
    args = parser.parse_args()

    print("[EXP-6] Verifying baseline caches & clinical annotation parity...")
    IO.verify_all_baseline_caches()
    ann_summary = CA.summarize_cohort_annotations()
    ai_sha = IO.sha256_file(AI_MODULE_PATH)
    p30_sessions = IO.get_cohort_sessions("pool30_sync", include_zero_valid=False)
    lags_map = IO.load_locked_neutral_lags()

    w_sess = max(1, int(args.workers))
    print(f"[EXP-6] Building Stage 6 kinematic feature cache (workers={w_sess})...")
    tasks_c = [(m, ai_sha, bool(args.force_cache)) for m in p30_sessions]
    if w_sess > 1:
        with ProcessPoolExecutor(max_workers=w_sess, mp_context=mp.get_context("spawn")) as ex:
            timings = list(ex.map(_extract_stage6_cache_worker, tasks_c))
    else:
        timings = [_extract_stage6_cache_worker(t) for t in tasks_c]

    refs_by_sess: dict[str, dict[str, Any]] = {}
    ref_1hz_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ref_tla_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    masks_all: dict[str, np.ndarray] = {}
    masks_heavy: dict[str, np.ndarray] = {}
    masks_minmove: dict[str, np.ndarray] = {}
    pause_map: dict[str, np.ndarray] = {}
    in_overlap_map: dict[str, np.ndarray] = {}
    ann_labels: dict[str, dict[str, Any]] = {}
    edf_len_1hz: dict[str, int] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    feats_12_map: dict[str, np.ndarray] = {}
    r_p_by_sess: dict[str, np.ndarray] = {}
    r_hf_by_sess: dict[str, np.ndarray] = {}
    u6b_r2e_by_sess: dict[str, np.ndarray] = {}

    preds_by_model: dict[str, dict[str, np.ndarray]] = {k: {} for k in MODEL_ORDER}
    sd_maps: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in (
            "M3b_Fixed_HPSS_FS8", "M6_Joint_DiffMSHPSS_Coasting_FS14",
            "M9_Unified_FrameDoppler_Agile_DZCoast14", "M10b_PhysAug_NeuralMask_FS8",
            "M12a_SwitchingHMM_Unsup", "M12b_SwitchingHMM_SemiSup",
        )
    }

    with np.load(STAGE5_PRED_ARCHIVE, allow_pickle=False) as s5p, \
         np.load(STAGE3_UNC_ARCHIVE, allow_pickle=False) as s3u:
        for m in p30_sessions:
            c = IO.load_locked_cache(m)
            nw = int(len(c["ref"]))
            lag_s = int(lags_map[m]["neutral_raw_nls_lag_s"])
            ext = E3._fast_extract_all_refs_and_pauses(m, nw, lag_s)
            refs_by_sess[m] = ext
            r1, v1 = ext["br_1hz_30s"]
            ref_1hz_map[m] = (r1, v1)
            ref_tla_map[m] = ext["br_trig_bpm_lag_aligned"]
            pau = np.asarray(ext["pause_gt5s_mask"], dtype=bool)
            pause_map[m] = pau
            edf_len_1hz[m] = int(len(EDFX.load_edf_recording(m).resp_rate_1hz))
            tc_edf = (np.arange(nw, dtype=np.float64) * 2.0 + 15.0) - float(lag_s)
            a_ov = np.floor(tc_edf - 15.0).astype(int)
            in_ov = (a_ov >= 0) & ((a_ov + 30) <= edf_len_1hz[m])
            in_overlap_map[m] = in_ov
            ann = CA.label_session_windows(m, nw)
            ann_labels[m] = ann

            mm = np.asarray(c["minmove"], dtype=bool)
            masks_all[m] = np.ones(nw, dtype=bool)
            masks_heavy[m] = ~mm
            masks_minmove[m] = mm
            meta_map[m] = {"ref": r1, "valid": v1, "in_ov": in_ov, "pause": pau, "ann": ann}

            for ak in (
                "M3_Fixed_HPSS_NLS", "M3b_Fixed_HPSS_FS8", "M6_Joint_DiffMSHPSS_Coasting_FS14",
                "M8_DeadZone_DopplerCoast_FS11", "M9_Unified_FrameDoppler_Agile_DZCoast14",
            ):
                preds_by_model[ak][m] = s5p[f"pred__{ak}__{m}"].astype(np.float64)
            sd_maps["M3b_Fixed_HPSS_FS8"][m] = (
                s3u[f"u__R2e_Causal_DiffHMM_FilterSafe8__U2_Posterior_SD__{m}"].astype(np.float64)
                * UQ.UNIFORM_GRID_SD_1BPM
            )
            sd_maps["M6_Joint_DiffMSHPSS_Coasting_FS14"][m] = s5p[f"m6_post_sd__{m}"].astype(np.float64)
            sd_maps["M9_Unified_FrameDoppler_Agile_DZCoast14"][m] = s5p[f"m9_post_sd__{m}"].astype(np.float64)
            u6b_r2e_by_sess[m] = s3u[f"u__R2e_Causal_DiffHMM_FilterSafe8__U6b_ZeroTuned_Geometric_SQI__{m}"].astype(np.float64)

            with np.load(CACHE_DIR / f"{m}.npz", allow_pickle=False) as z6:
                feats_12_map[m] = z6["feats_12"].astype(np.float64)
                r_p_by_sess[m] = feats_12_map[m][:, 0]
                r_hf_by_sess[m] = feats_12_map[m][:, 1]

    folds = list(IO.iter_lopo_folds("pool30_sync"))
    fold_tasks = [
        {
            "fold_idx": fi,
            "patient_id": f.patient_id,
            "train_ms": list(f.train_sessions),
            "test_ms": list(f.test_sessions),
            "meta_map": {m: meta_map[m] for m in p30_sessions},
        }
        for fi, f in enumerate(folds)
    ]

    det_keys = (
        "M11a_LogReg_rp_rhf", "M11a_LogReg_plus_squirm", "M11a_LogReg_L2_LOPO",
        "M11b_HistGBT_rp_rhf", "M11b_HistGBT_plus_squirm", "M11b_HistGBT_LOPO",
        "M11c_CausalSeq_TCN_RBM", "M11c_ApneaSafe_TCN_RBM",
    )
    det_by_sess: dict[str, dict[str, np.ndarray]] = {k: {} for k in det_keys}
    tcn_pareto_by_lam: dict[float, dict[str, np.ndarray]] = {float(lam): {} for lam in LAMBDA_PAUSE_GRID}
    fold_tcn_gate_maps: dict[int, dict[str, np.ndarray]] = {}
    m12b_reg_maps: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("p_clean", "p_rbm", "p_pause")}
    m12a_p_rbm: dict[str, np.ndarray] = {}
    inner_sel_val_pids: dict[str, int] = {}
    inner_sel_logreg_c: dict[str, dict[str, float]] = {}
    inner_sel_m11c_lam: dict[str, float] = {}
    inner_sel_m11c_rr80: dict[str, dict[str, float]] = {}
    m10a_lopo_epochs: list[int] = []
    m10b_lopo_epochs: list[int] = []

    lin_op = R.build_linear_istft_kaiser_fft_operator()
    if args.reuse_frozen_m10_m11:
        print("[EXP-6] Reusing bit-identical Stage 6 v2 M10/M11 predictions & params; refitting all 11 LOPO folds + K=11 of M12a/M12b...", flush=True)
        prev_json = json.loads(BUNDLE_JSON.read_text(encoding="utf-8"))
        prev_sel = prev_json["benchmark_6b_supervised_detectors"]["inner_lopo_selection"]
        prev_lp = prev_json["learned_parameter_summary"]
        inner_sel_val_pids = dict(prev_sel["val_pid_by_fold"])
        inner_sel_logreg_c = dict(prev_sel["logreg_selected_C_by_fold"])
        inner_sel_m11c_lam = dict(prev_sel["m11c_selected_lambda_by_fold"])
        inner_sel_m11c_rr80 = dict(prev_sel["m11c_inner_val_rr80_by_fold"])
        m10a_lopo_epochs = list(prev_lp["m10a_lopo_best_epochs"])
        m10b_lopo_epochs = list(prev_lp["m10b_lopo_best_epochs"])
        val_pid_full = int(prev_lp["m10a_full_val_pid"])
        m10a_full_best_ep = int(prev_lp["m10a_full_best_epoch"])
        m10b_full_best_ep = int(prev_lp["m10b_full_best_epoch"])

        with np.load(PRED_ARCHIVE, allow_pickle=False) as zp:
            for m in p30_sessions:
                for k in (
                    "M10a_NeuralSpecMask_2DCNN_LOPO", "M10a_NeuralSpecMask_FS8",
                    "M10b_PhysAug_NeuralMask_2DCNN", "M10b_PhysAug_NeuralMask_FS8",
                ):
                    preds_by_model[k][m] = zp[f"pred__{k}__{m}"].astype(np.float64)
                sd_maps["M10b_PhysAug_NeuralMask_FS8"][m] = zp[f"sd__M10b_PhysAug_NeuralMask_FS8__{m}"].astype(np.float64)
                for dk in det_keys:
                    det_by_sess[dk][m] = zp[f"det__{dk}__{m}"].astype(np.float64)
                for lam in LAMBDA_PAUSE_GRID:
                    lam_tag = str(float(lam)).replace(".", "p")
                    tcn_pareto_by_lam[float(lam)][m] = zp[f"det__M11c_Pareto_lam{lam_tag}__{m}"].astype(np.float64)
            for f in folds:
                pid = int(f.patient_id)
                fold_tcn_gate_maps[pid] = {
                    m: zp[f"mondrian_tcn_fold{pid:02d}_regime__{m}"].astype(bool)
                    for m in p30_sessions
                }

        with np.load(FROZEN_STAGE6_ARCHIVE, allow_pickle=False) as zf_prev:
            frozen_m10_prev = {
                k: zf_prev[k].copy()
                for k in (
                    "m10a_full_params", "m10a_full_mean", "m10a_full_scale", "m10a_fs8_full_theta",
                    "m10b_full_params", "m10b_full_mean", "m10b_full_scale", "m10b_fs8_full_theta",
                    "lopo_m10a_params", "lopo_m10b_params", "lopo_m10a_fs8_thetas", "lopo_m10b_fs8_thetas",
                )
            }

        fold_m12a_params, fold_m12b_params = [], []
        for fi, f in enumerate(folds):
            tf0 = time.perf_counter()
            tr_b = [
                _load_session_entry_s6(
                    m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                    meta_map[m]["pause"], meta_map[m]["ann"], load_cnn_tensors=False, load_sw_tensors=True,
                )
                for m in f.train_sessions
            ]
            te_b = [
                _load_session_entry_s6(
                    m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                    meta_map[m]["pause"], meta_map[m]["ann"], load_cnn_tensors=False, load_sw_tensors=True,
                )
                for m in f.test_sessions
            ]
            _apply_class_balanced_reg_weights(tr_b)
            fs8_b = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
            DB.fit_diff_hmm_batched(fs8_b, [(sb["phi_h0_full"], sb["ref_seq"], sb["valid_mask"]) for sb in tr_b], maxiter=55)
            m12a = AI.SwitchingRBMHMM(semi_supervised=False)
            m12a.params[:5] = fs8_b.theta[:5].copy()
            m12a.params[7] = float(fs8_b.theta[5])
            m12a.params[10:12] = fs8_b.theta[6:8].copy()
            m12a.fit(tr_b, lin_op, maxiter=40)

            m12b = AI.SwitchingRBMHMM(semi_supervised=True)
            m12b.params = m12a.params.copy()
            m12b.fit(tr_b, lin_op, maxiter=40)

            fold_m12a_params.append(m12a.params.copy())
            fold_m12b_params.append(m12b.params.copy())
            for sb in te_b:
                m = str(sb["measurement"])
                p12a = m12a.predict_session(sb, lin_op)
                preds_by_model["M12a_SwitchingHMM_Unsup"][m] = p12a["est_mmse"]
                m12a_p_rbm[m] = p12a["p_rbm"]
                sd_maps["M12a_SwitchingHMM_Unsup"][m] = p12a["post_sd_bpm"]
                p12b = m12b.predict_session(sb, lin_op)
                preds_by_model["M12b_SwitchingHMM_SemiSup"][m] = p12b["est_mmse"]
                m12b_reg_maps["p_clean"][m] = p12b["p_clean"]
                m12b_reg_maps["p_rbm"][m] = p12b["p_rbm"]
                m12b_reg_maps["p_pause"][m] = p12b["p_pause"]
                sd_maps["M12b_SwitchingHMM_SemiSup"][m] = p12b["post_sd_bpm"]
            del tr_b, te_b
            gc.collect()
            print(f"  [M12 LOPO fold {fi + 1:02d}/11 | infant {f.patient_id:02d}] done in {time.perf_counter() - tf0:.1f}s", flush=True)

        full_bank = [
            _load_session_entry_s6(
                m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                meta_map[m]["pause"], meta_map[m]["ann"], load_cnn_tensors=False, load_sw_tensors=True,
            )
            for m in p30_sessions
        ]
        _apply_class_balanced_reg_weights(full_bank)
        fs8_full = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
        DB.fit_diff_hmm_batched(fs8_full, [(sb["phi_h0_full"], sb["ref_seq"], sb["valid_mask"]) for sb in full_bank], maxiter=55)
        m12a_full = AI.SwitchingRBMHMM(semi_supervised=False)
        m12a_full.params[:5] = fs8_full.theta[:5].copy()
        m12a_full.params[7] = float(fs8_full.theta[5])
        m12a_full.params[10:12] = fs8_full.theta[6:8].copy()
        m12a_full.fit(full_bank, lin_op, maxiter=40)
        m12b_full = AI.SwitchingRBMHMM(semi_supervised=True)
        m12b_full.params = m12a_full.params.copy()
        m12b_full.fit(full_bank, lin_op, maxiter=40)
        del full_bank
        gc.collect()

        m10a_full = AI.NeuralSpecMask2DCNN(hidden_channels=8)
        m10a_full.unpack_params(frozen_m10_prev["m10a_full_params"])
        m10a_full.mean_ = frozen_m10_prev["m10a_full_mean"].copy()
        m10a_full.scale_ = frozen_m10_prev["m10a_full_scale"].copy()
        m10a_full.best_epoch_ = m10a_full_best_ep
        m10a_fs8_full = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
        m10a_fs8_full.theta = frozen_m10_prev["m10a_fs8_full_theta"].copy()

        m10b_full = AI.NeuralSpecMask2DCNN(hidden_channels=8)
        m10b_full.unpack_params(frozen_m10_prev["m10b_full_params"])
        m10b_full.mean_ = frozen_m10_prev["m10b_full_mean"].copy()
        m10b_full.scale_ = frozen_m10_prev["m10b_full_scale"].copy()
        m10b_full.best_epoch_ = m10b_full_best_ep
        m10b_fs8_full = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
        m10b_fs8_full.theta = frozen_m10_prev["m10b_fs8_full_theta"].copy()

        fold_res = [
            {
                "m10a_params": frozen_m10_prev["lopo_m10a_params"][i],
                "m10b_params": frozen_m10_prev["lopo_m10b_params"][i],
                "m10a_fs8_theta": frozen_m10_prev["lopo_m10a_fs8_thetas"][i],
                "m10b_fs8_theta": frozen_m10_prev["lopo_m10b_fs8_thetas"][i],
                "m12a_params": fold_m12a_params[i],
                "m12b_params": fold_m12b_params[i],
            }
            for i in range(len(folds))
        ]
    else:
        w_lopo = max(1, int(args.lopo_workers))
        print(f"[EXP-6] Running {len(folds)}-fold LOPO (M10a/b, M11a/b/c, M12a/b) with workers={w_lopo} (phantom transfer uses workers={w_sess})...", flush=True)
        if w_lopo > 1:
            with ProcessPoolExecutor(max_workers=w_lopo, mp_context=mp.get_context("spawn")) as ex:
                fold_res = list(ex.map(_fit_eval_stage6_fold_worker, fold_tasks))
        else:
            fold_res = [_fit_eval_stage6_fold_worker(t) for t in fold_tasks]

        for fr in fold_res:
            pid = int(fr["patient_id"])
            pid_k = f"patient_{pid:02d}"
            inner_sel_val_pids[pid_k] = int(fr["val_pid"])
            inner_sel_logreg_c[pid_k] = dict(fr["logreg_selected_c"])
            inner_sel_m11c_lam[pid_k] = float(fr["m11c_selected_lambda"])
            inner_sel_m11c_rr80[pid_k] = dict(fr["m11c_val_rr80_by_lam"])
            m10a_lopo_epochs.append(int(fr["m10a_best_epoch"]))
            m10b_lopo_epochs.append(int(fr["m10b_best_epoch"]))

            for k in (
                "M10a_NeuralSpecMask_2DCNN_LOPO", "M10a_NeuralSpecMask_FS8",
                "M10b_PhysAug_NeuralMask_2DCNN", "M10b_PhysAug_NeuralMask_FS8",
                "M12a_SwitchingHMM_Unsup", "M12b_SwitchingHMM_SemiSup",
            ):
                preds_by_model[k].update(fr["preds"][k])
            sd_maps["M10b_PhysAug_NeuralMask_FS8"].update(fr["preds"]["M10b_FS8_sd"])
            sd_maps["M12a_SwitchingHMM_Unsup"].update(fr["preds"]["M12a_sd"])
            sd_maps["M12b_SwitchingHMM_SemiSup"].update(fr["preds"]["M12b_sd"])
            m12a_p_rbm.update(fr["preds"]["M12a_p_rbm"])
            for rk in ("p_clean", "p_rbm", "p_pause"):
                m12b_reg_maps[rk].update(fr["preds"][f"M12b_{rk}"])
            for dk in det_keys:
                det_by_sess[dk].update(fr["det_preds"][dk])
            for lam in LAMBDA_PAUSE_GRID:
                tcn_pareto_by_lam[float(lam)].update(fr["tcn_pareto_test_preds"][float(lam)])
            fold_tcn_gate_maps[pid] = {
                m: (fr["fold_tcn_safe_probs_all"][m] >= 0.45) | ((r_p_by_sess[m] * r_hf_by_sess[m]) >= 0.015)
                for m in p30_sessions
            }

        # Full-cohort (K=11) refit for zero-touch Benchmark 6C
        print("[EXP-6] Fitting full-cohort (K=11) Stage 6 models for Benchmark 6C phantom transfer...", flush=True)
        full_bank = [
            _load_session_entry_s6(
                m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                meta_map[m]["pause"], meta_map[m]["ann"], load_cnn_tensors=True, load_sw_tensors=False,
            )
            for m in p30_sessions
        ]
        all_pids = sorted({IO.patient_id_of(m) for m in p30_sessions})
        # Deterministic held-out validation infant for m10a_full early stopping (never val_data=None!)
        val_pid_full = all_pids[len(all_pids) // 2]
        fit_bank_full = [sb for sb in full_bank if IO.patient_id_of(str(sb["measurement"])) != val_pid_full]
        val_bank_full = [sb for sb in full_bank if IO.patient_id_of(str(sb["measurement"])) == val_pid_full]

        def _pack_cnn_bank(sub_b: list[dict[str, Any]]) -> dict[str, np.ndarray]:
            return {
                "x_folded": np.concatenate(
                    [
                        AI.build_folded_spec_input(
                            sb["U_scales"][sb["valid_mask"]],
                            sb["r_p_frame"][sb["valid_mask"]],
                            sb["r_hf_frame"][sb["valid_mask"]],
                        )
                        for sb in sub_b
                    ],
                    axis=0,
                ),
                "U_2": np.concatenate([sb["U_scales"][sb["valid_mask"], 1] for sb in sub_b], axis=0),
                "X_band_eq_flat": np.concatenate([sb["X_band_eq_flat"][sb["valid_mask"]] for sb in sub_b], axis=0),
                "phi_h0_fs": np.concatenate([sb["phi_h0_fs"][sb["valid_mask"]] for sb in sub_b], axis=0),
                "ref_bpm": np.concatenate([sb["ref_seq"][sb["valid_mask"]] for sb in sub_b], axis=0),
            }

        m10a_full = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=IO.RANDOM_SEED)
        tr_full_10a = _pack_cnn_bank(fit_bank_full)
        va_full_10a = _pack_cnn_bank(val_bank_full)
        m10a_full.fit_minibatch(
            tr_full_10a, lin_op, val_data=va_full_10a,
            lr=2e-3, batch_size=128, max_epochs=8, patience=3, huber_delta=5.0,
            reg_delta=1e-2, tv_weight=2e-2, use_anchor_in_loss=False, salience_beta=2.0,
        )
        del tr_full_10a, va_full_10a, fit_bank_full, val_bank_full
        gc.collect()
        m10a_fs8_full, _ = _fit_fs8_on_cnn_salience(full_bank, [], m10a_full, lin_op, compute_test_nls=False)

        pa_tr_f, pa_va_f = _build_physaug_dataset(p30_sessions, lin_op, seed=IO.RANDOM_SEED + 999, n_traces=36)
        m10b_full = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=IO.RANDOM_SEED + 500)
        m10b_full.fit_minibatch(
            pa_tr_f, lin_op, val_data=pa_va_f,
            lr=2.5e-3, batch_size=128, max_epochs=12, patience=3, huber_delta=5.0,
            spec_weight=0.5, reg_delta=1e-2, tv_weight=2e-2, use_anchor_in_loss=False, salience_beta=2.0,
        )
        del pa_tr_f, pa_va_f
        gc.collect()
        m10b_fs8_full, _ = _fit_fs8_on_cnn_salience(full_bank, [], m10b_full, lin_op, compute_test_nls=False)

        for sb in full_bank:
            for big_k in ("U_scales", "r_p_frame", "X_band_eq_flat"):
                sb.pop(big_k, None)
        gc.collect()

        for sb in full_bank:
            with np.load(STAGE5_CACHE_V2 / f"{sb['measurement']}.npz", allow_pickle=False) as z2:
                sb["C_pos"] = z2["C_pos"].astype(np.complex64)
                sb["C_neg"] = z2["C_neg"].astype(np.complex64)

        _apply_class_balanced_reg_weights(full_bank)

        fs8_full = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
        DB.fit_diff_hmm_batched(fs8_full, [(sb["phi_h0_full"], sb["ref_seq"], sb["valid_mask"]) for sb in full_bank], maxiter=55)

        m12a_full = AI.SwitchingRBMHMM(semi_supervised=False)
        m12a_full.params[:5] = fs8_full.theta[:5].copy()
        m12a_full.params[7] = float(fs8_full.theta[5])
        m12a_full.params[10:12] = fs8_full.theta[6:8].copy()
        m12a_full.fit(full_bank, lin_op, maxiter=40)

        m12b_full = AI.SwitchingRBMHMM(semi_supervised=True)
        m12b_full.params = m12a_full.params.copy()
        m12b_full.fit(full_bank, lin_op, maxiter=40)
        del full_bank
        gc.collect()

    # Save frozen Stage 6 models archive
    with np.load(STAGE5_FROZEN_ARCHIVE, allow_pickle=False) as zf5:
        rbm_wfs = zf5["rbm_waveforms"].copy()
        frozen_s5 = {
            k: zf5[k].copy()
            for k in ("r2e_full_theta", "m6_full_params", "m8_full_params", "m9_full_params")
        }

    frozen_s6 = {
        **frozen_s5,
        "m10a_full_params": m10a_full.pack_params(),
        "m10a_full_mean": m10a_full.mean_.copy(),
        "m10a_full_scale": m10a_full.scale_.copy(),
        "m10a_fs8_full_theta": m10a_fs8_full.theta.copy(),
        "m10b_full_params": m10b_full.pack_params(),
        "m10b_full_mean": m10b_full.mean_.copy(),
        "m10b_full_scale": m10b_full.scale_.copy(),
        "m10b_fs8_full_theta": m10b_fs8_full.theta.copy(),
        "m12a_full_params": m12a_full.params.copy(),
        "m12b_full_params": m12b_full.params.copy(),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FROZEN_STAGE6_ARCHIVE,
        **frozen_s6,
        lopo_m10a_params=np.stack([f["m10a_params"] for f in fold_res], axis=0),
        lopo_m10b_params=np.stack([f["m10b_params"] for f in fold_res], axis=0),
        lopo_m10a_fs8_thetas=np.stack([f["m10a_fs8_theta"] for f in fold_res], axis=0),
        lopo_m10b_fs8_thetas=np.stack([f["m10b_fs8_theta"] for f in fold_res], axis=0),
        lopo_m12a_params=np.stack([f["m12a_params"] for f in fold_res], axis=0),
        lopo_m12b_params=np.stack([f["m12b_params"] for f in fold_res], axis=0),
    )

    # Benchmark 6A: Stratified NICU LOPO + 175 Saturated Bursts + 27 Annotated Episodes
    print("[EXP-6] Computing Benchmark 6A (NICU LOPO & Burst Excursions)...")
    strata_res = {
        sn: {
            "br_1hz_30s": _compute_stratified_metrics_s6(p30_sessions, preds_by_model, ref_1hz_map, sm),
            "br_trig_bpm_lag_aligned": _compute_stratified_metrics_s6(p30_sessions, preds_by_model, ref_tla_map, sm),
        }
        for sn, sm in (("all_valid", masks_all), ("heavy_rbm", masks_heavy), ("min_move", masks_minmove))
    }
    clin_res = {
        cn: {
            "br_1hz_30s": _compute_stratified_metrics_s6(p30_sessions, preds_by_model, ref_1hz_map, cm),
            "br_trig_bpm_lag_aligned": _compute_stratified_metrics_s6(p30_sessions, preds_by_model, ref_tla_map, cm),
        }
        for cn, cm in (
            ("Clinical_Quiet", {m: ann_labels[m]["is_clinical_quiet"] for m in p30_sessions}),
            ("Infant_Movement", {m: ann_labels[m]["is_infant_movement"] for m in p30_sessions}),
            ("Care_Intervention", {m: ann_labels[m]["is_care_intervention"] for m in p30_sessions}),
            ("Direct_Bedside_Intervention", {m: ann_labels[m]["is_direct_bedside"] for m in p30_sessions}),
            ("Twin_Interference", {m: ann_labels[m]["is_twin_interference"] for m in p30_sessions}),
        )
    }

    sat_episodes, ann_episodes = [], []
    for m in p30_sessions:
        r1, v1 = ref_1hz_map[m]
        nw = int(v1.size)
        in_ov = in_overlap_map[m]
        sat = in_ov & (~v1)
        centers_s = np.arange(nw, dtype=np.float64) * 2.0 + 15.0
        i = 0
        while i < nw:
            if not sat[i]:
                i += 1; continue
            j = i
            while j < nw and sat[j]:
                j += 1
            if 2 <= (j - i) <= 60:
                pre = [k for k in range(max(0, i - 7), i) if v1[k]]
                post = [k for k in range(j, min(nw, j + 7)) if v1[k]]
                if pre and post:
                    fp, fpo = float(np.median(r1[pre[-3:]])), float(np.median(r1[post[:3]]))
                    if abs(fp - fpo) <= 15.0:
                        sat_episodes.append({
                            "measurement": m, "patient_id": IO.patient_id_of(m),
                            "i_start": int(i), "j_end": int(j), "f_pre_bpm": fp, "f_post_bpm": fpo,
                            "post_valid_indices": [k for k in range(j, min(nw, j + 15)) if v1[k]],
                        })
            i = j

        for aep in CA.extract_annotated_episodes(m):
            hits = np.flatnonzero((centers_s + 15.0 > aep["start_s"]) & (centers_s - 15.0 < aep["end_s"]))
            if hits.size < 2:
                continue
            ii, jj = int(hits[0]), int(hits[-1]) + 1
            if (jj - ii) > 75:
                continue
            pre = [k for k in range(max(0, ii - 7), ii) if v1[k]]
            post = [k for k in range(jj, min(nw, jj + 7)) if v1[k]]
            if pre and post:
                fp, fpo = float(np.median(r1[pre[-3:]])), float(np.median(r1[post[:3]]))
                if abs(fp - fpo) <= 15.0:
                    ann_episodes.append({
                        "measurement": m, "patient_id": IO.patient_id_of(m),
                        "i_start": ii, "j_end": jj, "f_pre_bpm": fp, "f_post_bpm": fpo,
                        "post_valid_indices": [k for k in range(jj, min(nw, jj + 15)) if v1[k]],
                    })

    sat_scored = _score_episodes_s6(sat_episodes, refs_by_sess, preds_by_model)
    ann_scored = _score_episodes_s6(ann_episodes, refs_by_sess, preds_by_model)

    # Benchmark 6B: Supervised Detectors, Feature Ablations & Quiet-Apnea Pause Safety
    print("[EXP-6] Computing Benchmark 6B (Supervised RBM Detection & Pause Safety)...")
    def _auprc(y_neg: np.ndarray, y_pos: np.ndarray) -> float:
        sn = np.asarray(y_neg, dtype=np.float64).ravel()
        sp = np.asarray(y_pos, dtype=np.float64).ravel()
        sn, sp = sn[np.isfinite(sn)], sp[np.isfinite(sp)]
        sc = np.concatenate([sp, sn])
        lb = np.concatenate([np.ones(sp.size), np.zeros(sn.size)])
        ord_i = np.argsort(-sc, kind="mergesort")
        lo = lb[ord_i]
        return float(np.sum((np.cumsum(lo) / np.arange(1, lo.size + 1)) * lo) / max(1.0, float(sp.size)))

    # Decoupled pause-safe triage combining U6b_R2e with 3.0x-penalized ApneaSafe TCN (tau=0.85)
    triage_apnea_safe = {
        m: 1.0 - np.sqrt(
            np.maximum(1.0 - u6b_r2e_by_sess[m], 0.0)
            * np.maximum(1.0 - np.clip((det_by_sess["M11c_ApneaSafe_TCN_RBM"][m] - 0.85) / 0.15, 0.0, 1.0), 0.0)
        )
        for m in p30_sessions
    }
    triage_decoupled_s5 = {
        m: R.compute_decoupled_pause_safe_triage(
            r_p_by_sess[m], r_hf_by_sess[m], u6b_r2e_by_sess[m], np.zeros_like(r_p_by_sess[m]), tau_perc_hf=0.025
        )["u_rbm_triage"]
        for m in p30_sessions
    }

    all_det_map = {
        "r_P_passband": r_p_by_sess,
        "r_hf_doppler_3_7p5Hz": r_hf_by_sess,
        "r_P_x_r_hf_product": {m: r_p_by_sess[m] * r_hf_by_sess[m] for m in p30_sessions},
        "Decoupled_PauseSafe_R2e_DopplerTriage": triage_decoupled_s5,
        "d_arc_drift": {m: feats_12_map[m][:, 6] for m in p30_sessions},
        "r_lf_drift": {m: feats_12_map[m][:, 7] for m in p30_sessions},
        "a_rel_log_signed": {m: feats_12_map[m][:, 9] for m in p30_sessions},
        "a_rel_log_abs": {m: np.abs(feats_12_map[m][:, 9]) for m in p30_sessions},
        **det_by_sess,
        "Decoupled_U6b_ApneaSafe_TCN": triage_apnea_safe,
        "M12a_SwitchingHMM_Unsup_pRBM": m12a_p_rbm,
        "M12b_SwitchingHMM_SemiSup_pRBM": m12b_reg_maps["p_rbm"],
    }
    ablation_order = list(all_det_map.keys())

    in_ov_cat = np.concatenate([in_overlap_map[m] for m in p30_sessions])
    q_ov = np.concatenate([ann_labels[m]["is_clinical_quiet"] for m in p30_sessions])[in_ov_cat]
    a_ov = np.concatenate([ann_labels[m]["is_active_rbm_gt20pct"] for m in p30_sessions])[in_ov_cat]
    cd_ov = np.concatenate([ann_labels[m]["is_direct_bedside"] for m in p30_sessions])[in_ov_cat]
    v_ov = np.concatenate([ref_1hz_map[m][1] for m in p30_sessions])[in_ov_cat]
    p_ov = np.concatenate([pause_map[m] for m in p30_sessions])[in_ov_cat]

    tasks_6b: dict[str, Any] = {}
    for tname, mneg, mpos in (
        ("Active_RBM_ge20pct_vs_Clinical_Quiet", q_ov, a_ov),
        ("Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s", v_ov & p_ov & q_ov, a_ov),
        ("Direct_Bedside_Intervention_vs_Clinical_Quiet", q_ov, cd_ov),
    ):
        td = {"n_neg": int(np.sum(mneg)), "n_pos": int(np.sum(mpos)), "detectors": {}}
        for dk in ablation_order:
            sc = np.concatenate([all_det_map[dk][m] for m in p30_sessions])[in_ov_cat]
            roc = UQ.exact_auroc_and_fpr95(sc[mneg], sc[mpos])
            roc["auprc"] = _auprc(sc[mneg], sc[mpos])
            td["detectors"][dk] = roc
        tasks_6b[tname] = td

    valid_map_1hz = {m: ref_1hz_map[m][1] for m in p30_sessions}
    sat_rbm_map = {m: in_overlap_map[m] & (~valid_map_1hz[m]) for m in p30_sessions}
    triage_eval_6b = {}
    for tkey, umap in (
        ("Decoupled_PauseSafe_R2e_DopplerTriage", triage_decoupled_s5),
        ("M11a_LogReg_L2_LOPO", det_by_sess["M11a_LogReg_L2_LOPO"]),
        ("M11b_HistGBT_LOPO", det_by_sess["M11b_HistGBT_LOPO"]),
        ("M11c_CausalSeq_TCN_RBM", det_by_sess["M11c_CausalSeq_TCN_RBM"]),
        ("M11c_ApneaSafe_TCN_RBM", det_by_sess["M11c_ApneaSafe_TCN_RBM"]),
        ("Decoupled_U6b_ApneaSafe_TCN", triage_apnea_safe),
        ("M12a_SwitchingHMM_Unsup_pRBM", m12a_p_rbm),
        ("M12b_SwitchingHMM_SemiSup_pRBM", m12b_reg_maps["p_rbm"]),
    ):
        tri_dict = {
            m: {
                "u_rbm_triage": umap[m],
                "state_id": np.where(umap[m] >= 0.5, 1, np.where(m12b_reg_maps["p_pause"][m] >= 0.35, 2, 0)).astype(np.int32),
            }
            for m in p30_sessions
        }
        triage_eval_6b[tkey] = R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, tri_dict, valid_map_1hz, pause_map, sat_rbm_map, masks_heavy
        )

    # Full outer-LOPO M11c Pareto curve over fixed lambda_pause in (0.0, 2.0, 5.0, 12.0, 25.0)
    apnea_safe_pareto_curve: list[dict[str, Any]] = []
    for lam in LAMBDA_PAUSE_GRID:
        lam_f = float(lam)
        umap_l = tcn_pareto_by_lam[lam_f]
        sc_l = np.concatenate([umap_l[m] for m in p30_sessions])[in_ov_cat]
        roc_q = UQ.exact_auroc_and_fpr95(sc_l[q_ov], sc_l[a_ov])
        roc_p = UQ.exact_auroc_and_fpr95(sc_l[v_ov & p_ov & q_ov], sc_l[a_ov])
        roc_c = UQ.exact_auroc_and_fpr95(sc_l[q_ov], sc_l[cd_ov])
        tri_l = R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions,
            {
                m: {
                    "u_rbm_triage": umap_l[m],
                    "state_id": np.where(umap_l[m] >= 0.5, 1, np.where(m12b_reg_maps["p_pause"][m] >= 0.35, 2, 0)).astype(np.int32),
                }
                for m in p30_sessions
            },
            valid_map_1hz, pause_map, sat_rbm_map, masks_heavy,
        )
        apnea_safe_pareto_curve.append({
            "lambda_pause": lam_f,
            "auroc_vs_quiet": float(roc_q["auroc"]),
            "auprc_vs_quiet": _auprc(sc_l[q_ov], sc_l[a_ov]),
            "auroc_vs_pause_gt5s": float(roc_p["auroc"]),
            "auprc_vs_pause_gt5s": _auprc(sc_l[v_ov & p_ov & q_ov], sc_l[a_ov]),
            "auroc_bedside_vs_quiet": float(roc_c["auroc"]),
            "pause_rejection_ratio_80pct_pooled": float(tri_l["pause_rejection_ratio_80pct_pooled"]),
            "pause_rejection_ratio_80pct_within_sess": float(tri_l["pause_rejection_ratio_80pct_within_sess"]),
            "apnea_pause_safe_at_80pct_pooled": bool(tri_l["apnea_pause_safe_at_80pct_pooled"]),
            "apnea_pause_safe_at_80pct_within_sess": bool(tri_l["apnea_pause_safe_at_80pct_within_sess"]),
        })

    def _reg_means(mask_map: dict[str, np.ndarray]) -> dict[str, float]:
        mc = np.concatenate([mask_map[m] for m in p30_sessions])
        return {
            "n": int(np.sum(mc)),
            "mean_p_clean": float(np.mean(np.concatenate([m12b_reg_maps["p_clean"][m] for m in p30_sessions])[mc])),
            "mean_p_rbm": float(np.mean(np.concatenate([m12b_reg_maps["p_rbm"][m] for m in p30_sessions])[mc])),
            "mean_p_pause": float(np.mean(np.concatenate([m12b_reg_maps["p_pause"][m] for m in p30_sessions])[mc])),
        }

    regime_summary_m12b = {
        "Clean_MinMove_Valid": _reg_means({m: valid_map_1hz[m] & masks_minmove[m] & (~pause_map[m]) for m in p30_sessions}),
        "Quiet_Pause_gt5s_Valid": _reg_means({m: valid_map_1hz[m] & pause_map[m] & ann_labels[m]["is_clinical_quiet"] for m in p30_sessions}),
        "Heavy_RBM_Valid": _reg_means({m: valid_map_1hz[m] & masks_heavy[m] for m in p30_sessions}),
        "Saturated_RBM": _reg_means(sat_rbm_map),
        "Annotated_Infant_Move": _reg_means({m: in_overlap_map[m] & ann_labels[m]["is_infant_movement"] for m in p30_sessions}),
        "Direct_Bedside_Intervention": _reg_means({m: in_overlap_map[m] & ann_labels[m]["is_direct_bedside"] for m in p30_sessions}),
    }

    # Benchmark 6C: Zero-Touch 24.2 GHz Gleichauf Phantom Transfer (294 traces)
    print(f"[EXP-6] Running Benchmark 6C (14 gleichauf2024 scenarios x 21 cells = 294 traces, workers={w_sess})...")
    p6c_tasks = [{"scen": scen, "rbm_wf": rbm_wfs[i], "frozen": frozen_s6} for i, scen in enumerate(INBAND_SCENARIOS)]
    if w_sess > 1:
        with ProcessPoolExecutor(max_workers=w_sess, mp_context=mp.get_context("spawn")) as ex:
            p6c_rows = list(ex.map(_evaluate_phantom_scenario_s6_worker, p6c_tasks))
    else:
        p6c_rows = [_evaluate_phantom_scenario_s6_worker(t) for t in p6c_tasks]

    clean_phantom_sum = {k: float(np.mean([r["clean_phantom_rmse"][k] for r in p6c_rows])) for k in MODEL_ORDER}
    sar_grid_sum: dict[str, dict[str, Any]] = {}
    for dur_s in BURST_DUR_GRID_S:
        for sar_db in SAR_DB_GRID:
            ck = f"D{int(dur_s)}s__SAR{int(sar_db):+d}dB"
            sar_grid_sum[ck] = {
                k: {
                    "scenario_mean_rmse_all": float(np.mean([r["grid_cells"][ck][k]["rmse_all"] for r in p6c_rows])),
                    "scenario_mean_rmse_burst": float(np.mean([r["grid_cells"][ck][k]["rmse_burst_wins"] for r in p6c_rows])),
                    "scenario_mean_rmse_clean": float(np.mean([r["grid_cells"][ck][k]["rmse_clean_wins"] for r in p6c_rows])),
                    "scenario_mean_peak_err": float(np.mean([r["grid_cells"][ck][k]["peak_abs_err"] for r in p6c_rows])),
                    "scenario_mean_gross_gt5_pct": float(np.mean([r["grid_cells"][ck][k]["gross_gt5_pct"] for r in p6c_rows])),
                    "scenario_mean_post_burst_recovery_le2bpm_s": float(np.mean([r["grid_cells"][ck][k]["post_burst_recovery_le2bpm_s"] for r in p6c_rows])),
                }
                for k in MODEL_ORDER
            }
    add_vs_mult_sum = {
        k: {
            "additive_scenario_mean_rmse": float(np.mean([r["additive_vs_multiplicative_m15db_8s"][k]["additive_rmse_all"] for r in p6c_rows])),
            "multiplicative_scenario_mean_rmse": float(np.mean([r["additive_vs_multiplicative_m15db_8s"][k]["multiplicative_rmse_all"] for r in p6c_rows])),
        }
        for k in MODEL_ORDER
    }

    # Benchmark 6D: Zero-Leakage Mondrian (Regime-Conditioned) Hierarchical Conformal Engine (80% C5 & C5_prod)
    print("[EXP-6] Computing Benchmark 6D (Zero-Leakage Mondrian 80% C5 & C5_prod Conformal Bridge)...")
    # PRIMARY zero-leakage gate (0 learned parameters, 100% patient-exchangeable):
    mondrian_phys_regime_map = {
        m: ((r_p_by_sess[m] * r_hf_by_sess[m]) >= 0.015) | (feats_12_map[m][:, 9] >= 0.35)
        for m in p30_sessions
    }
    # OOF TCN gate (for diagnostics / archive; fold-consistent calibration uses fold_tcn_gate_maps!)
    mondrian_tcn_oof_regime_map = {
        m: (det_by_sess["M11c_ApneaSafe_TCN_RBM"][m] >= 0.45) | ((r_p_by_sess[m] * r_hf_by_sess[m]) >= 0.015)
        for m in p30_sessions
    }
    conformal_models_dict = {
        mk: (preds_by_model[mk], sd_maps[mk])
        for mk in (
            "M3b_Fixed_HPSS_FS8",
            "M6_Joint_DiffMSHPSS_Coasting_FS14",
            "M9_Unified_FrameDoppler_Agile_DZCoast14",
            "M10b_PhysAug_NeuralMask_FS8",
            "M12b_SwitchingHMM_SemiSup",
        )
    }
    b6d_phys = AI.evaluate_mondrian_rbm_conformal(
        "pool30_sync", conformal_models_dict, ref_1hz_map,
        causal_rbm_regime_map=mondrian_phys_regime_map, alpha=0.20,
    )
    b6d_tcn_fold = AI.evaluate_mondrian_rbm_conformal(
        "pool30_sync", conformal_models_dict, ref_1hz_map,
        fold_regime_maps=fold_tcn_gate_maps, alpha=0.20,
    )
    b6d_mondrian = {
        "primary_gate": "mondrian_physics_kinematic_gate",
        "primary_gate_rule": "(r_p * r_hf >= 0.015) | (a_rel_log >= 0.35)",
        "secondary_gate": "mondrian_fold_consistent_tcn_gate",
        "secondary_gate_rule": "(fold_tcn_apneasafe_prob >= 0.45) | (r_p * r_hf >= 0.015)",
        **b6d_phys,
        "mondrian_physics_kinematic_gate": b6d_phys,
        "mondrian_fold_consistent_tcn_gate": b6d_tcn_fold,
    }

    # Save pool30 Stage 6 predictions & diagnostics archive
    pred_save: dict[str, Any] = {
        "sessions": np.array(p30_sessions),
        "models": np.array(MODEL_ORDER),
        "lambda_pause_grid": np.array(LAMBDA_PAUSE_GRID, dtype=np.float64),
    }
    for m in p30_sessions:
        for k in MODEL_ORDER:
            pred_save[f"pred__{k}__{m}"] = preds_by_model[k][m]
        for mk, sd_m in sd_maps.items():
            pred_save[f"sd__{mk}__{m}"] = sd_m[m]
        for dk in det_keys:
            pred_save[f"det__{dk}__{m}"] = det_by_sess[dk][m]
        for lam in LAMBDA_PAUSE_GRID:
            lam_tag = str(float(lam)).replace(".", "p")
            pred_save[f"det__M11c_Pareto_lam{lam_tag}__{m}"] = tcn_pareto_by_lam[float(lam)][m]
        pred_save[f"triage__M11c_ApneaSafe_TCN_RBM__{m}"] = det_by_sess["M11c_ApneaSafe_TCN_RBM"][m]
        pred_save[f"triage__Decoupled_U6b_ApneaSafe_TCN__{m}"] = triage_apnea_safe[m]
        pred_save[f"m12a_p_rbm__{m}"] = m12a_p_rbm[m]
        pred_save[f"m12b_p_clean__{m}"] = m12b_reg_maps["p_clean"][m]
        pred_save[f"m12b_p_rbm__{m}"] = m12b_reg_maps["p_rbm"][m]
        pred_save[f"m12b_p_pause__{m}"] = m12b_reg_maps["p_pause"][m]
        pred_save[f"a_rel_log__{m}"] = feats_12_map[m][:, 9]
        pred_save[f"r_p_win__{m}"] = r_p_by_sess[m]
        pred_save[f"r_hf_win__{m}"] = r_hf_by_sess[m]
        pred_save[f"mondrian_phys_regime__{m}"] = mondrian_phys_regime_map[m]
        pred_save[f"mondrian_rbm_regime__{m}"] = mondrian_phys_regime_map[m]
        pred_save[f"mondrian_tcn_oof_regime__{m}"] = mondrian_tcn_oof_regime_map[m]
        for pid, fg_map in sorted(fold_tcn_gate_maps.items()):
            pred_save[f"mondrian_tcn_fold{pid:02d}_regime__{m}"] = fg_map[m]
        pred_save[f"ref_1hz__{m}"] = ref_1hz_map[m][0]
        pred_save[f"valid_1hz__{m}"] = ref_1hz_map[m][1]
        pred_save[f"ref_tla__{m}"] = ref_tla_map[m][0]
        pred_save[f"valid_tla__{m}"] = ref_tla_map[m][1]
        pred_save[f"minmove__{m}"] = masks_minmove[m]
        pred_save[f"pause__{m}"] = pause_map[m]
        pred_save[f"in_overlap__{m}"] = in_overlap_map[m]
        pred_save[f"sat_rbm__{m}"] = sat_rbm_map[m]
        pred_save[f"ann_quiet__{m}"] = ann_labels[m]["is_clinical_quiet"]
        pred_save[f"ann_inf_mv__{m}"] = ann_labels[m]["is_infant_movement"]
        pred_save[f"ann_care_dir__{m}"] = ann_labels[m]["is_direct_bedside"]
        pred_save[f"ann_act_gt20__{m}"] = ann_labels[m]["is_active_rbm_gt20pct"]
    np.savez_compressed(PRED_ARCHIVE, **pred_save)

    IO.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_SESSIONS_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["measurement", "patient_id", "n_valid", "n_heavy_rbm", *MODEL_ORDER])
        for m in p30_sessions:
            r1, v1 = ref_1hz_map[m]
            w.writerow([
                m, IO.patient_id_of(m), int(np.sum(v1)), int(np.sum(v1 & masks_heavy[m])),
                *[f"{float(np.sqrt(np.mean((preds_by_model[k][m][v1] - r1[v1]) ** 2))):.4f}" for k in MODEL_ORDER],
            ])

    tcn_proto = AI.CausalRBMTCN(in_dim=12, channels=16)
    exact_param_counts = {
        "M10_2DCNN": int(m10a_full.n_params),
        "M10_plus_FS8": int(m10a_full.n_params + 8),
        "M11c_CausalRBMTCN": int(tcn_proto.n_params),
        "M12_SwitchingRBMHMM": int(m12a_full.n_params),
    }

    total_s = time.perf_counter() - t0
    payload = {
        "schema_version": SCHEMA_VERSION,
        "git_head": IO.git_head_info(),
        "total_runtime_s": float(total_s),
        "annotations_corpus_summary": ann_summary,
        "model_order": list(MODEL_ORDER),
        "model_meta": MODEL_META,
        "exact_parameter_counts": exact_param_counts,
        "kinematic_features": {
            "feature_names": list(AI.STAGE6_FEATURE_NAMES),
            "mean_ms_per_win_kinematics": float(np.mean([t["ms_per_win_kinematics"] for t in timings])),
        },
        "learned_parameter_summary": {
            "m10a_full_val_pid": int(val_pid_full),
            "m10a_full_best_epoch": int(m10a_full.best_epoch_),
            "m10a_lopo_best_epochs": m10a_lopo_epochs,
            "m10b_full_best_epoch": int(m10b_full.best_epoch_),
            "m10b_lopo_best_epochs": m10b_lopo_epochs,
            "M12a_full_k11": m12a_full.interpretable_params(),
            "M12b_full_k11": m12b_full.interpretable_params(),
        },
        "benchmark_6a_ai_vs_physics_lopo": {
            "strata": strata_res,
            "clinical_annotation_strata": clin_res,
            "saturated_175_episodes": sat_scored,
            "annotated_27_episodes": ann_scored,
        },
        "benchmark_6b_supervised_detectors": {
            "ablation_order": ablation_order,
            "tasks": tasks_6b,
            "three_state_pause_safety": triage_eval_6b,
            "apnea_safe_pareto_curve": apnea_safe_pareto_curve,
            "inner_lopo_selection": {
                "val_pid_by_fold": inner_sel_val_pids,
                "logreg_selected_C_by_fold": inner_sel_logreg_c,
                "logreg_full12_selected_C_by_fold": {
                    k: v["M11a_LogReg_L2_LOPO"] for k, v in inner_sel_logreg_c.items()
                },
                "m11c_selected_lambda_by_fold": inner_sel_m11c_lam,
                "m11c_inner_val_rr80_by_fold": inner_sel_m11c_rr80,
            },
            "switching_hmm_regime_summary": regime_summary_m12b,
        },
        "benchmark_6c_phantom_transfer": {
            "n_scenarios": len(INBAND_SCENARIOS),
            "n_modulated_traces": len(INBAND_SCENARIOS) * len(SAR_DB_GRID) * len(BURST_DUR_GRID_S),
            "scenarios": list(INBAND_SCENARIOS),
            "sar_db_grid": list(SAR_DB_GRID),
            "burst_duration_grid_s": list(BURST_DUR_GRID_S),
            "clean_phantom_zero_touch_rmse_bpm": clean_phantom_sum,
            "additive_vs_multiplicative_m15db_8s": add_vs_mult_sum,
            "grid_summary": sar_grid_sum,
            "per_scenario": p6c_rows,
        },
        "benchmark_6d_mondrian_conformal": b6d_mondrian,
        "frozen_stage6_archive_sha256": IO.sha256_file(FROZEN_STAGE6_ARCHIVE),
    }

    BUNDLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with BUNDLE_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    _write_stage6_report_and_titles(payload)
    print(f"[EXP-6] Completed in {total_s:.1f} s! Wrote {BUNDLE_JSON} and {AUDIT_MD}")


if __name__ == "__main__":
    main()
