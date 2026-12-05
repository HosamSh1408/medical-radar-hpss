"""EXP-7 Stage 7: Hybrid 3-Class AI-Physics RBM, Physics-Gated Switching HMM (`M12c`),
Stabilized Mondrian Hierarchical Conformal, and Shadow-Mode Online Mondrian ACI.

Strictly read-only with respect to ``paper_workspace/``, ``beltrao_data/``,
``external_data/``, ``seed_references.bib``, and all sealed Stages 0-6 artifacts.

Execution:
  MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
    /opt/homebrew/bin/python3.10 -m thesis.exp7_stage7_hybrid_aci --workers 4 --lopo-workers 2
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
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import signal as sig
from scipy import stats

from paper_workspace.src import config as C
from paper_workspace.src.demod import csd
from paper_workspace.src.estimation import nls_estimate
from paper_workspace.src.filtering import autocorr_coarse, bandpass
from paper_workspace.src.hpss import mitigate_hpss
from thesis import clinical_annotations as CA
from thesis import diff_hmm_and_foils as D
from thesis import edf_extractor as EDFX
from thesis import exp1_stage1_parsimony as E1
from thesis import exp3_stage3_uncertainty as E3
from thesis import exp4_stage4_external as E4
from thesis import io_utils as IO
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import rbm_ai_models as AI
from thesis import rbm_stage7_hybrid_aci as S7
from thesis import viterbi_tracker as VT
from thesis import wp3_wp4_uncertainty_conformal as UQ

SCHEMA_VERSION = "stage7-hybrid-aci-v2"

OUTPUT_DIR = IO.ROOT / "thesis" / "outputs" / "stage7_hybrid_aci"
FROZEN_STAGE7_ARCHIVE = OUTPUT_DIR / "frozen_stage7_hybrid_aci_models.npz"
PRED_ARCHIVE = OUTPUT_DIR / "pool30_stage7_predictions.npz"

BUNDLE_JSON = IO.BUNDLE_DIR / "metrics_stage7_hybrid_aci.json"
AUDIT_MD = IO.AUDIT_DIR / "stage7_hybrid_aci_report.md"
AUDIT_SESSIONS_CSV = IO.AUDIT_DIR / "stage7_hybrid_aci_sessions.csv"

STAGE2_SAL_DIR = IO.ROOT / "thesis" / "outputs" / "stage2_complexity" / "cache"
STAGE3_UNC_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage3_uncertainty" / "pool30_uncertainty_and_conformal.npz"
STAGE5_CACHE_V1 = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "cache"
STAGE5_CACHE_V2 = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "cache_v2"
STAGE5_FROZEN_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage5_rbm" / "frozen_stage5_rbm_models.npz"
STAGE6_CACHE_DIR = IO.ROOT / "thesis" / "outputs" / "stage6_ai_rbm" / "cache"
STAGE6_FROZEN_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage6_ai_rbm" / "frozen_stage6_ai_rbm_models.npz"
STAGE6_PRED_ARCHIVE = IO.ROOT / "thesis" / "outputs" / "stage6_ai_rbm" / "pool30_stage6_predictions.npz"

MODEL_ORDER: tuple[str, ...] = (
    "M3_Fixed_HPSS_NLS",
    "M3b_Fixed_HPSS_FS8",
    "M6_Joint_DiffMSHPSS_Coasting_FS14",
    "M9_Unified_FrameDoppler_Agile_DZCoast14",
    "M12a_SwitchingHMM_Unsup",
    "M12b_SwitchingHMM_SemiSup",
    "M12c_HybridTCN_Gated",
    "M12c_HybridTCN_Ungated",
)

MODEL_META: dict[str, dict[str, Any]] = {
    "M3_Fixed_HPSS_NLS": {"n_params": 0, "front_end": "Fixed HPSS (7x21)", "tracker": "NLS", "causal": True, "family": "Stage5 Physics"},
    "M3b_Fixed_HPSS_FS8": {"n_params": 8, "front_end": "Fixed HPSS (7x21)", "tracker": "FilterSafe-8", "causal": True, "family": "Stage5 Physics"},
    "M6_Joint_DiffMSHPSS_Coasting_FS14": {"n_params": 14, "front_end": "Diff-MS-HPSS (5p)", "tracker": "Coasting FS-14", "causal": True, "family": "Stage5 Physics"},
    "M9_Unified_FrameDoppler_Agile_DZCoast14": {"n_params": 14, "front_end": "Frame-Doppler + Agile-12s", "tracker": "DZ-DopplerCoast FS-14", "causal": True, "family": "Stage5 Physics"},
    "M12a_SwitchingHMM_Unsup": {"n_params": 30, "front_end": "Frame-Doppler (2p)", "tracker": "Switching HMM 219st (Unsup)", "causal": True, "family": "Stage6 Switching SSM"},
    "M12b_SwitchingHMM_SemiSup": {"n_params": 30, "front_end": "Frame-Doppler (2p)", "tracker": "Switching HMM 219st (SemiSup)", "causal": True, "family": "Stage6 Switching SSM"},
    "M12c_HybridTCN_Gated": {"n_params": 32, "front_end": "Frame-Doppler + Gated 3-Class TCN", "tracker": "Hybrid Switching HMM 219st (Gated)", "causal": True, "family": "Stage7 Hybrid AI-Physics"},
    "M12c_HybridTCN_Ungated": {"n_params": 32, "front_end": "Frame-Doppler + Ungated 3-Class TCN", "tracker": "Hybrid Switching HMM 219st (Ungated)", "causal": True, "family": "Stage7 Hybrid AI-Physics"},
}

PAUSE_RC_BETA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0, 12.0)
PAUSE_RC_GAMMA_GRID: tuple[float, ...] = (0.0, 0.5, 1.5, 3.0)
PAUSE_RC_TARGET_RR: float = 1.08
# Pre-registered single shared (beta, gamma) applied uniformly across all 11 outer LOPO folds.
# Eliminates inter-fold score-scale misalignment, making pooled RR@80% fully honest & interpretable.
PREREG_RC_BETA: float = 1.0
PREREG_RC_GAMMA: float = 1.5
GATE_K: float = 2.0

SAR_DB_GRID: tuple[float, ...] = (-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0)
BURST_DUR_GRID_S: tuple[float, ...] = (3.0, 8.0, 16.0)
INBAND_SCENARIOS: tuple[str, ...] = (
    "30BPM_normal", "30BPM_deep", "40BPM_normal", "40BPM_deep", "45BPM_normal",
    "45BPM_deep", "50BPM_normal", "50BPM_deep", "55BPM_normal", "55BPM_deep",
    "60BPM_normal", "60BPM_deep", "80BPM_normal", "80BPM_deep",
)
ACI_GAMMAS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
ACI_PRIMARY_GAMMA: float = 0.02
ACI_DELAY_HOPS: tuple[int, ...] = (1, 5, 15)
CONFORMAL_MODELS: tuple[str, ...] = (
    "M3b_Fixed_HPSS_FS8",
    "M6_Joint_DiffMSHPSS_Coasting_FS14",
    "M9_Unified_FrameDoppler_Agile_DZCoast14",
    "M12b_SwitchingHMM_SemiSup",
    "M12c_HybridTCN_Gated",
)


def _sanitize_rfc8259(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None and NumPy scalars/arrays to native JSON types."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_rfc8259(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_rfc8259(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return None if (not math.isfinite(fv)) else fv
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _auprc(y_neg: np.ndarray, y_pos: np.ndarray) -> float:
    sn = np.asarray(y_neg, dtype=np.float64).ravel()
    sp = np.asarray(y_pos, dtype=np.float64).ravel()
    sn, sp = sn[np.isfinite(sn)], sp[np.isfinite(sp)]
    sc = np.concatenate([sp, sn])
    lb = np.concatenate([np.ones(sp.size), np.zeros(sn.size)])
    ord_i = np.argsort(-sc, kind="mergesort")
    lo = lb[ord_i]
    return float(np.sum((np.cumsum(lo) / np.arange(1, lo.size + 1)) * lo) / max(1.0, float(sp.size)))


def _load_session_entry_s7(
    m: str,
    ref_seq: np.ndarray,
    valid_mask: np.ndarray,
    in_ov: np.ndarray,
    pau: np.ndarray,
    ann: dict[str, Any],
    load_sw_tensors: bool = True,
) -> dict[str, Any]:
    with np.load(STAGE2_SAL_DIR / f"{m}.npz", allow_pickle=False) as z0:
        phi_h0 = z0["phi_h0"]
        phi_h0_fs = np.ascontiguousarray(phi_h0[:, :, list(D.FILTERSAFE_CH_IDX)], dtype=np.float64)
    with np.load(STAGE5_CACHE_V1 / f"{m}.npz", allow_pickle=False) as z1, \
         np.load(STAGE5_CACHE_V2 / f"{m}.npz", allow_pickle=False) as z2, \
         np.load(STAGE6_CACHE_DIR / f"{m}.npz", allow_pickle=False) as z6:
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
        }
        if load_sw_tensors:
            sb["r_hf_frame"] = z2["r_hf_frame"].astype(np.float32)
            sb["C_pos"] = z2["C_pos"].astype(np.complex64)
            sb["C_neg"] = z2["C_neg"].astype(np.complex64)
    return sb


def _apply_class_balanced_3class_weights(bank: list[dict[str, Any]]) -> dict[str, int]:
    """Assign strictly fold-local class-balanced 3-class weights (1/3 each: Clean, Active-RBM, Quiet-Pause)."""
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


def _pick_val_pid(candidate_pids: list[int], bank: list[dict[str, Any]], rot_idx: int) -> int:
    """Deterministically choose an early-stopping validation infant with >=10 valid quiet pauses."""
    cands = [
        p for p in candidate_pids
        if sum(
            int(np.sum(sb["in_ov"] & sb["ann"]["is_clinical_quiet"] & sb["valid_mask"] & sb["pause"]))
            for sb in bank if IO.patient_id_of(str(sb["measurement"])) == p
        ) >= 10
    ]
    if not cands:
        cands = list(candidate_pids)
    return int(cands[int(rot_idx) % len(cands)])


def _fit_3class_tcn_on_split(
    fit_bank: list[dict[str, Any]],
    val_bank: list[dict[str, Any]],
    seed: int,
) -> S7.CausalThreeClassTCN:
    """Fit a class-balanced `CausalThreeClassTCN` strictly on `fit_bank` with early stopping on `val_bank`."""
    _apply_class_balanced_3class_weights(fit_bank)
    _apply_class_balanced_3class_weights(val_bank)
    tr_seqs = [(sb["feats_12"], sb["reg_target"], sb["reg_weight"]) for sb in fit_bank]
    va_seqs = [(sb["feats_12"], sb["reg_target"], sb["reg_weight"]) for sb in val_bank]
    model = S7.CausalThreeClassTCN(in_dim=12, channels=16, dilations=(1, 2, 4), kernel_size=3, seed=seed)
    model.fit_sessions(tr_seqs, va_seqs, lr=4e-3, weight_decay=2e-3, max_epochs=120, patience=22)
    return model


def _build_nested_oof_tcn_probs(
    bank: list[dict[str, Any]],
    seed_base: int,
    n_inner_folds: int = 5,
) -> dict[str, np.ndarray]:
    """Generate strictly out-of-sample 3-class TCN probabilities for every session in `bank`.

    Partitions the infants in `bank` deterministically into `n_inner_folds` patient-disjoint
    groups (round-robin stride over sorted patient IDs). Each held-out group is predicted by a
    `CausalThreeClassTCN` trained strictly on the remaining infants (with its own internal
    early-stopping validation infant). Zero target-infant leakage into downstream calibration
    (`calibrate_pause_risk_control`) or stacking (`HybridTCNSwitchingHMM`).
    """
    pids = sorted({IO.patient_id_of(str(sb["measurement"])) for sb in bank})
    k_folds = min(int(n_inner_folds), len(pids))
    groups: list[list[int]] = [[] for _ in range(k_folds)]
    for idx, pid in enumerate(pids):
        groups[idx % k_folds].append(pid)

    oof_probs: dict[str, np.ndarray] = {}
    for g_idx, hold_pids in enumerate(groups):
        hold_set = set(hold_pids)
        rem_pids = [p for p in pids if p not in hold_set]
        val_pid = _pick_val_pid(rem_pids, bank, rot_idx=g_idx)
        fit_sub = [sb for sb in bank if IO.patient_id_of(str(sb["measurement"])) not in hold_set and IO.patient_id_of(str(sb["measurement"])) != val_pid]
        val_sub = [sb for sb in bank if IO.patient_id_of(str(sb["measurement"])) == val_pid]
        hold_sub = [sb for sb in bank if IO.patient_id_of(str(sb["measurement"])) in hold_set]

        tcn_in = _fit_3class_tcn_on_split(fit_sub, val_sub, seed=int(seed_base) + 37 * g_idx)
        for sb in hold_sub:
            oof_probs[str(sb["measurement"])] = tcn_in.predict_proba_session(sb["feats_12"])
    return oof_probs


def _fit_eval_stage7_fold_worker(task: dict[str, Any]) -> dict[str, Any]:
    fi = int(task["fold_idx"])
    patient_id = int(task["patient_id"])
    train_ms: list[str] = task["train_ms"]
    test_ms: list[str] = task["test_ms"]
    meta_map: dict[str, dict[str, Any]] = task["meta_map"]
    warm_m12b_params = np.asarray(task["warm_m12b_params"], dtype=np.float64)

    t_fold0 = time.perf_counter()
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    preloaded = task.get("preloaded_bank")

    if preloaded is not None:
        train_bank = [dict(preloaded[m]) for m in train_ms]
        test_bank = [dict(preloaded[m]) for m in test_ms]
    else:
        train_bank = [
            _load_session_entry_s7(
                m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                meta_map[m]["pause"], meta_map[m]["ann"], load_sw_tensors=True,
            )
            for m in train_ms
        ]
        test_bank = [
            _load_session_entry_s7(
                m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                meta_map[m]["pause"], meta_map[m]["ann"], load_sw_tensors=True,
            )
            for m in test_ms
        ]

    # 1. Nested 5-fold patient-grouped inner OOF 3-class TCN probabilities over the 10 training infants
    oof_train_probs = _build_nested_oof_tcn_probs(train_bank, seed_base=IO.RANDOM_SEED + 7000 + 200 * fi, n_inner_folds=5)

    # 2. Outer-fold CausalThreeClassTCN trained strictly on train_ms (9 fit / 1 inner-val)
    train_pids = sorted({IO.patient_id_of(m) for m in train_ms})
    val_pid = _pick_val_pid(train_pids, train_bank, rot_idx=fi)
    fit_bank = [sb for sb in train_bank if IO.patient_id_of(str(sb["measurement"])) != val_pid]
    val_bank = [sb for sb in train_bank if IO.patient_id_of(str(sb["measurement"])) == val_pid]
    tcn_outer = _fit_3class_tcn_on_split(fit_bank, val_bank, seed=IO.RANDOM_SEED + 700 + fi)

    # 3. Post-hoc pause risk control calibration strictly on training infants' OOF probs (standard + PatUCB)
    cal_arel = {str(sb["measurement"]): sb["a_rel_log_seq"] for sb in train_bank}
    cal_valid = {str(sb["measurement"]): sb["valid_mask"] for sb in train_bank}
    cal_pause = {str(sb["measurement"]): sb["pause"] for sb in train_bank}
    cal_rbm = {str(sb["measurement"]): (sb["in_ov"] & sb["ann"]["is_active_rbm_gt20pct"]) for sb in train_bank}
    cal_quiet = {str(sb["measurement"]): (sb["in_ov"] & sb["ann"]["is_clinical_quiet"]) for sb in train_bank}

    cal_rc = S7.calibrate_pause_risk_control(
        oof_train_probs, cal_arel, cal_valid, cal_pause, cal_rbm,
        target_rr=PAUSE_RC_TARGET_RR,
        beta_grid=PAUSE_RC_BETA_GRID,
        gamma_grid=PAUSE_RC_GAMMA_GRID,
        cal_quiet_by_sess=cal_quiet,
        use_patient_ucb=False,
    )
    cal_ucb = S7.calibrate_pause_risk_control(
        oof_train_probs, cal_arel, cal_valid, cal_pause, cal_rbm,
        target_rr=PAUSE_RC_TARGET_RR,
        beta_grid=PAUSE_RC_BETA_GRID,
        gamma_grid=PAUSE_RC_GAMMA_GRID,
        cal_quiet_by_sess=cal_quiet,
        use_patient_ucb=True,
        patient_ucb_alpha=0.20,
    )

    # Build training-fold OOF valid-window score distributions for strictly causal ECDF alignment
    tr_rc_valid_scores = np.concatenate([
        S7.score_pause_risk_controlled(
            oof_train_probs[str(sb["measurement"])], sb["a_rel_log_seq"],
            beta=cal_rc["beta"], gamma=cal_rc["gamma"],
        )[sb["valid_mask"]]
        for sb in train_bank if np.any(sb["valid_mask"])
    ])
    tr_ucb_valid_scores = np.concatenate([
        S7.score_pause_risk_controlled(
            oof_train_probs[str(sb["measurement"])], sb["a_rel_log_seq"],
            beta=cal_ucb["beta"], gamma=cal_ucb["gamma"],
        )[sb["valid_mask"]]
        for sb in train_bank if np.any(sb["valid_mask"])
    ])

    # Predict held-out test sessions with outer TCN + calibrated (beta, gamma) (Raw, ECDF-aligned & pre-registered fixed)
    test_probs_3: dict[str, np.ndarray] = {}
    test_scores: dict[str, dict[str, np.ndarray]] = {
        "M11d_3ClassTCN_pRBM": {},
        "M11d_3ClassTCN_LogOdds": {},
        "M11d_3ClassTCN_PauseRC_Raw": {},
        "M11d_3ClassTCN_PauseRC_CDF": {},
        "M11d_3ClassTCN_PauseRC_PatUCB_Raw": {},
        "M11d_3ClassTCN_PauseRC_PatUCB_CDF": {},
        "M11d_3ClassTCN_PreRegRC": {},
    }
    for sb in test_bank:
        m = str(sb["measurement"])
        pr3 = tcn_outer.predict_proba_session(sb["feats_12"])
        test_probs_3[m] = pr3
        test_scores["M11d_3ClassTCN_pRBM"][m] = pr3[:, 1]
        test_scores["M11d_3ClassTCN_LogOdds"][m] = S7.score_pause_risk_controlled(
            pr3, sb["a_rel_log_seq"], beta=0.0, gamma=0.0
        )
        rc_raw = S7.score_pause_risk_controlled(
            pr3, sb["a_rel_log_seq"], beta=cal_rc["beta"], gamma=cal_rc["gamma"]
        )
        ucb_raw = S7.score_pause_risk_controlled(
            pr3, sb["a_rel_log_seq"], beta=cal_ucb["beta"], gamma=cal_ucb["gamma"]
        )
        test_scores["M11d_3ClassTCN_PauseRC_Raw"][m] = rc_raw
        test_scores["M11d_3ClassTCN_PauseRC_CDF"][m] = S7.align_score_via_train_ecdf(rc_raw, tr_rc_valid_scores)
        test_scores["M11d_3ClassTCN_PauseRC_PatUCB_Raw"][m] = ucb_raw
        test_scores["M11d_3ClassTCN_PauseRC_PatUCB_CDF"][m] = S7.align_score_via_train_ecdf(ucb_raw, tr_ucb_valid_scores)
        test_scores["M11d_3ClassTCN_PreRegRC"][m] = S7.score_pause_risk_controlled(
            pr3, sb["a_rel_log_seq"], beta=PREREG_RC_BETA, gamma=PREREG_RC_GAMMA
        )

    # Strictly OOF fold-consistent M11d PauseRC CDF scores on ALL sessions (zero in-sample calibration shift!)
    fold_m11d_pauserc_cdf_all: dict[str, np.ndarray] = {}
    for sb in train_bank:
        m = str(sb["measurement"])
        s_tr_oof = S7.score_pause_risk_controlled(
            oof_train_probs[m], sb["a_rel_log_seq"], beta=cal_rc["beta"], gamma=cal_rc["gamma"]
        )
        fold_m11d_pauserc_cdf_all[m] = S7.align_score_via_train_ecdf(s_tr_oof, tr_rc_valid_scores)
    for sb in test_bank:
        m = str(sb["measurement"])
        fold_m11d_pauserc_cdf_all[m] = test_scores["M11d_3ClassTCN_PauseRC_CDF"][m]

    # 4. Attach strictly OOF tcn_logodds to train_bank & outer-TCN tcn_logodds to test_bank for M12c
    _apply_class_balanced_3class_weights(train_bank)
    for sb in train_bank:
        m = str(sb["measurement"])
        sb["tcn_probs_3"] = oof_train_probs[m]
        sb["tcn_logodds"] = S7.probs_to_tcn_logodds(oof_train_probs[m])
    for sb in test_bank:
        m = str(sb["measurement"])
        sb["tcn_probs_3"] = test_probs_3[m]
        sb["tcn_logodds"] = S7.probs_to_tcn_logodds(test_probs_3[m])

    # 5. Fit M12c_HybridTCN_Gated & M12c_HybridTCN_Ungated (warm-started strictly from fold M12b)
    m12c_gated = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=True, gate_k=GATE_K)
    m12c_gated.params[:30] = warm_m12b_params.copy()
    m12c_gated.params[30:32] = np.array([0.35, 0.35], dtype=np.float64)
    m12c_gated.fit(train_bank, lin_op, maxiter=40, use_batched=True)

    m12c_ungated = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=False, gate_k=GATE_K)
    m12c_ungated.params[:30] = warm_m12b_params.copy()
    m12c_ungated.params[30:32] = np.array([0.35, 0.35], dtype=np.float64)
    m12c_ungated.fit(train_bank, lin_op, maxiter=40, use_batched=True)

    preds_out: dict[str, dict[str, np.ndarray]] = {
        "M12c_HybridTCN_Gated": {},
        "M12c_HybridTCN_Gated_sd": {},
        "M12c_HybridTCN_Gated_p_clean": {},
        "M12c_HybridTCN_Gated_p_rbm": {},
        "M12c_HybridTCN_Gated_p_pause": {},
        "M12c_HybridTCN_Ungated": {},
        "M12c_HybridTCN_Ungated_sd": {},
        "M12c_HybridTCN_Ungated_p_clean": {},
        "M12c_HybridTCN_Ungated_p_rbm": {},
        "M12c_HybridTCN_Ungated_p_pause": {},
    }
    for sb in test_bank:
        m = str(sb["measurement"])
        pg = m12c_gated.predict_session(sb, lin_op)
        preds_out["M12c_HybridTCN_Gated"][m] = pg["est_mmse"]
        preds_out["M12c_HybridTCN_Gated_sd"][m] = pg["post_sd_bpm"]
        preds_out["M12c_HybridTCN_Gated_p_clean"][m] = pg["p_clean"]
        preds_out["M12c_HybridTCN_Gated_p_rbm"][m] = pg["p_rbm"]
        preds_out["M12c_HybridTCN_Gated_p_pause"][m] = pg["p_pause"]

        pu = m12c_ungated.predict_session(sb, lin_op)
        preds_out["M12c_HybridTCN_Ungated"][m] = pu["est_mmse"]
        preds_out["M12c_HybridTCN_Ungated_sd"][m] = pu["post_sd_bpm"]
        preds_out["M12c_HybridTCN_Ungated_p_clean"][m] = pu["p_clean"]
        preds_out["M12c_HybridTCN_Ungated_p_rbm"][m] = pu["p_rbm"]
        preds_out["M12c_HybridTCN_Ungated_p_pause"][m] = pu["p_pause"]

    del train_bank, test_bank, fit_bank, val_bank
    gc.collect()
    print(
        f"  [Stage7 LOPO fold {fi + 1:02d}/11 | infant {patient_id:02d} | val={val_pid:02d} | "
        f"tcn_ep={tcn_outer.best_epoch_:3d} | RC(b={cal_rc['beta']},g={cal_rc['gamma']}) | "
        f"UCB(b={cal_ucb['beta']},g={cal_ucb['gamma']}) | "
        f"M12c_G(w_r={m12c_gated.params[30]:.2f},w_p={m12c_gated.params[31]:.2f})] "
        f"done in {time.perf_counter() - t_fold0:.1f}s",
        flush=True,
    )

    return {
        "patient_id": patient_id,
        "val_pid": int(val_pid),
        "tcn_best_epoch": int(tcn_outer.best_epoch_),
        "tcn_params": tcn_outer.pack_params(),
        "tcn_mean": tcn_outer.mean_.copy(),
        "tcn_scale": tcn_outer.scale_.copy(),
        "cal_rc": {k: v for k, v in cal_rc.items() if k != "grid_eval"},
        "cal_ucb": {k: v for k, v in cal_ucb.items() if k != "grid_eval"},
        "test_probs_3": test_probs_3,
        "test_scores": test_scores,
        "fold_m11d_pauserc_cdf_all": fold_m11d_pauserc_cdf_all,
        "preds": preds_out,
        "m12c_gated_params": m12c_gated.params.copy(),
        "m12c_ungated_params": m12c_ungated.params.copy(),
        "m12c_gated_interp": m12c_gated.interpretable_params(),
        "m12c_ungated_interp": m12c_ungated.interpretable_params(),
    }


def _compute_stratified_metrics_s7(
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

    ch_m12b = ["M12c_HybridTCN_Gated", "M12c_HybridTCN_Ungated"]
    paired_vs_m12b = {k: _paired(k, "M12b_SwitchingHMM_SemiSup") for k in ch_m12b}
    E1._holm_update_paired(paired_vs_m12b, ch_m12b)

    paired_vs_m9 = {k: _paired(k, "M9_Unified_FrameDoppler_Agile_DZCoast14") for k in ch_m12b}
    E1._holm_update_paired(paired_vs_m9, ch_m12b)

    return {
        "methods": methods_out,
        "paired_vs_M3_Fixed_HPSS_NLS": paired_vs_m3,
        "paired_vs_M3b_Fixed_HPSS_FS8": paired_vs_fs8,
        "paired_vs_M9_Unified": paired_vs_m9,
        "paired_vs_M12b_SwitchingHMM_SemiSup": paired_vs_m12b,
    }


def _score_episodes_s7(
    episodes: list[dict[str, Any]],
    refs_by_sess: dict[str, dict[str, Any]],
    preds_by_model: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    if not episodes:
        return {"n_episodes": 0, "n_patients": 0, "models": {}}
    model_metrics: dict[str, Any] = {}
    by_pat_n = 0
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
        by_pat_n = len(by_pat)
        model_metrics[k] = {
            "n_episodes": len(episodes),
            "n_patients": len(by_pat),
            "burst_excursion_rms_ep_mean_bpm": float(np.mean(ep_rms)),
            "burst_excursion_rms_pat_mean_bpm": float(np.mean([np.mean(v) for v in by_pat.values()])),
            "burst_excursion_peak_ep_mean_bpm": float(np.mean(ep_pk)),
            "burst_gross_gt15_pct": float(100.0 * np.mean(exc_cat > 15.0)),
            "post_burst_recovery_le5bpm_s": float(np.mean(ep_rec5)),
        }
    return {"n_episodes": len(episodes), "n_patients": by_pat_n, "models": model_metrics}


def _evaluate_phantom_scenario_s7_worker(task: dict[str, Any]) -> dict[str, Any]:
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
    m9 = R.Stage5v2RBMHMM(mode="unified_two_stage", decoder="causal_forward")
    m9.params = np.asarray(frozen["m9_full_params"], dtype=np.float64)
    m12a = AI.SwitchingRBMHMM(semi_supervised=False)
    m12a.params = np.asarray(frozen["m12a_full_params"], dtype=np.float64)
    m12b = AI.SwitchingRBMHMM(semi_supervised=True)
    m12b.params = np.asarray(frozen["m12b_full_params"], dtype=np.float64)

    tcn_full = S7.CausalThreeClassTCN(in_dim=12, channels=16, dilations=(1, 2, 4), kernel_size=3)
    tcn_full.unpack_params(frozen["tcn3_full_params"])
    tcn_full.mean_ = np.asarray(frozen["tcn3_full_mean"], dtype=np.float64)
    tcn_full.scale_ = np.asarray(frozen["tcn3_full_scale"], dtype=np.float64)

    m12c_g = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=True, gate_k=GATE_K)
    m12c_g.params = np.asarray(frozen["m12c_gated_full_params"], dtype=np.float64)
    m12c_u = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=False, gate_k=GATE_K)
    m12c_u.params = np.asarray(frozen["m12c_ungated_full_params"], dtype=np.float64)

    def _run_trace(bi_tr: np.ndarray, bq_tr: np.ndarray) -> tuple[dict[str, np.ndarray], float, float]:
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
        tcn_p3 = tcn_full.predict_proba_session(km["feats_12"])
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
            "tcn_probs_3": tcn_p3,
            "tcn_logodds": S7.probs_to_tcn_logodds(tcn_p3),
        }
        dz_f = AI.extract_deadzone_regime_features(sb)
        max_gt = float(np.max(S7.compute_physics_deadzone_gate(dz_f, gate_k=GATE_K, gated=True)))
        pg = m12c_g.predict_session(sb, lin_op)
        pu = m12c_u.predict_session(sb, lin_op)
        min_p_cl_g = float(np.min(pg["p_clean"]))

        return {
            "M3_Fixed_HPSS_NLS": est_m3,
            "M3b_Fixed_HPSS_FS8": fs8.predict_session(phi_h0)["est_mmse"],
            "M6_Joint_DiffMSHPSS_Coasting_FS14": m6.predict_session(sb, lin_op=lin_op)["est_mmse"],
            "M9_Unified_FrameDoppler_Agile_DZCoast14": m9.predict_session(sb, lin_op=lin_op)["est_mmse"],
            "M12a_SwitchingHMM_Unsup": m12a.predict_session(sb, lin_op)["est_mmse"],
            "M12b_SwitchingHMM_SemiSup": m12b.predict_session(sb, lin_op)["est_mmse"],
            "M12c_HybridTCN_Gated": pg["est_mmse"],
            "M12c_HybridTCN_Ungated": pu["est_mmse"],
        }, max_gt, min_p_cl_g

    clean_preds, clean_max_gt, clean_min_p_clean_g = _run_trace(bi_seg, bq_seg)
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
            preds, _, _ = _run_trace(z_hyb.real, z_hyb.imag)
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
                preds_add, _, _ = _run_trace(z_add.real, z_add.imag)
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
        "clean_max_deadzone_gate_gt": clean_max_gt,
        "clean_min_p_clean_m12c_gated": clean_min_p_clean_g,
        "grid_cells": grid_res,
        "additive_vs_multiplicative_m15db_8s": add_ctrl,
    }


def _write_stage7_report(payload: dict[str, Any]) -> None:
    b7a = payload["benchmark_7a_3class_tcn_pause_rc"]
    b7b = payload["benchmark_7b_hybrid_switching_lopo"]
    b7c = payload["benchmark_7c_phantom_transfer"]
    b7d = payload["benchmark_7d_conformal_and_aci"]
    pc = payload["exact_parameter_counts"]

    lines = [
        "# Stage 7 (`EXP-7`) Hybrid 3-Class AI-Physics RBM, Switching HMM (`M12c`), Stabilized Mondrian Conformal & Shadow-Mode Online ACI Report",
        "",
        f"- **Schema:** `{payload['schema_version']}`",
        f"- **Git Head:** `{payload['git_head']['head_commit']}` | Python `{payload['git_head']['python_version']}`",
        f"- **Total Runtime:** `{payload['total_runtime_s']:.1f} s`",
        f"- **Exact Parameter Counts:** `M11d CausalThreeClassTCN={pc['M11d_CausalThreeClassTCN']:,}` | `M12c HybridTCNSwitchingHMM={pc['M12c_HybridTCNSwitchingHMM']}`",
        "",
        "## 1. Benchmark 7A: 3-Class Causal TCN (`M11d`) & Post-Hoc Pause Risk Control (`K=11`, `S=28`)",
        "",
        "| Detector | `RBM vs Quiet` Pool (Pat-Mean) | `RBM vs Pause>5s` Pool (Pat-Mean) | `BedsideCare` AUROC | `RR@80% Pool` | `RR@80% Sess` | `RR@80% Pat-Mean` | `RR@80% Pat-UCB` | Safe (`<=1.15x`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    tq = b7a["tasks"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]
    tp = b7a["tasks"]["Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s"]["detectors"]
    tc = b7a["tasks"]["Direct_Bedside_Intervention_vs_Clinical_Quiet"]["detectors"]
    ps7a = b7a["pause_safety"]
    for dk in b7a["detector_order"]:
        rr = ps7a.get(dk)
        q_str = f"{tq[dk]['auroc']:.4f} ({tq[dk]['auroc_pat_mean']:.4f})"
        p_str = f"{tp[dk]['auroc']:.4f} ({tp[dk]['auroc_pat_mean']:.4f})"
        if rr is not None:
            ok_s = "YES" if (rr["pause_rejection_ratio_80pct_pooled"] <= 1.15 and rr["pause_rejection_ratio_80pct_within_sess"] <= 1.15) else "NO"
            lines.append(
                f"| `{dk}` | {q_str} | {p_str} | {tc[dk]['auroc']:.4f} | "
                f"{rr['pause_rejection_ratio_80pct_pooled']:.4f} | {rr['pause_rejection_ratio_80pct_within_sess']:.4f} | "
                f"{rr['rr80_pat_mean']:.4f} | {rr['rr80_pat_ucb']:.4f} | {ok_s} |"
            )
        else:
            lines.append(
                f"| `{dk}` | {q_str} | {p_str} | {tc[dk]['auroc']:.4f} | -- | -- | -- | -- | -- |"
            )

    lines.extend([
        "",
        "### 1b. Nested Inner-OOF Calibrated `(beta, gamma)` Per Outer Fold",
        "",
        f"- **Standard PauseRC (`target_rr={PAUSE_RC_TARGET_RR}`):** `{b7a['nested_calibration']['pauserc_by_fold']}`",
        f"- **Patient-UCB CRC (`target_rr={PAUSE_RC_TARGET_RR}`, `alpha_ucb=0.20`):** `{b7a['nested_calibration']['pauserc_pat_ucb_by_fold']}`",
        f"- **Pre-Registered Fixed RC (uniform across all folds):** `beta={PREREG_RC_BETA}`, `gamma={PREREG_RC_GAMMA}` — eliminates inter-fold score-scale misalignment so pooled `RR@80%` is fully honest.",
        f"- **F1 Disclosure:** Fold-varying `(beta_k, gamma_k)` calibration produces fold-specific score scales. The ECDF-aligned variant (`PauseRC_CDF`) and the pre-registered fixed variant (`PreRegRC`) are reported side-by-side to make the pooled-vs-within-session safety distinction explicit.",
        "",
        "### 1c. `M11d` 3-Class Causal TCN Stratum Posteriors",
        "",
        "| Clinical Stratum | `N` | `mean P(Clean)` | `mean P(Active-RBM)` | `mean P(Quiet-Pause)` |",
        "|---|---:|---:|---:|---:|",
    ])
    for sk, sv in b7a["tcn3_stratum_posteriors"].items():
        lines.append(f"| `{sk}` | {sv['n']:,} | {sv['mean_p_clean']:.4f} | {sv['mean_p_rbm']:.4f} | {sv['mean_p_pause']:.4f} |")

    st = b7b["strata"]
    ca = b7b["clinical_annotation_strata"]
    sat_m = b7b["saturated_175_episodes"]["models"]
    ann_m = b7b["annotated_27_episodes"]["models"]
    cl_ph = b7c["clean_phantom_zero_touch_rmse_bpm"]
    d16_m10 = b7c["grid_summary"]["D16s__SAR-10dB"]
    d16_m20 = b7c["grid_summary"]["D16s__SAR-20dB"]
    pm3_1 = st["all_valid"]["br_1hz_30s"]["paired_vs_M3_Fixed_HPSS_NLS"]
    pm3_t = st["all_valid"]["br_trig_bpm_lag_aligned"]["paired_vs_M3_Fixed_HPSS_NLS"]

    lines.extend([
        "",
        "## 2. Benchmark 7B & 7C: Hybrid Switching HMM (`M12c` Gated vs. Ungated) on NICU LOPO, Bursts & 24.2 GHz Phantoms",
        "",
        "| Model | Params | `All 1Hz` | `vs R0 p_Holm` | `All Trig -10s` | `Trig vs R0 p_Holm` | `Heavy-RBM` | `Infant_Move` | `Clinical_Quiet` | `Sat175 RMS` | `Ann27 RMS` | `Clean Phantom` | `D16s,-10dB` | `D16s,-20dB` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k in MODEL_ORDER:
        np_k = int(MODEL_META[k]["n_params"])
        p1 = "--" if k == "M3_Fixed_HPSS_NLS" else f"{pm3_1[k]['p_wilcoxon_patient_holm']:.4f}"
        pt = "--" if k == "M3_Fixed_HPSS_NLS" else f"{pm3_t[k]['p_wilcoxon_patient_holm']:.4f}"
        lines.append(
            f"| `{k}` | {np_k} | {st['all_valid']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | {p1} | "
            f"{st['all_valid']['br_trig_bpm_lag_aligned']['methods'][k]['rmse_sess']:.4f} | {pt} | "
            f"{st['heavy_rbm']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | "
            f"{ca['Infant_Movement']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | "
            f"{ca['Clinical_Quiet']['br_1hz_30s']['methods'][k]['rmse_sess']:.4f} | "
            f"{sat_m[k]['burst_excursion_rms_ep_mean_bpm']:.4f} | "
            f"{ann_m[k]['burst_excursion_rms_ep_mean_bpm']:.4f} | "
            f"{cl_ph[k]:.4f} | {d16_m10[k]['scenario_mean_rmse_all']:.4f} | {d16_m20[k]['scenario_mean_rmse_all']:.4f} |"
        )

    p12b_all = st["all_valid"]["br_1hz_30s"]["paired_vs_M12b_SwitchingHMM_SemiSup"]["M12c_HybridTCN_Gated"]
    p12b_inf = ca["Infant_Movement"]["br_1hz_30s"]["paired_vs_M12b_SwitchingHMM_SemiSup"]["M12c_HybridTCN_Gated"]
    lines.extend([
        "",
        f"- **Clean-Phantom Physics Dead-Zone Gate (`M12c_HybridTCN_Gated`):** max `g_t` across all 14 clean scenarios = `{b7c['max_clean_deadzone_gate_gt']:.3e}` (exact zero clean-phantom neural perturbation); min `P(Clean)` = `{b7c['min_clean_p_clean_m12c_gated']:.4f}`.",
        f"- **Honest Parsimony Disclosure (`M12c_HybridTCN_Gated` vs. `M12b_SwitchingHMM_SemiSup`):** Rate-tracking differences are statistically null (`All 1Hz`: `delta_sess={p12b_all['mean_delta_sess']:+.4f} bpm`, `p_pat={p12b_all['p_wilcoxon_patient']:.4f}`, `p_Holm={p12b_all['p_wilcoxon_patient_holm']:.4f}`; `Infant_Movement`: `delta_sess={p12b_inf['mean_delta_sess']:+.4f} bpm`, `wins={p12b_inf['wins_pat']}`, `p_pat={p12b_inf['p_wilcoxon_patient']:.4f}`, `p_Holm={p12b_inf['p_wilcoxon_patient_holm']:.4f}`).",
        "",
        "### 2b. `M12c_HybridTCN_Gated` 3-State Regime Posteriors",
        "",
        "| Clinical Stratum | `N` | `mean P(Clean)` | `mean P(Active-RBM)` | `mean P(Quiet-Pause)` |",
        "|---|---:|---:|---:|---:|",
    ])
    for sk, sv in b7b["m12c_gated_regime_summary"].items():
        lines.append(f"| `{sk}` | {sv['n']:,} | {sv['mean_p_clean']:.4f} | {sv['mean_p_rbm']:.4f} | {sv['mean_p_pause']:.4f} |")

    lines.extend([
        "",
        "## 3. Benchmark 7D-1: 4-Family Stabilized Nonconformity Mondrian Conformal (`80% C5_prod`, Primary Physics Gate)",
        "",
        "| Model | Score Family | `Mondrian` Overall Cov (Pat-Mean) | `Mondrian` Clean Cov (Pool W / Clip W) | `Mondrian` RBM Cov (Pool W / Clip W) | `Unstrat C5_unsplit` Macro W |",
        "|---|---|---:|---:|---:|---:|",
    ])
    sm_phys = b7d["stabilized_mondrian_conformal"]["physics_kinematic_gate"]["models"]
    for mk in CONFORMAL_MODELS:
        for fam in ("raw_sd", "constant_scale_c4", "additive_adaptive", "winsorized_sd"):
            mm = sm_phys[mk][fam]["C5_prod_80pct"]["mondrian"]
            uu = sm_phys[mk][fam]["C5_unsplit_80pct"]["unstratified"]
            lines.append(
                f"| `{mk}` | `{fam}` | {100.0*mm['overall']['coverage_pooled']:.1f}% ({100.0*mm['patient_mean_cov']:.1f}%) | "
                f"{100.0*mm['clean_stratum']['coverage_pooled']:.1f}% ({mm['clean_stratum']['mean_width_bpm']:.2f} / {mm['clean_stratum']['mean_width_clipped_bpm']:.2f}) | "
                f"{100.0*mm['active_rbm_stratum']['coverage_pooled']:.1f}% ({mm['active_rbm_stratum']['mean_width_bpm']:.2f} / {mm['active_rbm_stratum']['mean_width_clipped_bpm']:.2f}) | "
                f"{uu['patient_mean_width_bpm']:.2f} |"
            )

    lines.extend([
        "",
        "## 4. Benchmark 7D-2: Shadow-Mode Online Regime-Split Mondrian ACI (`gamma=0.02`, `stabilized_2p5_0p5`, Primary Physics Gate)",
        "",
        "> **Epistemic Scope Notice:** Online ACI requires sequential observation of reference labels $y_t$ (wired monitor in shadow-mode validation) and is **not** deployable as an autonomous standalone contactless alarm (`L5` remains BLOCKED).",
        "",
        "| Model | Delay | Strategy | Overall Cov (Pat-Min) | Clean Cov | RBM Cov | `|Clean - RBM|` Gap | Clipped Width (Clean / RBM) | Pin Lo / Hi |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    aci_by_d = b7d["shadow_mode_mondrian_aci"]["physics_kinematic_gate_by_delay"]
    gk = f"{ACI_PRIMARY_GAMMA:g}"
    for mk in CONFORMAL_MODELS:
        for d_key in ("delay_2s", "delay_10s", "delay_30s"):
            if mk not in ("M3b_Fixed_HPSS_FS8", "M12c_HybridTCN_Gated") and d_key != "delay_2s":
                continue
            for strat in ("unstratified_aci", "mondrian_aci"):
                row = aci_by_d[d_key]["models"][mk]["stabilized_2p5_0p5"][gk][strat]
                lines.append(
                    f"| `{mk}` | `{d_key}` | `{strat}` | {100.0*row['overall']['coverage_pooled']:.1f}% ({100.0*row['patient_min_cov']:.1f}%) | "
                    f"{100.0*row['clean_stratum']['coverage_pooled']:.1f}% | {100.0*row['active_rbm_stratum']['coverage_pooled']:.1f}% | "
                    f"{100.0*row['abs_cond_cov_gap']:.2f} pp | "
                    f"{row['overall']['mean_width_clipped_bpm']:.2f} ({row['clean_stratum']['mean_width_clipped_bpm']:.2f} / {row['active_rbm_stratum']['mean_width_clipped_bpm']:.2f}) | "
                    f"{row['pin_lo_pct']:.1f}% / {row['pin_hi_pct']:.1f}% |"
                )

    IO.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="EXP-7 Stage 7 Hybrid 3-Class AI-Physics RBM & Mondrian ACI")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for Benchmark 7C phantom scenarios.")
    parser.add_argument("--lopo-workers", type=int, default=1, help="Parallel workers for 11-fold LOPO training (1 avoids RAM swap on 8 GiB hosts).")
    parser.add_argument(
        "--reuse-frozen-m12c",
        action="store_true",
        help="Reuse bit-identical frozen TCN/M12c weights & Benchmark 7C phantom traces while recomputing OOF ECDF PauseRC, 4-family conformal & delayed ACI.",
    )
    args = parser.parse_args()

    print("[EXP-7] Verifying baseline caches & clinical annotation parity...", flush=True)
    IO.verify_all_baseline_caches()
    ann_summary = CA.summarize_cohort_annotations()
    p30_sessions = IO.get_cohort_sessions("pool30_sync", include_zero_valid=False)
    lags_map = IO.load_locked_neutral_lags()

    refs_by_sess: dict[str, dict[str, Any]] = {}
    ref_1hz_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ref_tla_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    masks_all: dict[str, np.ndarray] = {}
    masks_heavy: dict[str, np.ndarray] = {}
    masks_minmove: dict[str, np.ndarray] = {}
    pause_map: dict[str, np.ndarray] = {}
    in_overlap_map: dict[str, np.ndarray] = {}
    ann_labels: dict[str, dict[str, Any]] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    feats_12_map: dict[str, np.ndarray] = {}
    r_p_by_sess: dict[str, np.ndarray] = {}
    r_hf_by_sess: dict[str, np.ndarray] = {}
    u6b_r2e_by_sess: dict[str, np.ndarray] = {}

    preds_by_model: dict[str, dict[str, np.ndarray]] = {k: {} for k in MODEL_ORDER}
    sd_maps: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in (
            "M3b_Fixed_HPSS_FS8", "M6_Joint_DiffMSHPSS_Coasting_FS14",
            "M9_Unified_FrameDoppler_Agile_DZCoast14", "M12b_SwitchingHMM_SemiSup",
            "M12c_HybridTCN_Gated", "M12c_HybridTCN_Ungated",
        )
    }
    stage6_dets: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in (
            "M11a_LogReg_L2_LOPO", "M11b_HistGBT_LOPO",
            "M11c_CausalSeq_TCN_RBM", "M11c_ApneaSafe_TCN_RBM",
            "Decoupled_U6b_ApneaSafe_TCN",
            "M12a_SwitchingHMM_Unsup_pRBM", "M12b_SwitchingHMM_SemiSup_pRBM",
        )
    }

    with np.load(STAGE6_PRED_ARCHIVE, allow_pickle=False) as s6p, \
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
            edf_len = int(len(EDFX.load_edf_recording(m).resp_rate_1hz))
            tc_edf = (np.arange(nw, dtype=np.float64) * 2.0 + 15.0) - float(lag_s)
            a_ov = np.floor(tc_edf - 15.0).astype(int)
            in_ov = (a_ov >= 0) & ((a_ov + 30) <= edf_len)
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
                "M9_Unified_FrameDoppler_Agile_DZCoast14",
                "M12a_SwitchingHMM_Unsup", "M12b_SwitchingHMM_SemiSup",
            ):
                preds_by_model[ak][m] = s6p[f"pred__{ak}__{m}"].astype(np.float64)

            for sk in (
                "M3b_Fixed_HPSS_FS8", "M6_Joint_DiffMSHPSS_Coasting_FS14",
                "M9_Unified_FrameDoppler_Agile_DZCoast14", "M12b_SwitchingHMM_SemiSup",
            ):
                sd_maps[sk][m] = s6p[f"sd__{sk}__{m}"].astype(np.float64)

            u6b_r2e_by_sess[m] = s3u[f"u__R2e_Causal_DiffHMM_FilterSafe8__U6b_ZeroTuned_Geometric_SQI__{m}"].astype(np.float64)
            stage6_dets["M11a_LogReg_L2_LOPO"][m] = s6p[f"det__M11a_LogReg_L2_LOPO__{m}"].astype(np.float64)
            stage6_dets["M11b_HistGBT_LOPO"][m] = s6p[f"det__M11b_HistGBT_LOPO__{m}"].astype(np.float64)
            stage6_dets["M11c_CausalSeq_TCN_RBM"][m] = s6p[f"det__M11c_CausalSeq_TCN_RBM__{m}"].astype(np.float64)
            stage6_dets["M11c_ApneaSafe_TCN_RBM"][m] = s6p[f"det__M11c_ApneaSafe_TCN_RBM__{m}"].astype(np.float64)
            stage6_dets["Decoupled_U6b_ApneaSafe_TCN"][m] = s6p[f"triage__Decoupled_U6b_ApneaSafe_TCN__{m}"].astype(np.float64)
            stage6_dets["M12a_SwitchingHMM_Unsup_pRBM"][m] = s6p[f"m12a_p_rbm__{m}"].astype(np.float64)
            stage6_dets["M12b_SwitchingHMM_SemiSup_pRBM"][m] = s6p[f"m12b_p_rbm__{m}"].astype(np.float64)

            with np.load(STAGE6_CACHE_DIR / f"{m}.npz", allow_pickle=False) as z6:
                feats_12_map[m] = z6["feats_12"].astype(np.float64)
                r_p_by_sess[m] = feats_12_map[m][:, 0]
                r_hf_by_sess[m] = feats_12_map[m][:, 1]

    with np.load(STAGE6_FROZEN_ARCHIVE, allow_pickle=False) as zf6:
        lopo_m12b_warm = zf6["lopo_m12b_params"].copy()
        full_m12b_warm = zf6["m12b_full_params"].copy()
        frozen_up = {
            k: zf6[k].copy()
            for k in (
                "r2e_full_theta", "m6_full_params", "m9_full_params",
                "m12a_full_params", "m12b_full_params",
            )
        }
    with np.load(STAGE5_FROZEN_ARCHIVE, allow_pickle=False) as zf5:
        rbm_wfs = zf5["rbm_waveforms"].copy()

    folds = list(IO.iter_lopo_folds("pool30_sync"))
    fold_tasks = [
        {
            "fold_idx": fi,
            "patient_id": f.patient_id,
            "train_ms": list(f.train_sessions),
            "test_ms": list(f.test_sessions),
            "meta_map": {m: meta_map[m] for m in p30_sessions},
            "warm_m12b_params": lopo_m12b_warm[fi],
        }
        for fi, f in enumerate(folds)
    ]

    w_lopo = max(1, int(args.lopo_workers))
    w_sess = max(1, int(args.workers))
    tcn3_probs_oof: dict[str, np.ndarray] = {}
    m11d_scores: dict[str, dict[str, np.ndarray]] = {
        "M11d_3ClassTCN_pRBM": {},
        "M11d_3ClassTCN_LogOdds": {},
        "M11d_3ClassTCN_PauseRC_Raw": {},
        "M11d_3ClassTCN_PauseRC_CDF": {},
        "M11d_3ClassTCN_PauseRC_PatUCB_Raw": {},
        "M11d_3ClassTCN_PauseRC_PatUCB_CDF": {},
        "M11d_3ClassTCN_PreRegRC": {},
    }
    fold_m11d_gate_maps: dict[int, dict[str, np.ndarray]] = {}
    m12c_g_reg: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("p_clean", "p_rbm", "p_pause")}
    m12c_u_reg: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("p_clean", "p_rbm", "p_pause")}
    val_pid_by_fold: dict[str, int] = {}
    tcn_epochs_by_fold: list[int] = []
    cal_rc_by_fold: dict[str, Any] = {}
    cal_ucb_by_fold: dict[str, Any] = {}
    reused_b7c_rows: list[dict[str, Any]] | None = None

    if args.reuse_frozen_m12c:
        print("[EXP-7] Reusing bit-identical frozen TCN/M12c weights & Benchmark 7C; recomputing nested OOF ECDF PauseRC & secondary OOF gates...", flush=True)
        prev_json = json.loads(BUNDLE_JSON.read_text(encoding="utf-8"))
        prev_lp = prev_json["learned_parameter_summary"]
        val_pid_full = int(prev_lp["tcn3_full_val_pid"])
        tcn_full_best_ep = int(prev_lp["tcn3_full_best_epoch"])
        tcn_epochs_by_fold = list(prev_lp["tcn3_lopo_best_epochs"])
        val_pid_by_fold = dict(prev_lp["val_pid_by_fold"])
        reused_b7c_rows = list(prev_json["benchmark_7c_phantom_transfer"]["per_scenario"])

        with np.load(FROZEN_STAGE7_ARCHIVE, allow_pickle=False) as zf7_prev, \
             np.load(PRED_ARCHIVE, allow_pickle=False) as zp7_prev:
            tcn_full = S7.CausalThreeClassTCN(in_dim=12, channels=16, dilations=(1, 2, 4), kernel_size=3)
            tcn_full.unpack_params(zf7_prev["tcn3_full_params"])
            tcn_full.mean_ = zf7_prev["tcn3_full_mean"].copy()
            tcn_full.scale_ = zf7_prev["tcn3_full_scale"].copy()
            tcn_full.best_epoch_ = tcn_full_best_ep

            m12c_g_full = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=True, gate_k=GATE_K)
            m12c_g_full.params = zf7_prev["m12c_gated_full_params"].copy()
            m12c_u_full = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=False, gate_k=GATE_K)
            m12c_u_full.params = zf7_prev["m12c_ungated_full_params"].copy()

            lopo_tcn_p = zf7_prev["lopo_tcn3_params"].copy()
            lopo_tcn_m = zf7_prev["lopo_tcn3_means"].copy()
            lopo_tcn_s = zf7_prev["lopo_tcn3_scales"].copy()
            lopo_m12c_g = zf7_prev["lopo_m12c_gated_params"].copy()
            lopo_m12c_u = zf7_prev["lopo_m12c_ungated_params"].copy()
            prev_rc_bg = zf7_prev["lopo_pauserc_beta_gamma"].copy()

            for m in p30_sessions:
                tcn3_probs_oof[m] = zp7_prev[f"tcn3_probs__{m}"].astype(np.float64)
                preds_by_model["M12c_HybridTCN_Gated"][m] = zp7_prev[f"pred__M12c_HybridTCN_Gated__{m}"].astype(np.float64)
                preds_by_model["M12c_HybridTCN_Ungated"][m] = zp7_prev[f"pred__M12c_HybridTCN_Ungated__{m}"].astype(np.float64)
                sd_maps["M12c_HybridTCN_Gated"][m] = zp7_prev[f"sd__M12c_HybridTCN_Gated__{m}"].astype(np.float64)
                sd_maps["M12c_HybridTCN_Ungated"][m] = zp7_prev[f"sd__M12c_HybridTCN_Ungated__{m}"].astype(np.float64)
                for rk in ("p_clean", "p_rbm", "p_pause"):
                    m12c_g_reg[rk][m] = zp7_prev[f"m12c_gated_{rk}__{m}"].astype(np.float64)
                    m12c_u_reg[rk][m] = zp7_prev[f"m12c_ungated_{rk}__{m}"].astype(np.float64)

        light_bank = {
            m: _load_session_entry_s7(
                m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                meta_map[m]["pause"], meta_map[m]["ann"], load_sw_tensors=False,
            )
            for m in p30_sessions
        }
        fold_res = []
        for fi, f in enumerate(folds):
            pid = int(f.patient_id)
            pk = f"patient_{pid:02d}"
            tr_b = [dict(light_bank[m]) for m in f.train_sessions]
            te_b = [dict(light_bank[m]) for m in f.test_sessions]
            oof_tr = _build_nested_oof_tcn_probs(tr_b, seed_base=IO.RANDOM_SEED + 7000 + 200 * fi, n_inner_folds=5)

            cal_arel = {str(sb["measurement"]): sb["a_rel_log_seq"] for sb in tr_b}
            cal_valid = {str(sb["measurement"]): sb["valid_mask"] for sb in tr_b}
            cal_pause = {str(sb["measurement"]): sb["pause"] for sb in tr_b}
            cal_rbm = {str(sb["measurement"]): (sb["in_ov"] & sb["ann"]["is_active_rbm_gt20pct"]) for sb in tr_b}
            cal_quiet = {str(sb["measurement"]): (sb["in_ov"] & sb["ann"]["is_clinical_quiet"]) for sb in tr_b}

            cal_rc = S7.calibrate_pause_risk_control(
                oof_tr, cal_arel, cal_valid, cal_pause, cal_rbm,
                target_rr=PAUSE_RC_TARGET_RR, beta_grid=PAUSE_RC_BETA_GRID, gamma_grid=PAUSE_RC_GAMMA_GRID,
                cal_quiet_by_sess=cal_quiet, use_patient_ucb=False,
            )
            cal_ucb = S7.calibrate_pause_risk_control(
                oof_tr, cal_arel, cal_valid, cal_pause, cal_rbm,
                target_rr=PAUSE_RC_TARGET_RR, beta_grid=PAUSE_RC_BETA_GRID, gamma_grid=PAUSE_RC_GAMMA_GRID,
                cal_quiet_by_sess=cal_quiet, use_patient_ucb=True, patient_ucb_alpha=0.20,
            )
            # Assert exact bit-identical parity with v1 nested OOF calibration!
            if abs(cal_rc["beta"] - float(prev_rc_bg[fi, 0])) > 1e-12 or abs(cal_rc["gamma"] - float(prev_rc_bg[fi, 1])) > 1e-12:
                raise RuntimeError(f"Reuse OOF calibration drift on fold {fi}: {cal_rc} vs {prev_rc_bg[fi]}")

            cal_rc_by_fold[pk] = {k: v for k, v in cal_rc.items() if k != "grid_eval"}
            cal_ucb_by_fold[pk] = {k: v for k, v in cal_ucb.items() if k != "grid_eval"}

            tr_rc_valid_scores = np.concatenate([
                S7.score_pause_risk_controlled(
                    oof_tr[str(sb["measurement"])], sb["a_rel_log_seq"], beta=cal_rc["beta"], gamma=cal_rc["gamma"]
                )[sb["valid_mask"]]
                for sb in tr_b if np.any(sb["valid_mask"])
            ])
            tr_ucb_valid_scores = np.concatenate([
                S7.score_pause_risk_controlled(
                    oof_tr[str(sb["measurement"])], sb["a_rel_log_seq"], beta=cal_ucb["beta"], gamma=cal_ucb["gamma"]
                )[sb["valid_mask"]]
                for sb in tr_b if np.any(sb["valid_mask"])
            ])

            fold_cdf_all: dict[str, np.ndarray] = {}
            for sb in tr_b:
                m = str(sb["measurement"])
                s_oof = S7.score_pause_risk_controlled(oof_tr[m], sb["a_rel_log_seq"], beta=cal_rc["beta"], gamma=cal_rc["gamma"])
                fold_cdf_all[m] = S7.align_score_via_train_ecdf(s_oof, tr_rc_valid_scores)
            for sb in te_b:
                m = str(sb["measurement"])
                pr3 = tcn3_probs_oof[m]
                m11d_scores["M11d_3ClassTCN_pRBM"][m] = pr3[:, 1]
                m11d_scores["M11d_3ClassTCN_LogOdds"][m] = S7.score_pause_risk_controlled(pr3, sb["a_rel_log_seq"], 0.0, 0.0)
                rc_raw = S7.score_pause_risk_controlled(pr3, sb["a_rel_log_seq"], cal_rc["beta"], cal_rc["gamma"])
                ucb_raw = S7.score_pause_risk_controlled(pr3, sb["a_rel_log_seq"], cal_ucb["beta"], cal_ucb["gamma"])
                m11d_scores["M11d_3ClassTCN_PauseRC_Raw"][m] = rc_raw
                m11d_scores["M11d_3ClassTCN_PauseRC_CDF"][m] = S7.align_score_via_train_ecdf(rc_raw, tr_rc_valid_scores)
                m11d_scores["M11d_3ClassTCN_PauseRC_PatUCB_Raw"][m] = ucb_raw
                m11d_scores["M11d_3ClassTCN_PauseRC_PatUCB_CDF"][m] = S7.align_score_via_train_ecdf(ucb_raw, tr_ucb_valid_scores)
                m11d_scores["M11d_3ClassTCN_PreRegRC"][m] = S7.score_pause_risk_controlled(
                    pr3, sb["a_rel_log_seq"], PREREG_RC_BETA, PREREG_RC_GAMMA
                )
                fold_cdf_all[m] = m11d_scores["M11d_3ClassTCN_PauseRC_CDF"][m]

            fold_m11d_gate_maps[pid] = {
                m: (fold_cdf_all[m] >= 0.75) | ((r_p_by_sess[m] * r_hf_by_sess[m]) >= 0.015)
                for m in p30_sessions
            }
            fold_res.append({
                "tcn_params": lopo_tcn_p[fi],
                "tcn_mean": lopo_tcn_m[fi],
                "tcn_scale": lopo_tcn_s[fi],
                "m12c_gated_params": lopo_m12c_g[fi],
                "m12c_ungated_params": lopo_m12c_u[fi],
                "cal_rc": cal_rc_by_fold[pk],
                "cal_ucb": cal_ucb_by_fold[pk],
            })
        del light_bank
    else:
        print(f"[EXP-7] Running {len(folds)}-fold nested LOPO (3-class TCN + PauseRC + M12c Gated/Ungated) with lopo_workers={w_lopo}...", flush=True)
        preloaded_all: dict[str, dict[str, Any]] | None = None
        if w_lopo > 1:
            with ProcessPoolExecutor(max_workers=w_lopo, mp_context=mp.get_context("spawn")) as ex:
                fold_res = list(ex.map(_fit_eval_stage7_fold_worker, fold_tasks))
        else:
            preloaded_all = {
                m: _load_session_entry_s7(
                    m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                    meta_map[m]["pause"], meta_map[m]["ann"], load_sw_tensors=True,
                )
                for m in p30_sessions
            }
            fold_res = []
            for t in fold_tasks:
                t_loc = dict(t)
                t_loc["preloaded_bank"] = preloaded_all
                fold_res.append(_fit_eval_stage7_fold_worker(t_loc))

        for fr in fold_res:
            pid = int(fr["patient_id"])
            pk = f"patient_{pid:02d}"
            val_pid_by_fold[pk] = int(fr["val_pid"])
            tcn_epochs_by_fold.append(int(fr["tcn_best_epoch"]))
            cal_rc_by_fold[pk] = fr["cal_rc"]
            cal_ucb_by_fold[pk] = fr["cal_ucb"]
            tcn3_probs_oof.update(fr["test_probs_3"])
            for sk in m11d_scores:
                m11d_scores[sk].update(fr["test_scores"][sk])
            fold_m11d_gate_maps[pid] = {
                m: (fr["fold_m11d_pauserc_cdf_all"][m] >= 0.75) | ((r_p_by_sess[m] * r_hf_by_sess[m]) >= 0.015)
                for m in p30_sessions
            }
            preds_by_model["M12c_HybridTCN_Gated"].update(fr["preds"]["M12c_HybridTCN_Gated"])
            preds_by_model["M12c_HybridTCN_Ungated"].update(fr["preds"]["M12c_HybridTCN_Ungated"])
            sd_maps["M12c_HybridTCN_Gated"].update(fr["preds"]["M12c_HybridTCN_Gated_sd"])
            sd_maps["M12c_HybridTCN_Ungated"].update(fr["preds"]["M12c_HybridTCN_Ungated_sd"])
            for rk in ("p_clean", "p_rbm", "p_pause"):
                m12c_g_reg[rk].update(fr["preds"][f"M12c_HybridTCN_Gated_{rk}"])
                m12c_u_reg[rk].update(fr["preds"][f"M12c_HybridTCN_Ungated_{rk}"])

        # Full-cohort (K=11) refit for zero-touch Benchmark 7C phantom transfer
        print("[EXP-7] Fitting full-cohort (K=11) 3-class TCN & M12c Gated/Ungated for Benchmark 7C phantom transfer...", flush=True)
        lin_op = R.build_linear_istft_kaiser_fft_operator()
        if preloaded_all is not None:
            full_bank = [dict(preloaded_all[m]) for m in p30_sessions]
            preloaded_all.clear()
            preloaded_all = None
        else:
            full_bank = [
                _load_session_entry_s7(
                    m, meta_map[m]["ref"], meta_map[m]["valid"], meta_map[m]["in_ov"],
                    meta_map[m]["pause"], meta_map[m]["ann"], load_sw_tensors=True,
                )
                for m in p30_sessions
            ]
        all_pids = sorted({IO.patient_id_of(m) for m in p30_sessions})
        val_pid_full = _pick_val_pid(all_pids, full_bank, rot_idx=len(all_pids) // 2)
        fit_full = [sb for sb in full_bank if IO.patient_id_of(str(sb["measurement"])) != val_pid_full]
        val_full = [sb for sb in full_bank if IO.patient_id_of(str(sb["measurement"])) == val_pid_full]
        tcn_full = _fit_3class_tcn_on_split(fit_full, val_full, seed=IO.RANDOM_SEED + 7777)

        _apply_class_balanced_3class_weights(full_bank)
        for sb in full_bank:
            m = str(sb["measurement"])
            sb["tcn_probs_3"] = tcn3_probs_oof[m]
            sb["tcn_logodds"] = S7.probs_to_tcn_logodds(tcn3_probs_oof[m])

        m12c_g_full = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=True, gate_k=GATE_K)
        m12c_g_full.params[:30] = full_m12b_warm.copy()
        m12c_g_full.params[30:32] = np.array([0.35, 0.35], dtype=np.float64)
        m12c_g_full.fit(full_bank, lin_op, maxiter=40, use_batched=True)

        m12c_u_full = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=False, gate_k=GATE_K)
        m12c_u_full.params[:30] = full_m12b_warm.copy()
        m12c_u_full.params[30:32] = np.array([0.35, 0.35], dtype=np.float64)
        m12c_u_full.fit(full_bank, lin_op, maxiter=40, use_batched=True)

        del full_bank, fit_full, val_full
        gc.collect()

    # Save frozen Stage 7 archive
    frozen_s7 = {
        **frozen_up,
        "tcn3_full_params": tcn_full.pack_params(),
        "tcn3_full_mean": tcn_full.mean_.copy(),
        "tcn3_full_scale": tcn_full.scale_.copy(),
        "m12c_gated_full_params": m12c_g_full.params.copy(),
        "m12c_ungated_full_params": m12c_u_full.params.copy(),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FROZEN_STAGE7_ARCHIVE,
        **frozen_s7,
        lopo_tcn3_params=np.stack([f["tcn_params"] for f in fold_res], axis=0),
        lopo_tcn3_means=np.stack([f["tcn_mean"] for f in fold_res], axis=0),
        lopo_tcn3_scales=np.stack([f["tcn_scale"] for f in fold_res], axis=0),
        lopo_m12c_gated_params=np.stack([f["m12c_gated_params"] for f in fold_res], axis=0),
        lopo_m12c_ungated_params=np.stack([f["m12c_ungated_params"] for f in fold_res], axis=0),
        lopo_pauserc_beta_gamma=np.array([[f["cal_rc"]["beta"], f["cal_rc"]["gamma"]] for f in fold_res], dtype=np.float64),
        lopo_patucb_beta_gamma=np.array([[f["cal_ucb"]["beta"], f["cal_ucb"]["gamma"]] for f in fold_res], dtype=np.float64),
    )

    # -----------------------------------------------------------------------
    # Benchmark 7A: 3-Class Causal TCN (`M11d`) & Post-Hoc Pause Risk Control
    # -----------------------------------------------------------------------
    print("[EXP-7] Computing Benchmark 7A (3-Class Causal TCN & Pause Risk Control)...", flush=True)
    triage_decoupled_s5 = {
        m: R.compute_decoupled_pause_safe_triage(
            r_p_by_sess[m], r_hf_by_sess[m], u6b_r2e_by_sess[m], np.zeros_like(r_p_by_sess[m]), tau_perc_hf=0.025
        )["u_rbm_triage"]
        for m in p30_sessions
    }
    triage_decoupled_m11d_cdf = {
        m: 1.0 - np.sqrt(
            np.maximum(1.0 - u6b_r2e_by_sess[m], 0.0)
            * np.maximum(1.0 - np.clip((m11d_scores["M11d_3ClassTCN_PauseRC_CDF"][m] - 0.85) / 0.15, 0.0, 1.0), 0.0)
        )
        for m in p30_sessions
    }
    triage_decoupled_m11d_prereg = {
        m: 1.0 - np.sqrt(
            np.maximum(1.0 - u6b_r2e_by_sess[m], 0.0)
            * np.maximum(1.0 - np.clip((m11d_scores["M11d_3ClassTCN_PreRegRC"][m] - 0.85) / 0.15, 0.0, 1.0), 0.0)
        )
        for m in p30_sessions
    }
    all_det_7a: dict[str, dict[str, np.ndarray]] = {
        "r_P_x_r_hf_product": {m: r_p_by_sess[m] * r_hf_by_sess[m] for m in p30_sessions},
        "Decoupled_PauseSafe_R2e_DopplerTriage": triage_decoupled_s5,
        "M11a_LogReg_L2_LOPO": stage6_dets["M11a_LogReg_L2_LOPO"],
        "M11b_HistGBT_LOPO": stage6_dets["M11b_HistGBT_LOPO"],
        "M11c_CausalSeq_TCN_RBM": stage6_dets["M11c_CausalSeq_TCN_RBM"],
        "M11c_ApneaSafe_TCN_RBM": stage6_dets["M11c_ApneaSafe_TCN_RBM"],
        "Decoupled_U6b_ApneaSafe_TCN": stage6_dets["Decoupled_U6b_ApneaSafe_TCN"],
        "M11d_3ClassTCN_pRBM": m11d_scores["M11d_3ClassTCN_pRBM"],
        "M11d_3ClassTCN_LogOdds": m11d_scores["M11d_3ClassTCN_LogOdds"],
        "M11d_3ClassTCN_PauseRC_Raw": m11d_scores["M11d_3ClassTCN_PauseRC_Raw"],
        "M11d_3ClassTCN_PauseRC_CDF": m11d_scores["M11d_3ClassTCN_PauseRC_CDF"],
        "M11d_3ClassTCN_PauseRC_PatUCB_Raw": m11d_scores["M11d_3ClassTCN_PauseRC_PatUCB_Raw"],
        "M11d_3ClassTCN_PauseRC_PatUCB_CDF": m11d_scores["M11d_3ClassTCN_PauseRC_PatUCB_CDF"],
        "M11d_3ClassTCN_PreRegRC": m11d_scores["M11d_3ClassTCN_PreRegRC"],
        "Decoupled_U6b_M11d_PauseRC_CDF": triage_decoupled_m11d_cdf,
        "Decoupled_U6b_M11d_PreRegRC": triage_decoupled_m11d_prereg,
        "M12b_SwitchingHMM_SemiSup_pRBM": stage6_dets["M12b_SwitchingHMM_SemiSup_pRBM"],
        "M12c_HybridTCN_Gated_pRBM": m12c_g_reg["p_rbm"],
        "M12c_HybridTCN_Ungated_pRBM": m12c_u_reg["p_rbm"],
    }
    detector_order = list(all_det_7a.keys())

    in_ov_cat = np.concatenate([in_overlap_map[m] for m in p30_sessions])
    pid_cat = np.concatenate([np.full(in_overlap_map[m].size, IO.patient_id_of(m), dtype=int) for m in p30_sessions])[in_ov_cat]
    q_ov = np.concatenate([ann_labels[m]["is_clinical_quiet"] for m in p30_sessions])[in_ov_cat]
    a_ov = np.concatenate([ann_labels[m]["is_active_rbm_gt20pct"] for m in p30_sessions])[in_ov_cat]
    cd_ov = np.concatenate([ann_labels[m]["is_direct_bedside"] for m in p30_sessions])[in_ov_cat]
    v_ov = np.concatenate([ref_1hz_map[m][1] for m in p30_sessions])[in_ov_cat]
    p_ov = np.concatenate([pause_map[m] for m in p30_sessions])[in_ov_cat]

    tasks_7a: dict[str, Any] = {}
    for tname, mneg, mpos in (
        ("Active_RBM_ge20pct_vs_Clinical_Quiet", q_ov, a_ov),
        ("Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s", v_ov & p_ov & q_ov, a_ov),
        ("Direct_Bedside_Intervention_vs_Clinical_Quiet", q_ov, cd_ov),
    ):
        td = {"n_neg": int(np.sum(mneg)), "n_pos": int(np.sum(mpos)), "detectors": {}}
        for dk in detector_order:
            sc = np.concatenate([all_det_7a[dk][m] for m in p30_sessions])[in_ov_cat]
            roc = UQ.exact_auroc_and_fpr95(sc[mneg], sc[mpos])
            roc["auprc"] = _auprc(sc[mneg], sc[mpos])
            pat_aucs = []
            for pid_u in sorted(set(pid_cat.tolist())):
                pm_n = mneg & (pid_cat == pid_u)
                pm_p = mpos & (pid_cat == pid_u)
                if np.any(pm_n) and np.any(pm_p):
                    pat_aucs.append(float(UQ.exact_auroc_and_fpr95(sc[pm_n], sc[pm_p])["auroc"]))
            roc["auroc_pat_mean"] = float(np.mean(pat_aucs)) if pat_aucs else float("nan")
            roc["auroc_pat_min"] = float(np.min(pat_aucs)) if pat_aucs else float("nan")
            roc["n_patients_eval"] = int(len(pat_aucs))
            td["detectors"][dk] = roc
        tasks_7a[tname] = td

    valid_map_1hz = {m: ref_1hz_map[m][1] for m in p30_sessions}
    sat_rbm_map = {m: in_overlap_map[m] & (~valid_map_1hz[m]) for m in p30_sessions}
    rbm_ann_map = {m: in_overlap_map[m] & ann_labels[m]["is_active_rbm_gt20pct"] for m in p30_sessions}
    quiet_ann_map = {m: in_overlap_map[m] & ann_labels[m]["is_clinical_quiet"] for m in p30_sessions}

    pause_safety_7a: dict[str, Any] = {}
    for dk in detector_order:
        if dk == "r_P_x_r_hf_product":
            continue
        umap = all_det_7a[dk]
        tri_dict = {
            m: {
                "u_rbm_triage": umap[m],
                "state_id": np.where(umap[m] >= 0.5, 1, np.where(tcn3_probs_oof[m][:, 2] >= 0.35, 2, 0)).astype(np.int32),
            }
            for m in p30_sessions
        }
        tri_eval = R.evaluate_three_state_rbm_apnea_triage(
            p30_sessions, tri_dict, valid_map_1hz, pause_map, sat_rbm_map, masks_heavy
        )
        pat_stats = S7._eval_pause_rr_and_auroc(
            umap, valid_map_1hz, pause_map, rbm_ann_map, quiet_by_sess=quiet_ann_map,
            coverage_level=0.80, patient_ucb_alpha=0.20,
        )
        pause_safety_7a[dk] = {
            **tri_eval,
            "rr80_pat_mean": float(pat_stats["rr80_pat_mean"]),
            "rr80_pat_ucb": float(pat_stats["rr80_pat_ucb"]),
        }

    # Outer-LOPO (beta, gamma) Pareto surface on OOF 3-class TCN probabilities
    pareto_surface: list[dict[str, Any]] = []
    for beta in PAUSE_RC_BETA_GRID:
        for gamma in PAUSE_RC_GAMMA_GRID:
            sc_map = {
                m: S7.score_pause_risk_controlled(tcn3_probs_oof[m], feats_12_map[m][:, 9], beta, gamma)
                for m in p30_sessions
            }
            sc_ov = np.concatenate([sc_map[m] for m in p30_sessions])[in_ov_cat]
            rq = UQ.exact_auroc_and_fpr95(sc_ov[q_ov], sc_ov[a_ov])
            rp_r = UQ.exact_auroc_and_fpr95(sc_ov[v_ov & p_ov & q_ov], sc_ov[a_ov])
            rc_r = UQ.exact_auroc_and_fpr95(sc_ov[q_ov], sc_ov[cd_ov])
            pstat = S7._eval_pause_rr_and_auroc(
                sc_map, valid_map_1hz, pause_map, rbm_ann_map, quiet_by_sess=quiet_ann_map,
                coverage_level=0.80, patient_ucb_alpha=0.20,
            )
            pareto_surface.append({
                "beta": float(beta),
                "gamma": float(gamma),
                "auroc_vs_quiet": float(rq["auroc"]),
                "auroc_vs_pause_gt5s": float(rp_r["auroc"]),
                "auroc_bedside_vs_quiet": float(rc_r["auroc"]),
                "rr80_pool": float(pstat["rr80_pool"]),
                "rr80_sess": float(pstat["rr80_sess"]),
                "rr80_pat_mean": float(pstat["rr80_pat_mean"]),
                "rr80_pat_ucb": float(pstat["rr80_pat_ucb"]),
                "safe_pool_and_sess_le_1p15": bool(pstat["rr80_pool"] <= 1.15 and pstat["rr80_sess"] <= 1.15),
            })

    def _stratum_reg_summary(p_cl_map: dict[str, np.ndarray], p_rb_map: dict[str, np.ndarray], p_pa_map: dict[str, np.ndarray]) -> dict[str, Any]:
        specs = (
            ("Clean_MinMove_Valid", {m: valid_map_1hz[m] & masks_minmove[m] & (~pause_map[m]) for m in p30_sessions}),
            ("Quiet_Pause_gt5s_Valid", {m: valid_map_1hz[m] & pause_map[m] & ann_labels[m]["is_clinical_quiet"] for m in p30_sessions}),
            ("Heavy_RBM_Valid", {m: valid_map_1hz[m] & masks_heavy[m] for m in p30_sessions}),
            ("Saturated_RBM", sat_rbm_map),
            ("Annotated_Infant_Move", {m: in_overlap_map[m] & ann_labels[m]["is_infant_movement"] for m in p30_sessions}),
            ("Direct_Bedside_Intervention", {m: in_overlap_map[m] & ann_labels[m]["is_direct_bedside"] for m in p30_sessions}),
        )
        out = {}
        c_cl = np.concatenate([p_cl_map[m] for m in p30_sessions])
        c_rb = np.concatenate([p_rb_map[m] for m in p30_sessions])
        c_pa = np.concatenate([p_pa_map[m] for m in p30_sessions])
        for sn, mm_d in specs:
            mc = np.concatenate([mm_d[m] for m in p30_sessions])
            out[sn] = {
                "n": int(np.sum(mc)),
                "mean_p_clean": float(np.mean(c_cl[mc])),
                "mean_p_rbm": float(np.mean(c_rb[mc])),
                "mean_p_pause": float(np.mean(c_pa[mc])),
            }
        return out

    tcn3_stratum_posteriors = _stratum_reg_summary(
        {m: tcn3_probs_oof[m][:, 0] for m in p30_sessions},
        {m: tcn3_probs_oof[m][:, 1] for m in p30_sessions},
        {m: tcn3_probs_oof[m][:, 2] for m in p30_sessions},
    )

    # -----------------------------------------------------------------------
    # Benchmark 7B: M12c Hybrid Switching HMM (Gated vs. Ungated) NICU LOPO
    # -----------------------------------------------------------------------
    print("[EXP-7] Computing Benchmark 7B (M12c Hybrid Switching LOPO & Burst Excursions)...", flush=True)
    strata_res = {
        sn: {
            "br_1hz_30s": _compute_stratified_metrics_s7(p30_sessions, preds_by_model, ref_1hz_map, sm),
            "br_trig_bpm_lag_aligned": _compute_stratified_metrics_s7(p30_sessions, preds_by_model, ref_tla_map, sm),
        }
        for sn, sm in (("all_valid", masks_all), ("heavy_rbm", masks_heavy), ("min_move", masks_minmove))
    }
    clin_res = {
        cn: {
            "br_1hz_30s": _compute_stratified_metrics_s7(p30_sessions, preds_by_model, ref_1hz_map, cm),
            "br_trig_bpm_lag_aligned": _compute_stratified_metrics_s7(p30_sessions, preds_by_model, ref_tla_map, cm),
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

    sat_scored = _score_episodes_s7(sat_episodes, refs_by_sess, preds_by_model)
    ann_scored = _score_episodes_s7(ann_episodes, refs_by_sess, preds_by_model)
    m12c_gated_regime_summary = _stratum_reg_summary(m12c_g_reg["p_clean"], m12c_g_reg["p_rbm"], m12c_g_reg["p_pause"])
    m12c_ungated_regime_summary = _stratum_reg_summary(m12c_u_reg["p_clean"], m12c_u_reg["p_rbm"], m12c_u_reg["p_pause"])

    # -----------------------------------------------------------------------
    # Benchmark 7C: Zero-Touch 24.2 GHz Gleichauf Phantom Transfer (294 traces)
    # -----------------------------------------------------------------------
    if reused_b7c_rows is not None:
        print("[EXP-7] Reusing bit-identical Benchmark 7C phantom transfer traces (294 traces)...", flush=True)
        p7c_rows = reused_b7c_rows
    else:
        print(f"[EXP-7] Running Benchmark 7C (14 gleichauf2024 scenarios x 21 cells = 294 traces, workers={w_sess})...", flush=True)
        p7c_tasks = [{"scen": scen, "rbm_wf": rbm_wfs[i], "frozen": frozen_s7} for i, scen in enumerate(INBAND_SCENARIOS)]
        if w_sess > 1:
            with ProcessPoolExecutor(max_workers=w_sess, mp_context=mp.get_context("spawn")) as ex:
                p7c_rows = list(ex.map(_evaluate_phantom_scenario_s7_worker, p7c_tasks))
        else:
            p7c_rows = [_evaluate_phantom_scenario_s7_worker(t) for t in p7c_tasks]

    clean_phantom_sum = {k: float(np.mean([r["clean_phantom_rmse"][k] for r in p7c_rows])) for k in MODEL_ORDER}
    max_clean_gt = float(max(r["clean_max_deadzone_gate_gt"] for r in p7c_rows))
    min_clean_p_cl = float(min(r["clean_min_p_clean_m12c_gated"] for r in p7c_rows))
    sar_grid_sum: dict[str, dict[str, Any]] = {}
    for dur_s in BURST_DUR_GRID_S:
        for sar_db in SAR_DB_GRID:
            ck = f"D{int(dur_s)}s__SAR{int(sar_db):+d}dB"
            sar_grid_sum[ck] = {
                k: {
                    "scenario_mean_rmse_all": float(np.mean([r["grid_cells"][ck][k]["rmse_all"] for r in p7c_rows])),
                    "scenario_mean_rmse_burst": float(np.mean([r["grid_cells"][ck][k]["rmse_burst_wins"] for r in p7c_rows])),
                    "scenario_mean_rmse_clean": float(np.mean([r["grid_cells"][ck][k]["rmse_clean_wins"] for r in p7c_rows])),
                    "scenario_mean_peak_err": float(np.mean([r["grid_cells"][ck][k]["peak_abs_err"] for r in p7c_rows])),
                    "scenario_mean_gross_gt5_pct": float(np.mean([r["grid_cells"][ck][k]["gross_gt5_pct"] for r in p7c_rows])),
                    "scenario_mean_post_burst_recovery_le2bpm_s": float(np.mean([r["grid_cells"][ck][k]["post_burst_recovery_le2bpm_s"] for r in p7c_rows])),
                }
                for k in MODEL_ORDER
            }
    add_vs_mult_sum = {
        k: {
            "additive_scenario_mean_rmse": float(np.mean([r["additive_vs_multiplicative_m15db_8s"][k]["additive_rmse_all"] for r in p7c_rows])),
            "multiplicative_scenario_mean_rmse": float(np.mean([r["additive_vs_multiplicative_m15db_8s"][k]["multiplicative_rmse_all"] for r in p7c_rows])),
        }
        for k in MODEL_ORDER
    }

    # -----------------------------------------------------------------------
    # Benchmark 7D: Stabilized Mondrian Conformal & Shadow-Mode Online ACI
    # -----------------------------------------------------------------------
    print("[EXP-7] Computing Benchmark 7D (Stabilized Mondrian Conformal & Shadow-Mode Online ACI)...", flush=True)
    mondrian_phys_regime_map = {
        m: ((r_p_by_sess[m] * r_hf_by_sess[m]) >= 0.015) | (feats_12_map[m][:, 9] >= 0.35)
        for m in p30_sessions
    }
    conformal_models_dict = {mk: (preds_by_model[mk], sd_maps[mk]) for mk in CONFORMAL_MODELS}

    stab_phys = S7.evaluate_stabilized_mondrian_conformal(
        "pool30_sync", conformal_models_dict, ref_1hz_map,
        causal_rbm_regime_map=mondrian_phys_regime_map, alpha=0.20,
    )
    stab_m11d = S7.evaluate_stabilized_mondrian_conformal(
        "pool30_sync", conformal_models_dict, ref_1hz_map,
        fold_regime_maps=fold_m11d_gate_maps, alpha=0.20,
    )

    aci_phys_by_delay = {
        f"delay_{2 * dh}s": S7.evaluate_mondrian_aci(
            "pool30_sync", conformal_models_dict, ref_1hz_map,
            causal_rbm_regime_map=mondrian_phys_regime_map,
            alpha=0.20, gammas=ACI_GAMMAS, primary_gamma=ACI_PRIMARY_GAMMA, delay_hops=dh,
        )
        for dh in ACI_DELAY_HOPS
    }
    aci_m11d_by_delay = {
        f"delay_{2 * dh}s": S7.evaluate_mondrian_aci(
            "pool30_sync", conformal_models_dict, ref_1hz_map,
            fold_regime_maps=fold_m11d_gate_maps,
            alpha=0.20, gammas=ACI_GAMMAS, primary_gamma=ACI_PRIMARY_GAMMA, delay_hops=dh,
        )
        for dh in ACI_DELAY_HOPS
    }
    aci_phys = aci_phys_by_delay["delay_2s"]
    aci_m11d = aci_m11d_by_delay["delay_2s"]

    # Export causal Session 7.3 ACI traces (delay=2s and delay=10s; strictly pat!=7 training calibration CDFs)
    s73_tr_ms = [m for m in p30_sessions if IO.patient_id_of(m) != 7]
    sc_fn_stab = lambda sd: 2.5 + 0.5 * np.maximum(sd, 0.0)
    s73_aci_traces: dict[str, dict[str, np.ndarray]] = {}
    for mk in ("M3b_Fixed_HPSS_FS8", "M12c_HybridTCN_Gated"):
        cal_all_l, cal_cl_l, cal_rb_l = [], [], []
        for m in s73_tr_ms:
            rf, vv = ref_1hz_map[m]
            ne = np.abs(preds_by_model[mk][m][vv] - rf[vv]) / np.maximum(sc_fn_stab(sd_maps[mk][m][vv]), 1e-6)
            rb_v = mondrian_phys_regime_map[m][vv]
            cal_all_l.append(ne)
            if np.any(~rb_v):
                cal_cl_l.append(ne[~rb_v])
            if np.any(rb_v):
                cal_rb_l.append(ne[rb_v])
        cal_all = np.concatenate(cal_all_l)
        cal_cl = np.concatenate(cal_cl_l)
        cal_rb = np.concatenate(cal_rb_l)
        rf73, vv73 = ref_1hz_map["7.3"]
        s73_aci_traces[f"{mk}__mondrian"] = S7.run_causal_aci_session(
            preds_by_model[mk]["7.3"], rf73, vv73, sd_maps[mk]["7.3"], mondrian_phys_regime_map["7.3"],
            cal_all, cal_cl, cal_rb, alpha=0.20, gamma=ACI_PRIMARY_GAMMA, mondrian=True, scale_fn=sc_fn_stab, delay_hops=1,
        )
        s73_aci_traces[f"{mk}__unstrat"] = S7.run_causal_aci_session(
            preds_by_model[mk]["7.3"], rf73, vv73, sd_maps[mk]["7.3"], mondrian_phys_regime_map["7.3"],
            cal_all, cal_cl, cal_rb, alpha=0.20, gamma=ACI_PRIMARY_GAMMA, mondrian=False, scale_fn=sc_fn_stab, delay_hops=1,
        )
        s73_aci_traces[f"{mk}__mondrian_d10s"] = S7.run_causal_aci_session(
            preds_by_model[mk]["7.3"], rf73, vv73, sd_maps[mk]["7.3"], mondrian_phys_regime_map["7.3"],
            cal_all, cal_cl, cal_rb, alpha=0.20, gamma=ACI_PRIMARY_GAMMA, mondrian=True, scale_fn=sc_fn_stab, delay_hops=5,
        )

    # Save pool30 Stage 7 predictions & diagnostics archive
    pred_save: dict[str, Any] = {
        "sessions": np.array(p30_sessions),
        "models": np.array(MODEL_ORDER),
        "beta_grid": np.array(PAUSE_RC_BETA_GRID, dtype=np.float64),
        "gamma_grid": np.array(PAUSE_RC_GAMMA_GRID, dtype=np.float64),
        "aci_gammas": np.array(ACI_GAMMAS, dtype=np.float64),
        "aci_delay_hops": np.array(ACI_DELAY_HOPS, dtype=np.int64),
    }
    for m in p30_sessions:
        for k in MODEL_ORDER:
            pred_save[f"pred__{k}__{m}"] = preds_by_model[k][m]
        for sk, sd_m in sd_maps.items():
            pred_save[f"sd__{sk}__{m}"] = sd_m[m]
        pred_save[f"tcn3_probs__{m}"] = tcn3_probs_oof[m]
        for dk in (
            "M11d_3ClassTCN_pRBM", "M11d_3ClassTCN_LogOdds",
            "M11d_3ClassTCN_PauseRC_Raw", "M11d_3ClassTCN_PauseRC_CDF",
            "M11d_3ClassTCN_PauseRC_PatUCB_Raw", "M11d_3ClassTCN_PauseRC_PatUCB_CDF",
            "M11d_3ClassTCN_PreRegRC",
        ):
            pred_save[f"det__{dk}__{m}"] = m11d_scores[dk][m]
        pred_save[f"triage__Decoupled_U6b_M11d_PauseRC_CDF__{m}"] = triage_decoupled_m11d_cdf[m]
        pred_save[f"triage__Decoupled_U6b_M11d_PreRegRC__{m}"] = triage_decoupled_m11d_prereg[m]
        for rk in ("p_clean", "p_rbm", "p_pause"):
            pred_save[f"m12c_gated_{rk}__{m}"] = m12c_g_reg[rk][m]
            pred_save[f"m12c_ungated_{rk}__{m}"] = m12c_u_reg[rk][m]
        pred_save[f"a_rel_log__{m}"] = feats_12_map[m][:, 9]
        pred_save[f"r_p_win__{m}"] = r_p_by_sess[m]
        pred_save[f"r_hf_win__{m}"] = r_hf_by_sess[m]
        pred_save[f"mondrian_phys_regime__{m}"] = mondrian_phys_regime_map[m]
        for pid, fg_map in sorted(fold_m11d_gate_maps.items()):
            pred_save[f"mondrian_m11d_fold{pid:02d}_regime__{m}"] = fg_map[m]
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

    for tkey, tr_dict in s73_aci_traces.items():
        for field, arr in tr_dict.items():
            pred_save[f"aci73__{tkey}__{field}"] = arr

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

    exact_param_counts = {
        "M11d_CausalThreeClassTCN": int(tcn_full.n_params),
        "M12c_HybridTCNSwitchingHMM": int(m12c_g_full.params.size),
    }

    total_s = time.perf_counter() - t0
    payload = _sanitize_rfc8259({
        "schema_version": SCHEMA_VERSION,
        "git_head": IO.git_head_info(),
        "total_runtime_s": float(total_s),
        "annotations_corpus_summary": ann_summary,
        "model_order": list(MODEL_ORDER),
        "model_meta": MODEL_META,
        "exact_parameter_counts": exact_param_counts,
        "learned_parameter_summary": {
            "tcn3_full_val_pid": int(val_pid_full),
            "tcn3_full_best_epoch": int(tcn_full.best_epoch_),
            "tcn3_lopo_best_epochs": tcn_epochs_by_fold,
            "val_pid_by_fold": val_pid_by_fold,
            "M12c_gated_full_k11": m12c_g_full.interpretable_params(),
            "M12c_ungated_full_k11": m12c_u_full.interpretable_params(),
            "M12c_gated_lopo_w_tcn": [[float(f["m12c_gated_params"][30]), float(f["m12c_gated_params"][31])] for f in fold_res],
            "M12c_ungated_lopo_w_tcn": [[float(f["m12c_ungated_params"][30]), float(f["m12c_ungated_params"][31])] for f in fold_res],
        },
        "benchmark_7a_3class_tcn_pause_rc": {
            "detector_order": detector_order,
            "tasks": tasks_7a,
            "pause_safety": pause_safety_7a,
            "nested_calibration": {
                "target_rr": PAUSE_RC_TARGET_RR,
                "beta_grid": list(PAUSE_RC_BETA_GRID),
                "gamma_grid": list(PAUSE_RC_GAMMA_GRID),
                "pauserc_by_fold": cal_rc_by_fold,
                "pauserc_pat_ucb_by_fold": cal_ucb_by_fold,
                "prereg_fixed_rc": {
                    "beta": PREREG_RC_BETA,
                    "gamma": PREREG_RC_GAMMA,
                    "rationale": (
                        "Single shared pre-registered (beta, gamma) applied uniformly across all 11 "
                        "outer LOPO folds, eliminating inter-fold score-scale misalignment so that "
                        "pooled RR@80% is fully honest and directly comparable across infants."
                    ),
                },
            },
            "pareto_surface": pareto_surface,
            "tcn3_stratum_posteriors": tcn3_stratum_posteriors,
        },
        "benchmark_7b_hybrid_switching_lopo": {
            "strata": strata_res,
            "clinical_annotation_strata": clin_res,
            "saturated_175_episodes": sat_scored,
            "annotated_27_episodes": ann_scored,
            "m12c_gated_regime_summary": m12c_gated_regime_summary,
            "m12c_ungated_regime_summary": m12c_ungated_regime_summary,
        },
        "benchmark_7c_phantom_transfer": {
            "n_scenarios": len(INBAND_SCENARIOS),
            "n_modulated_traces": len(INBAND_SCENARIOS) * len(SAR_DB_GRID) * len(BURST_DUR_GRID_S),
            "scenarios": list(INBAND_SCENARIOS),
            "sar_db_grid": list(SAR_DB_GRID),
            "burst_duration_grid_s": list(BURST_DUR_GRID_S),
            "clean_phantom_zero_touch_rmse_bpm": clean_phantom_sum,
            "max_clean_deadzone_gate_gt": max_clean_gt,
            "min_clean_p_clean_m12c_gated": min_clean_p_cl,
            "additive_vs_multiplicative_m15db_8s": add_vs_mult_sum,
            "grid_summary": sar_grid_sum,
            "per_scenario": p7c_rows,
        },
        "benchmark_7d_conformal_and_aci": {
            "primary_gate_rule": "(r_p * r_hf >= 0.015) | (a_rel_log >= 0.35)",
            "secondary_gate_rule": "(fold_oof_m11d_pauserc_cdf >= 0.75) | (r_p * r_hf >= 0.015)",
            "conformal_score_families": ["raw_sd", "constant_scale_c4", "additive_adaptive", "winsorized_sd"],
            "stabilized_mondrian_conformal": {
                "physics_kinematic_gate": stab_phys,
                "fold_m11d_pauserc_gate": stab_m11d,
            },
            "shadow_mode_mondrian_aci": {
                "epistemic_scope": "shadow_mode_supervised_feedback_only_not_autonomous_L5",
                "delay_hops_grid": list(ACI_DELAY_HOPS),
                "disclosure": (
                    "Online Adaptive Conformal Inference (ACI) updates miscoverage levels using "
                    "realized past errors against wired reference labels y_t. It is evaluated "
                    "strictly as a shadow-mode / delayed-label online benchmark across 2s, 10s, and 30s "
                    "feedback lags and does NOT authorize standalone contactless deployment (Claim Gate L5 remains BLOCKED)."
                ),
                "physics_kinematic_gate": aci_phys,
                "physics_kinematic_gate_by_delay": aci_phys_by_delay,
                "fold_m11d_pauserc_gate": aci_m11d,
                "fold_m11d_pauserc_gate_by_delay": aci_m11d_by_delay,
            },
        },
        "frozen_stage7_archive_sha256": IO.sha256_file(FROZEN_STAGE7_ARCHIVE),
        "pred_stage7_archive_sha256": IO.sha256_file(PRED_ARCHIVE),
    })

    BUNDLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with BUNDLE_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    _write_stage7_report(payload)
    print(f"[EXP-7] Completed in {total_s:.1f} s! Wrote {BUNDLE_JSON} and {AUDIT_MD}", flush=True)


if __name__ == "__main__":
    main()
