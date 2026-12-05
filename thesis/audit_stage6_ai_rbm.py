"""Zero-shared-code clean-room auditor for Stage 6 (`stage6-ai-rbm-v2`, Physics-Guided AI & Switching HMM).

Intentionally imports ZERO functions from ``thesis.exp6_stage6_ai_rbm``,
``thesis.io_utils``, or ``thesis.wp3_wp4_uncertainty_conformal``. Independently verifies 7 Gates:
  - Gate 1: Immutable SHA-256 locks (`154/154` v1 baseline, `49/49` gleichauf2024, `113/113`
            Stage 0-4 freeze manifest, `18/18` Stage 5v2 manifest, `frozen_stage4_models.npz`,
            `frozen_stage5_rbm_models.npz`, `frozen_stage6_ai_rbm_models.npz`), `seed_references.bib`
            at `71/71`, `manuscript/references.bib` DOI entries, and Stage 5v2 parity (`< 1e-10 bpm`).
  - Gate 2: Clean-room central finite-difference gradient checks (`M10` 2D-CNN with tanh bound + TV
            reg + standalone `phi_ch0` & anchored mode, `M11c` CausalRBMTCN at `lam_p in {0, 12}`,
            and `M12a/M12b` 30-param SwitchingRBMHMM `<= 1e-6` + batched-vs-seq parity `< 1e-12`).
  - Gate 3: Clean-room `O(2) x R_{>0}` invariance (`12`-feat kinematics `< 1e-11`, folded `M10` `< 1e-6`),
            Wiener HPSS init identity (`< 1e-12`), `0.0` sequence causality (`12`-feat, `TCN`, `M12`),
            and `M12` clean-breathing passivity (`p_clean > 0.90`).
  - Gate 4: Clean-room recomputation of Benchmark 6A (`All-Valid`, `Heavy-RBM`, `Min-Move`,
            `Clinical_Quiet`, `Infant_Movement`, `175` saturated bursts, `27` annotated episodes,
            and `paired_vs_M3_Fixed_HPSS_NLS` presence).
  - Gate 5: Clean-room recomputation of Benchmark 6B (AUROC/AUPRC across all 3 tasks including
            signed `a_rel_log`), `M11c_ApneaSafe` pause safety (`RR@80% <= 1.15x`), outer-LOPO
            Pareto curve parity, and non-collapsed `M12b` `Quiet-Pause` state verification.
  - Gate 6: Clean-room sentinel re-simulation of Benchmark 6C (`30BPM_normal`, `50BPM_normal`,
            `80BPM_deep` at clean & `D=16s, SAR=-10 dB` across `M10a..M12b` `< 1e-8 bpm` with
            recomputed CNN-masked `phi_anchor` for `+FS8`), zero clean-phantom tax on `M12` (`< 0.06 bpm`),
            and no `2f` harmonic explosion on `M10a` clean phantom (`< 1.0 bpm`).
  - Gate 7: Clean-room recomputation of Benchmark 6D (primary 0-parameter physics-kinematic Mondrian
            gate `C5` & `C5_prod` + secondary fold-consistent TCN gate, exact coverage & `[18, 90]`
            clipped/unclipped pooled & patient-macro width parity `< 1e-10` with `>= 3` stratum guard,
            `M3b` patient-macro `24.02 bpm` parity with Ch. 5, strict RFC-8259 JSON, `K=11, S=28`
            patient disjointness).

Execution:
  MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    /opt/homebrew/bin/python3.10 -m thesis.audit_stage6_ai_rbm
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sig
from scipy import stats

from paper_workspace.src import config as C
from paper_workspace.src.data_loader import load_radar
from paper_workspace.src.demod import csd
from paper_workspace.src.filtering import autocorr_coarse, bandpass
from paper_workspace.src.hpss import mitigate_hpss
from thesis import clinical_annotations as CA
from thesis import diff_hmm_and_foils as D
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import rbm_ai_models as AI

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "audit"
EXT_DIR = ROOT / "external_data" / "gleichauf2024"
EXT_MANIFEST = EXT_DIR / "extracted_manifest.json"
POSTFIX_MANIFEST = AUDIT_DIR / "postfix_manifest.sha256"
FREEZE_MANIFEST = AUDIT_DIR / "thesis_freeze_manifest.sha256"
STAGE5_MANIFEST = AUDIT_DIR / "stage5_rbm_manifest.sha256"
FROZEN_STAGE4_ARCH = ROOT / "thesis" / "outputs" / "stage3_uncertainty" / "frozen_stage4_models.npz"
FROZEN_STAGE5_ARCH = ROOT / "thesis" / "outputs" / "stage5_rbm" / "frozen_stage5_rbm_models.npz"
STAGE5_PRED_ARCH = ROOT / "thesis" / "outputs" / "stage5_rbm" / "pool30_stage5_predictions.npz"
EXPECTED_STAGE4_SHA = "ad33e2cc8091dc7e59dda840715be01e6e97b8d647e2f769ec8a17685ba4c682"
EXPECTED_STAGE5_SHA = "7653ee54eb64bdf909e68132cff8d35a2c9aad87bdab59234929d5ac5f8c0e8b"

FROZEN_STAGE6_ARCH = ROOT / "thesis" / "outputs" / "stage6_ai_rbm" / "frozen_stage6_ai_rbm_models.npz"
STAGE6_PRED_ARCH = ROOT / "thesis" / "outputs" / "stage6_ai_rbm" / "pool30_stage6_predictions.npz"
STAGE6_JSON = ROOT / "paper_orchestra_bundle" / "raw_materials" / "metrics_stage6_ai_rbm.json"

SEED_BIB = ROOT / "paper_orchestra_bundle" / "raw_materials" / "seed_references.bib"
MANUSCRIPT_BIB = ROOT / "manuscript" / "references.bib"

AUDIT_JSON = AUDIT_DIR / "stage6_godmode_audit.json"
AUDIT_MD = AUDIT_DIR / "stage6_godmode_audit.md"

GRID_1BPM = np.arange(18.0, 90.0 + 1e-9, 1.0, dtype=np.float64)
CLIP_LO_BPM = 18.0
CLIP_HI_BPM = 90.0
CH5_M3B_C5_UNSPLIT_MACRO_WIDTH_BPM = 24.015987


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_sha_manifest(path: Path) -> list[tuple[str, str]]:
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        dig, rel = s.split(None, 1)
        out.append((dig.strip(), rel.strip()))
    return out


def _clean_auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    s_neg = np.asarray(neg, dtype=np.float64).ravel()
    s_pos = np.asarray(pos, dtype=np.float64).ravel()
    s_neg = s_neg[np.isfinite(s_neg)]
    s_pos = s_pos[np.isfinite(s_pos)]
    scores = np.concatenate([s_neg, s_pos])
    ranks = stats.rankdata(scores, method="average")
    n0 = float(s_neg.size)
    n1 = float(s_pos.size)
    u1 = float(np.sum(ranks[s_neg.size :]) - n1 * (n1 + 1.0) / 2.0)
    return float(u1 / (n0 * n1))


def _clean_auprc(neg: np.ndarray, pos: np.ndarray) -> float:
    s_neg = np.asarray(neg, dtype=np.float64).ravel()
    s_pos = np.asarray(pos, dtype=np.float64).ravel()
    s_neg = s_neg[np.isfinite(s_neg)]
    s_pos = s_pos[np.isfinite(s_pos)]
    scores = np.concatenate([s_pos, s_neg])
    labels = np.concatenate([np.ones(s_pos.size), np.zeros(s_neg.size)])
    order = np.argsort(-scores, kind="mergesort")
    lbl = labels[order]
    tp = np.cumsum(lbl)
    prec = tp / np.arange(1, lbl.size + 1, dtype=np.float64)
    return float(np.sum(prec * lbl) / float(s_pos.size))


def _clean_order_stat(vals: np.ndarray, alpha_out: float) -> tuple[float, bool]:
    arr = np.asarray(vals, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return float("inf"), True
    k = int(np.ceil((n + 1) * (1.0 - float(alpha_out)) - 1e-12))
    if k > n:
        return float("inf"), True
    k = max(1, k)
    return float(np.sort(arr)[k - 1]), False


def gate1_immutability_and_parity(metrics: dict[str, Any]) -> dict[str, Any]:
    p_entries = [
        (d, r) for d, r in _parse_sha_manifest(POSTFIX_MANIFEST)
        if r.startswith(("paper_workspace/", "beltrao_data/"))
    ]
    bad_base = [r for d, r in p_entries if not (ROOT / r).is_file() or _sha256(ROOT / r) != d]

    ext_man = json.loads(EXT_MANIFEST.read_text(encoding="utf-8"))
    ext_entries = ext_man.get("files", ext_man if isinstance(ext_man, list) else [])
    bad_ext = []
    if isinstance(ext_entries, dict):
        for r, info in ext_entries.items():
            fp = EXT_DIR / r
            exp_h = info["sha256"] if isinstance(info, dict) else info
            if not fp.is_file() or _sha256(fp) != exp_h:
                bad_ext.append(r)
    else:
        for row in ext_entries:
            r = row.get("file") or row.get("path") or row["relpath"]
            fp = EXT_DIR / r
            if not fp.is_file() or _sha256(fp) != row["sha256"]:
                bad_ext.append(r)

    f_entries = _parse_sha_manifest(FREEZE_MANIFEST)
    bad_freeze = [r for d, r in f_entries if not (ROOT / r).is_file() or _sha256(ROOT / r) != d]

    s5_entries = _parse_sha_manifest(STAGE5_MANIFEST)
    bad_s5 = [r for d, r in s5_entries if not (ROOT / r).is_file() or _sha256(ROOT / r) != d]

    s4_sha_ok = _sha256(FROZEN_STAGE4_ARCH) == EXPECTED_STAGE4_SHA
    s5_sha_ok = _sha256(FROZEN_STAGE5_ARCH) == EXPECTED_STAGE5_SHA
    s6_sha_ok = _sha256(FROZEN_STAGE6_ARCH) == metrics["frozen_stage6_archive_sha256"]

    seed_cnt = sum(1 for ln in SEED_BIB.read_text(encoding="utf-8").splitlines() if ln.lstrip().startswith("@"))
    bib_txt = MANUSCRIPT_BIB.read_text(encoding="utf-8")
    bib_cnt = sum(1 for ln in bib_txt.splitlines() if ln.lstrip().startswith("@"))
    ai_dois_ok = all(
        (k in bib_txt and d in bib_txt)
        for k, d in (
            ("vovk2005algorithmic", "10.1007/b106715"),
            ("ghahramani2000variational", "10.1162/089976600300015619"),
            ("wang2018supervised", "10.1109/TASLP.2018.2842159"),
            ("bai2018empirical", "10.48550/arXiv.1803.01271"),
            ("jansson2017singing", "10.5281/zenodo.1414934"),
        )
    )

    max_s5_diff = 0.0
    anchor_keys = (
        "M3_Fixed_HPSS_NLS",
        "M3b_Fixed_HPSS_FS8",
        "M6_Joint_DiffMSHPSS_Coasting_FS14",
        "M8_DeadZone_DopplerCoast_FS11",
        "M9_Unified_FrameDoppler_Agile_DZCoast14",
    )
    with np.load(STAGE5_PRED_ARCH, allow_pickle=False) as z5, np.load(STAGE6_PRED_ARCH, allow_pickle=False) as z6:
        for m in [str(x) for x in z6["sessions"]]:
            for ak in anchor_keys:
                d = float(np.max(np.abs(z6[f"pred__{ak}__{m}"] - z5[f"pred__{ak}__{m}"])))
                max_s5_diff = max(max_s5_diff, d)

    passed = (
        len(bad_base) == 0
        and len(p_entries) == 154
        and len(bad_ext) == 0
        and len(ext_entries) == 49
        and len(bad_freeze) == 0
        and len(f_entries) == 113
        and len(bad_s5) == 0
        and len(s5_entries) == 18
        and s4_sha_ok
        and s5_sha_ok
        and s6_sha_ok
        and seed_cnt == 71
        and bib_cnt >= 75
        and ai_dois_ok
        and max_s5_diff < 1e-10
    )
    return {
        "passed": bool(passed),
        "n_baseline_ok": len(p_entries) - len(bad_base),
        "n_ext_ok": len(ext_entries) - len(bad_ext),
        "n_freeze_ok": len(f_entries) - len(bad_freeze),
        "n_stage5_ok": len(s5_entries) - len(bad_s5),
        "stage4_sha_ok": s4_sha_ok,
        "stage5_sha_ok": s5_sha_ok,
        "stage6_sha_ok": s6_sha_ok,
        "seed_bib_count": seed_cnt,
        "manuscript_bib_count": bib_cnt,
        "ai_dois_ok": ai_dois_ok,
        "max_stage5_anchor_diff_bpm": max_s5_diff,
    }


def _load_s73_probe(n_win: int = 12) -> tuple[dict[str, Any], R.LinearSynthesisSpectrumOperator]:
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    bi, bq = load_radar("7.3")
    wlen, step = int(C.WIN_SAMPLES), int(C.UPDATE_S * C.FS_RADAR)
    offset = 40 * step
    wins_bi, wins_bq, wins_csd, wins_raw, v2s = [], [], [], [], []
    for k in range(n_win):
        s0 = offset + k * step
        bwi, bwq = bi[s0 : s0 + wlen], bq[s0 : s0 + wlen]
        xc = csd(bwi, bwq)
        dr = bandpass(xc)
        wins_bi.append(bwi)
        wins_bq.append(bwq)
        wins_csd.append(xc)
        wins_raw.append(dr)
        v2s.append(R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3))

    rng = np.random.default_rng(20261011)
    phi6 = rng.uniform(-4.5, 0.0, size=(n_win, GRID_1BPM.size, 6))
    rp = np.array([v["bank"]["r_p_win"] for v in v2s])
    rhf = np.array([v["bank"]["r_hf_win"] for v in v2s])
    rhff = np.stack([v["r_hf_frame"] for v in v2s], axis=0)
    lead = np.array([v["r_hf_lead"] for v in v2s])
    trail = np.array([v["r_hf_trail"] for v in v2s])
    km = AI.extract_stage6_kinematic_features(wins_bi, wins_bq, rp, rhf, rhff, lead, trail, phi6)
    U_sc = np.stack([v["bank"]["U_scales"] for v in v2s], axis=0)
    rpf = np.stack([v["bank"]["r_p_frame"] for v in v2s], axis=0)

    return {
        "wins_bi": wins_bi,
        "wins_bq": wins_bq,
        "wins_csd": wins_csd,
        "wins_raw": wins_raw,
        "U_scales": U_sc,
        "r_p_frame": rpf,
        "r_hf_frame": rhff,
        "X_band_eq_flat": np.stack([v["bank"]["X_band_eq"].ravel() for v in v2s], axis=0),
        "C_pos": np.stack([v["C_pos"] for v in v2s], axis=0),
        "C_neg": np.stack([v["C_neg"] for v in v2s], axis=0),
        "r_p_win_seq": rp,
        "r_hf_win_seq": rhf,
        "r_hf_lead": lead,
        "r_hf_trail": trail,
        "d_arc_seq": km["d_arc"],
        "r_lf_drift_seq": km["r_lf_drift"],
        "a_rel_log_seq": km["a_rel_log"],
        "feats_12": km["feats_12"],
        "phi6": phi6,
        "phi_h0_fs": phi6[:, :, [0, 4, 5]],
        "ref_seq": rng.uniform(35.0, 65.0, size=n_win),
        "valid_mask": np.array([i != 4 for i in range(n_win)], dtype=bool),
        "reg_target": rng.integers(0, 3, size=n_win, dtype=np.intp),
        "reg_weight": rng.uniform(0.0, 2.0, size=n_win),
    }, lin_op


def gate2_central_fd_gradients(sb: dict[str, Any], lin_op: R.LinearSynthesisSpectrumOperator) -> dict[str, Any]:
    eps = 1e-6
    rng = np.random.default_rng(77)

    # 1. M10 NeuralSpecMask2DCNN: tanh-bounded delta_eff + Wiener L2 + temporal TV reg
    #    Test BOTH standalone phi_ch0 (use_anchor_in_loss=False) AND anchored mode (True)
    cnn = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=77)
    p_cnn = cnn.pack_params() + 0.18 * rng.standard_normal(cnn.n_params)
    x_fold = AI.build_folded_spec_input(sb["U_scales"], sb["r_p_frame"], sb["r_hf_frame"])
    t_phi = rng.uniform(-5.0, 0.0, size=(x_fold.shape[0], GRID_1BPM.size))

    cnn.unpack_params(p_cnn)
    _, df_probe, _, _ = cnn.forward_mask_and_salience(x_fold, sb["U_scales"][:, 1], sb["X_band_eq_flat"], lin_op)
    max_abs_delta_eff = float(np.max(np.abs(df_probe)))

    err_cnn_standalone = 0.0
    err_cnn_anchored = 0.0
    for use_anch in (False, True):
        def _cnn_fn(pv: np.ndarray, ua: bool = use_anch) -> tuple[float, np.ndarray]:
            cnn.unpack_params(pv)
            l, g = cnn.loss_and_grad_batch(
                x_fold, sb["U_scales"][:, 1], sb["X_band_eq_flat"],
                sb["phi_h0_fs"] if ua else None,
                sb["ref_seq"], lin_op,
                target_phi_ch0=t_phi, spec_weight=0.2,
                reg_delta=1e-2, tv_weight=2e-2, weight_decay=1e-4,
                use_anchor_in_loss=ua, salience_beta=2.0,
            )
            return l, np.concatenate([g[k].ravel() for k in cnn.param_keys])

        _, g_cnn = _cnn_fn(p_cnn)
        mx = 0.0
        for j in rng.choice(p_cnn.size, size=40, replace=False):
            dv = np.zeros_like(p_cnn); dv[j] = eps
            fd = (_cnn_fn(p_cnn + dv)[0] - _cnn_fn(p_cnn - dv)[0]) / (2.0 * eps)
            mx = max(mx, abs(g_cnn[j] - fd) / max(1.0, abs(fd)))
        if use_anch:
            err_cnn_anchored = mx
        else:
            err_cnn_standalone = mx

    # 2. M11c CausalRBMTCN (ALL coordinates, both lam_p=0.0 and lam_p=12.0)
    tcn = AI.CausalRBMTCN(in_dim=12, channels=8, seed=77)
    p_tcn = tcn.pack_params()
    y_tcn = rng.integers(0, 2, size=sb["feats_12"].shape[0]).astype(np.float64)
    sw_tcn = rng.uniform(0.5, 3.0, size=sb["feats_12"].shape[0])
    vp_tcn = np.array([i % 3 == 0 for i in range(sb["feats_12"].shape[0])], dtype=bool)
    vnp_tcn = ~vp_tcn

    def _tcn_fn(pv: np.ndarray, lam_p: float) -> tuple[float, np.ndarray]:
        tcn.unpack_params(pv)
        l, g = tcn.loss_and_grad(
            [(sb["feats_12"], y_tcn, sw_tcn, vp_tcn, vnp_tcn)],
            weight_decay=1e-3,
            pause_safety_weight=lam_p,
        )
        return l, np.concatenate([g[k].ravel() for k in tcn.param_keys])

    err_tcn = 0.0
    for lam_p in (0.0, 12.0):
        _, g_tcn = _tcn_fn(p_tcn, lam_p)
        for j in range(p_tcn.size):
            dv = np.zeros_like(p_tcn); dv[j] = eps
            fd = (_tcn_fn(p_tcn + dv, lam_p)[0] - _tcn_fn(p_tcn - dv, lam_p)[0]) / (2.0 * eps)
            err_tcn = max(err_tcn, abs(g_tcn[j] - fd) / max(1.0, abs(fd)))

    # 3. M12 SwitchingRBMHMM (ALL 30 coordinates, Unsup & SemiSup, + batched vs sequential parity)
    #    Ensure all 6 dead-zone channels (including dz_arel_pos & dz_arel_neg) are active on probe!
    sb_fd = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sb.items()}
    sb_fd["r_hf_win_seq"][2] = 0.12
    sb_fd["d_arc_seq"][2] = 0.55
    sb_fd["r_lf_drift_seq"][2] = 0.45
    sb_fd["a_rel_log_seq"][2] = 0.50
    sb_fd["r_p_win_seq"][2] = 0.45
    sb_fd["a_rel_log_seq"][6] = -0.45
    sb_fd["r_p_win_seq"][6] = 0.48
    dz_check = AI.extract_deadzone_regime_features(sb_fd)
    all_6_dz_active = bool(dz_check.shape[1] == 6 and np.all(np.max(dz_check, axis=0) > 0.1))

    err_sw = {}
    n_params_sw = 0
    for sflag, tag in ((False, "m12a_unsup"), (True, "m12b_semisup")):
        sw = AI.SwitchingRBMHMM(semi_supervised=sflag)
        pv = sw.params.copy()
        n_params_sw = int(pv.size)
        _, g_sw = sw.loss_and_grad(pv, [sb_fd], lin_op)
        mx = 0.0
        for j in range(pv.size):
            dv = np.zeros_like(pv); dv[j] = eps
            fd = (sw.loss_and_grad(pv + dv, [sb_fd], lin_op)[0] - sw.loss_and_grad(pv - dv, [sb_fd], lin_op)[0]) / (2.0 * eps)
            mx = max(mx, abs(g_sw[j] - fd) / max(1.0, abs(fd)))
        err_sw[tag] = mx

    sb_short = {k: (v[:8] if isinstance(v, np.ndarray) else v[:8]) for k, v in sb_fd.items()}
    sw_b = AI.SwitchingRBMHMM(semi_supervised=True)
    l_seq, g_seq = sw_b.loss_and_grad(sw_b.params, [sb_fd, sb_short], lin_op)
    b_pack = AI.prepare_switching_batch([sb_fd, sb_short], semi_supervised=True)
    l_bat, g_bat = sw_b.batch_loss_and_grad(sw_b.params, b_pack, lin_op)
    batch_parity_diff = max(abs(l_seq - l_bat), float(np.max(np.abs(g_seq - g_bat))))

    max_all = max(
        err_cnn_standalone, err_cnn_anchored, err_tcn,
        err_sw["m12a_unsup"], err_sw["m12b_semisup"],
    )
    passed = (
        max_all <= 1e-6
        and batch_parity_diff < 1e-12
        and n_params_sw == 30
        and all_6_dz_active
        and 0.1 < max_abs_delta_eff < 4.0
    )
    return {
        "passed": bool(passed),
        "m10_2dcnn_standalone_max_fd_err": err_cnn_standalone,
        "m10_2dcnn_anchored_max_fd_err": err_cnn_anchored,
        "m10_max_abs_delta_eff_probe": max_abs_delta_eff,
        "m11c_tcn_max_fd_err": err_tcn,
        "m12_n_params": n_params_sw,
        "m12_all_6_dz_active": all_6_dz_active,
        **{f"{k}_max_fd_err": v for k, v in err_sw.items()},
        "m12_batch_vs_seq_diff": batch_parity_diff,
    }


def gate3_invariance_wiener_and_causality(sb: dict[str, Any], lin_op: R.LinearSynthesisSpectrumOperator) -> dict[str, Any]:
    sc, th = 3.17, 1.81
    bi_rot = [sc * (np.cos(th) * bi - np.sin(th) * bq) for bi, bq in zip(sb["wins_bi"], sb["wins_bq"])]
    bq_rot = [sc * (np.sin(th) * bi + np.cos(th) * bq) for bi, bq in zip(sb["wins_bi"], sb["wins_bq"])]
    bi_swp = [sc * bq for bq in sb["wins_bq"]]
    bq_swp = [sc * bi for bi in sb["wins_bi"]]

    km_rot = AI.extract_stage6_kinematic_features(
        bi_rot, bq_rot, sb["r_p_win_seq"], sb["r_hf_win_seq"], sb["r_hf_frame"],
        sb["r_hf_lead"], sb["r_hf_trail"], sb["phi6"]
    )
    km_swp = AI.extract_stage6_kinematic_features(
        bi_swp, bq_swp, sb["r_p_win_seq"], sb["r_hf_win_seq"], sb["r_hf_frame"],
        sb["r_hf_lead"], sb["r_hf_trail"], sb["phi6"]
    )
    inv_kin = max(
        float(np.max(np.abs(sb["feats_12"] - km_rot["feats_12"]))),
        float(np.max(np.abs(sb["feats_12"] - km_swp["feats_12"]))),
    )

    # M10 Wiener init & O(2) invariance
    x_fold = AI.build_folded_spec_input(sb["U_scales"], sb["r_p_frame"], sb["r_hf_frame"])
    cnn0 = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=19)
    M0, d0, _, _ = cnn0.forward_mask_and_salience(x_fold, sb["U_scales"][:, 1], sb["X_band_eq_flat"], lin_op)
    M_wien = 1.0 / (1.0 + np.exp(-2.0 * sb["U_scales"][:, 1]))
    wiener_diff = max(float(np.max(np.abs(d0))), float(np.max(np.abs(M0 - M_wien))))

    fac = sc * np.exp(1j * th)
    v2_conj = [
        R.extract_stage5v2_window_features(np.conj(fac * dr), np.conj(fac * xc), lin_op, lookahead=3)
        for dr, xc in zip(sb["wins_raw"], sb["wins_csd"])
    ]
    U_c = np.stack([v["bank"]["U_scales"] for v in v2_conj], axis=0)
    xf_c = AI.build_folded_spec_input(
        U_c, np.stack([v["bank"]["r_p_frame"] for v in v2_conj], axis=0), np.stack([v["r_hf_frame"] for v in v2_conj], axis=0)
    )
    rng = np.random.default_rng(19)
    cnn0.unpack_params(cnn0.pack_params() + 0.05 * rng.standard_normal(cnn0.n_params))
    _, _, phi_a, _ = cnn0.forward_mask_and_salience(x_fold, sb["U_scales"][:, 1], sb["X_band_eq_flat"], lin_op)
    _, _, phi_b, _ = cnn0.forward_mask_and_salience(
        xf_c, U_c[:, 1], np.stack([v["bank"]["X_band_eq"].ravel() for v in v2_conj], axis=0), lin_op
    )
    inv_cnn = float(np.max(np.abs(phi_a - phi_b)))

    # Strict 0.0 causality for kinematics, TCN, and SwitchingHMM
    bi_fut = [x.copy() for x in sb["wins_bi"]]
    bq_fut = [x.copy() for x in sb["wins_bq"]]
    for k in range(7, len(bi_fut)):
        bi_fut[k] *= 10.0; bq_fut[k] *= 10.0
    km_fut = AI.extract_stage6_kinematic_features(
        bi_fut, bq_fut, sb["r_p_win_seq"], sb["r_hf_win_seq"], sb["r_hf_frame"],
        sb["r_hf_lead"], sb["r_hf_trail"], sb["phi6"]
    )
    caus_kin = float(np.max(np.abs(sb["feats_12"][:7] - km_fut["feats_12"][:7])))

    tcn = AI.CausalRBMTCN(in_dim=12, channels=16, seed=19)
    f_fut = sb["feats_12"].copy(); f_fut[7:] += 10.0
    caus_tcn = float(np.max(np.abs(tcn.predict_proba_session(sb["feats_12"])[:7] - tcn.predict_proba_session(f_fut)[:7])))

    sw = AI.SwitchingRBMHMM(semi_supervised=True)
    sb_fut = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sb.items()}
    sb_fut["r_hf_win_seq"][7:] = 0.85; sb_fut["r_hf_frame"][7:] = 0.85; sb_fut["d_arc_seq"][7:] = 1.2
    p_s0 = sw.predict_session(sb, lin_op)
    p_sf = sw.predict_session(sb_fut, lin_op)
    caus_sw = max(
        float(np.max(np.abs(p_s0["est_mmse"][:7] - p_sf["est_mmse"][:7]))),
        float(np.max(np.abs(p_s0["p_rbm"][:7] - p_sf["p_rbm"][:7]))),
    )

    # M12 clean-breathing passivity (p_clean > 0.90 on clean synthetic breathing trace)
    n_cl = 12
    wlen, hop = int(C.WIN_SAMPLES), int(C.UPDATE_S * C.FS_RADAR)
    n_tot = wlen + (n_cl - 1) * hop
    t_cl = np.arange(n_tot, dtype=np.float64) / float(C.FS_RADAR)
    rng_cl = np.random.default_rng(20261202)
    z_cl = np.exp(1j * (0.4 + 4.0 * np.pi * (0.0008 * np.sin(2.0 * np.pi * (48.0 / 60.0) * t_cl)) / C.LAMBDA_M))
    z_cl += 0.008 * (rng_cl.standard_normal(n_tot) + 1j * rng_cl.standard_normal(n_tot))
    wbi_cl = [z_cl[k * hop : k * hop + wlen].real for k in range(n_cl)]
    wbq_cl = [z_cl[k * hop : k * hop + wlen].imag for k in range(n_cl)]
    phi_cl = np.empty((n_cl, GRID_1BPM.size, 6), dtype=np.float64)
    v2_cl = []
    for k in range(n_cl):
        xc = csd(wbi_cl[k], wbq_cl[k])
        dr = bandpass(xc)
        dh = bandpass(mitigate_hpss(dr)["x_hat"])
        fc = autocorr_coarse(dh)
        phi_cl[k] = D.extract_salience_features_window(dr, dh, fc, GRID_1BPM)
        v2_cl.append(R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3))
    rp_cl = np.array([v["bank"]["r_p_win"] for v in v2_cl])
    rhf_cl = np.array([v["bank"]["r_hf_win"] for v in v2_cl])
    rhff_cl = np.stack([v["r_hf_frame"] for v in v2_cl], axis=0)
    lead_cl = np.array([v["r_hf_lead"] for v in v2_cl])
    trail_cl = np.array([v["r_hf_trail"] for v in v2_cl])
    km_cl = AI.extract_stage6_kinematic_features(wbi_cl, wbq_cl, rp_cl, rhf_cl, rhff_cl, lead_cl, trail_cl, phi_cl)
    sb_cl = {
        "C_pos": np.stack([v["C_pos"] for v in v2_cl], axis=0),
        "C_neg": np.stack([v["C_neg"] for v in v2_cl], axis=0),
        "r_hf_frame": rhff_cl,
        "r_hf_win_seq": rhf_cl,
        "r_p_win_seq": rp_cl,
        "d_arc_seq": km_cl["d_arc"],
        "r_lf_drift_seq": km_cl["r_lf_drift"],
        "a_rel_log_seq": km_cl["a_rel_log"],
        "phi_h0_fs": phi_cl[:, :, [0, 4, 5]],
    }
    min_p_clean_init = float(np.min(sw.predict_session(sb_cl, lin_op)["p_clean"]))
    with np.load(FROZEN_STAGE6_ARCH, allow_pickle=False) as zf6:
        m12b_f = AI.SwitchingRBMHMM(semi_supervised=True)
        m12b_f.params = zf6["m12b_full_params"].copy()
        min_p_clean_frozen = float(np.min(m12b_f.predict_session(sb_cl, lin_op)["p_clean"]))

    passed = (
        inv_kin < 1e-11
        and wiener_diff < 1e-12
        and inv_cnn < 1e-6
        and max(caus_kin, caus_tcn) == 0.0
        and caus_sw < 1e-12
        and min_p_clean_init > 0.90
        and min_p_clean_frozen > 0.90
    )
    return {
        "passed": bool(passed),
        "kinematics_o2_scale_max_diff": inv_kin,
        "m10_wiener_init_max_diff": wiener_diff,
        "m10_o2_scale_max_diff": inv_cnn,
        "causality_kin_tcn_sw_max_diff": [caus_kin, caus_tcn, caus_sw],
        "m12_clean_passivity_min_p_clean_init": min_p_clean_init,
        "m12_clean_passivity_min_p_clean_frozen": min_p_clean_frozen,
    }


def gate4_recompute_b6a(metrics: dict[str, Any]) -> dict[str, Any]:
    with np.load(STAGE6_PRED_ARCH, allow_pickle=False) as z:
        sessions = [str(x) for x in z["sessions"]]
        models = [str(x) for x in z["models"]]
        max_6a_diff = 0.0
        b6a = metrics["benchmark_6a_ai_vs_physics_lopo"]
        paired_m3_ok = True
        non_m3 = [k for k in models if k != "M3_Fixed_HPSS_NLS"]

        for stratum in ("heavy_rbm", "min_move", "all_valid"):
            for rk, rnpz, vnpz in (
                ("br_1hz_30s", "ref_1hz__", "valid_1hz__"),
                ("br_trig_bpm_lag_aligned", "ref_tla__", "valid_tla__"),
            ):
                block = b6a["strata"][stratum][rk]
                pm3 = block.get("paired_vs_M3_Fixed_HPSS_NLS")
                if not isinstance(pm3, dict) or any(
                    (mk not in pm3 or not np.isfinite(float(pm3[mk].get("p_wilcoxon_patient_holm", float("nan")))))
                    for mk in non_m3
                ):
                    paired_m3_ok = False
                for k in models:
                    s_rmses, errs = [], []
                    for m in sessions:
                        v = z[f"{vnpz}{m}"].astype(bool)
                        mm = z[f"minmove__{m}"].astype(bool)
                        if stratum == "heavy_rbm":
                            v = v & (~mm)
                        elif stratum == "min_move":
                            v = v & mm
                        if not np.any(v):
                            continue
                        e = z[f"pred__{k}__{m}"][v] - z[f"{rnpz}{m}"][v]
                        ok = np.isfinite(e)
                        if np.any(ok):
                            s_rmses.append(float(np.sqrt(np.mean(e[ok] ** 2))))
                            errs.append(e[ok])
                    rep = block["methods"][k]
                    max_6a_diff = max(
                        max_6a_diff,
                        abs(float(np.mean(s_rmses)) - float(rep["rmse_sess"])),
                        abs(float(np.sqrt(np.mean(np.concatenate(errs) ** 2))) - float(rep["rmse_pool"])),
                    )

        for cname, knpz in (("Clinical_Quiet", "ann_quiet__"), ("Infant_Movement", "ann_inf_mv__")):
            cblock = b6a["clinical_annotation_strata"][cname]["br_1hz_30s"]
            pm3c = cblock.get("paired_vs_M3_Fixed_HPSS_NLS")
            if not isinstance(pm3c, dict) or any(mk not in pm3c for mk in non_m3):
                paired_m3_ok = False
            for k in models:
                s_rmses = []
                for m in sessions:
                    v = z[f"valid_1hz__{m}"].astype(bool) & z[f"{knpz}{m}"].astype(bool)
                    if not np.any(v):
                        continue
                    e = z[f"pred__{k}__{m}"][v] - z[f"ref_1hz__{m}"][v]
                    ok = np.isfinite(e)
                    if np.any(ok):
                        s_rmses.append(float(np.sqrt(np.mean(e[ok] ** 2))))
                rep = cblock["methods"][k]
                max_6a_diff = max(max_6a_diff, abs(float(np.mean(s_rmses)) - float(rep["rmse_sess"])))

        # 175 saturated episodes + 27 annotated episodes clean-room recomputation
        sat_episodes = []
        ann_episodes = []
        for m in sessions:
            r1 = z[f"ref_1hz__{m}"]
            v1 = z[f"valid_1hz__{m}"].astype(bool)
            sat = z[f"sat_rbm__{m}"].astype(bool)
            nw = sat.size
            centers_s = np.arange(nw, dtype=np.float64) * 2.0 + 15.0

            i = 0
            while i < nw:
                if not sat[i]:
                    i += 1
                    continue
                j = i
                while j < nw and sat[j]:
                    j += 1
                if 2 <= (j - i) <= 60:
                    pre = [idx for idx in range(max(0, i - 7), i) if v1[idx]]
                    post = [idx for idx in range(j, min(nw, j + 7)) if v1[idx]]
                    if pre and post:
                        fp = float(np.median(r1[pre[-3:]]))
                        fpo = float(np.median(r1[post[:3]]))
                        if abs(fp - fpo) <= 15.0:
                            sat_episodes.append((m, i, j, fp, fpo))
                i = j

            for aep in CA.extract_annotated_episodes(m):
                hits = np.flatnonzero((centers_s + 15.0 > aep["start_s"]) & (centers_s - 15.0 < aep["end_s"]))
                if hits.size < 2:
                    continue
                ii, jj = int(hits[0]), int(hits[-1]) + 1
                if (jj - ii) > 75:
                    continue
                pre = [idx for idx in range(max(0, ii - 7), ii) if v1[idx]]
                post = [idx for idx in range(jj, min(nw, jj + 7)) if v1[idx]]
                if pre and post:
                    fp = float(np.median(r1[pre[-3:]]))
                    fpo = float(np.median(r1[post[:3]]))
                    if abs(fp - fpo) <= 15.0:
                        ann_episodes.append((m, ii, jj, fp, fpo))

        sat_m = b6a["saturated_175_episodes"]["models"]
        ann_m = b6a["annotated_27_episodes"]["models"]
        max_sat_diff = 0.0
        max_ann_diff = 0.0
        for k in models:
            erms_s = [
                float(np.sqrt(np.mean((z[f"pred__{k}__{m}"][i:j] - np.linspace(fp, fpo, j - i)) ** 2)))
                for m, i, j, fp, fpo in sat_episodes
            ]
            max_sat_diff = max(max_sat_diff, abs(float(np.mean(erms_s)) - float(sat_m[k]["burst_excursion_rms_ep_mean_bpm"])))

            erms_a = [
                float(np.sqrt(np.mean((z[f"pred__{k}__{m}"][i:j] - np.linspace(fp, fpo, j - i)) ** 2)))
                for m, i, j, fp, fpo in ann_episodes
            ]
            max_ann_diff = max(max_ann_diff, abs(float(np.mean(erms_a)) - float(ann_m[k]["burst_excursion_rms_ep_mean_bpm"])))

    passed = (
        max_6a_diff < 1e-10
        and max_sat_diff < 1e-10
        and max_ann_diff < 1e-10
        and len(sat_episodes) == 175
        and len(ann_episodes) == 27
        and paired_m3_ok
    )
    return {
        "passed": bool(passed),
        "b6a_max_rmse_diff_bpm": max_6a_diff,
        "b6a_n_sat_episodes": len(sat_episodes),
        "b6a_max_sat_excursion_diff_bpm": max_sat_diff,
        "b6a_n_ann_episodes": len(ann_episodes),
        "b6a_max_ann_excursion_diff_bpm": max_ann_diff,
        "paired_vs_m3_present": paired_m3_ok,
    }


def _clean_rr80_pooled_and_sess(
    z: Any,
    sessions: list[str],
    pref: str,
) -> tuple[float, float]:
    u_all = np.concatenate([z[f"{pref}{m}"][z[f"valid_1hz__{m}"].astype(bool)] for m in sessions])
    p_all = np.concatenate([z[f"pause__{m}"][z[f"valid_1hz__{m}"].astype(bool)] for m in sessions])
    ord_u = np.argsort(u_all, kind="mergesort")
    rej = np.ones(u_all.size, dtype=bool)
    rej[ord_u[: int(round(0.80 * u_all.size))]] = False
    rr_pool = float(np.mean(rej[p_all]) / np.mean(rej[~p_all]))

    s_rej, s_p = [], []
    for m in sessions:
        vv = z[f"valid_1hz__{m}"].astype(bool)
        um = z[f"{pref}{m}"][vv]
        pm = z[f"pause__{m}"][vv]
        om = np.argsort(um, kind="mergesort")
        rm = np.ones(um.size, dtype=bool)
        rm[om[: int(round(0.80 * um.size))]] = False
        s_rej.append(rm)
        s_p.append(pm)
    rr_sess = float(np.mean(np.concatenate(s_rej)[np.concatenate(s_p)]) / np.mean(np.concatenate(s_rej)[~np.concatenate(s_p)]))
    return rr_pool, rr_sess


def gate5_recompute_b6b_and_pause_safety(metrics: dict[str, Any]) -> dict[str, Any]:
    with np.load(STAGE6_PRED_ARCH, allow_pickle=False) as z:
        sessions = [str(x) for x in z["sessions"]]
        in_ov = np.concatenate([z[f"in_overlap__{m}"].astype(bool) for m in sessions])
        v1 = np.concatenate([z[f"valid_1hz__{m}"].astype(bool) for m in sessions])
        pau = np.concatenate([z[f"pause__{m}"].astype(bool) for m in sessions])
        mm = np.concatenate([z[f"minmove__{m}"].astype(bool) for m in sessions])
        q_full = np.concatenate([z[f"ann_quiet__{m}"].astype(bool) for m in sessions])
        q = q_full[in_ov]
        a = np.concatenate([z[f"ann_act_gt20__{m}"].astype(bool) for m in sessions])[in_ov]
        cd = np.concatenate([z[f"ann_care_dir__{m}"].astype(bool) for m in sessions])[in_ov]
        v_ov = v1[in_ov]
        p_ov = pau[in_ov]

        b6b = metrics["benchmark_6b_supervised_detectors"]
        max_det_diff = 0.0
        a_rel_all = np.concatenate([z[f"a_rel_log__{m}"] for m in sessions])[in_ov]
        rp_all = np.concatenate([z[f"r_p_win__{m}"] for m in sessions])[in_ov]
        rhf_all = np.concatenate([z[f"r_hf_win__{m}"] for m in sessions])[in_ov]

        det_scores: dict[str, np.ndarray] = {
            "r_P_passband": rp_all,
            "r_hf_doppler_3_7p5Hz": rhf_all,
            "r_P_x_r_hf_product": rp_all * rhf_all,
            "a_rel_log_signed": a_rel_all,
            "a_rel_log_abs": np.abs(a_rel_all),
        }
        for dname, pref in (
            ("M11a_LogReg_L2_LOPO", "det__M11a_LogReg_L2_LOPO__"),
            ("M11b_HistGBT_LOPO", "det__M11b_HistGBT_LOPO__"),
            ("M11c_CausalSeq_TCN_RBM", "det__M11c_CausalSeq_TCN_RBM__"),
            ("M11c_ApneaSafe_TCN_RBM", "det__M11c_ApneaSafe_TCN_RBM__"),
            ("Decoupled_U6b_ApneaSafe_TCN", "triage__Decoupled_U6b_ApneaSafe_TCN__"),
            ("M12a_SwitchingHMM_Unsup_pRBM", "m12a_p_rbm__"),
            ("M12b_SwitchingHMM_SemiSup_pRBM", "m12b_p_rbm__"),
        ):
            det_scores[dname] = np.concatenate([z[f"{pref}{m}"] for m in sessions])[in_ov]

        tasks_spec = (
            ("Active_RBM_ge20pct_vs_Clinical_Quiet", q, a),
            ("Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s", v_ov & p_ov & q, a),
            ("Direct_Bedside_Intervention_vs_Clinical_Quiet", q, cd),
        )
        for dname, sc in det_scores.items():
            for tname, mneg, mpos in tasks_spec:
                rep = b6b["tasks"][tname]["detectors"][dname]
                max_det_diff = max(
                    max_det_diff,
                    abs(_clean_auroc(sc[mneg], sc[mpos]) - float(rep["auroc"])),
                    abs(_clean_auprc(sc[mneg], sc[mpos]) - float(rep["auprc"])),
                )

        signed_vs_q = _clean_auroc(a_rel_all[q], a_rel_all[a])
        abs_vs_q = _clean_auroc(np.abs(a_rel_all)[q], np.abs(a_rel_all)[a])
        signed_vs_p = _clean_auroc(a_rel_all[v_ov & p_ov & q], a_rel_all[a])
        abs_vs_p = _clean_auroc(np.abs(a_rel_all)[v_ov & p_ov & q], np.abs(a_rel_all)[a])
        signed_beats_abs = bool(signed_vs_q > abs_vs_q + 0.05 and signed_vs_p > abs_vs_p + 0.05)

        # Honest pause safety RR@80% verification:
        #   - M11c_CausalSeq_TCN_RBM (unpenalized lambda=0)
        #   - M11c_ApneaSafe_TCN_RBM (strictly inner-LOPO val_ms selected lambda; reduces RR@80%_pool vs lam=0)
        #   - Decoupled_U6b_ApneaSafe_TCN (strict <= 1.15x pooled & within-session)
        rr80_raw, rr80_raw_sess = _clean_rr80_pooled_and_sess(z, sessions, "det__M11c_CausalSeq_TCN_RBM__")
        rr80, rr80_sess = _clean_rr80_pooled_and_sess(z, sessions, "det__M11c_ApneaSafe_TCN_RBM__")
        rr80_dec, rr80_dec_sess = _clean_rr80_pooled_and_sess(z, sessions, "triage__Decoupled_U6b_ApneaSafe_TCN__")
        rep_tri_raw = b6b["three_state_pause_safety"]["M11c_CausalSeq_TCN_RBM"]
        rep_tri = b6b["three_state_pause_safety"]["M11c_ApneaSafe_TCN_RBM"]
        rep_tri_dec = b6b["three_state_pause_safety"]["Decoupled_U6b_ApneaSafe_TCN"]
        rr_diff = max(
            abs(rr80_raw - float(rep_tri_raw["pause_rejection_ratio_80pct_pooled"])),
            abs(rr80_raw_sess - float(rep_tri_raw["pause_rejection_ratio_80pct_within_sess"])),
            abs(rr80 - float(rep_tri["pause_rejection_ratio_80pct_pooled"])),
            abs(rr80_sess - float(rep_tri["pause_rejection_ratio_80pct_within_sess"])),
            abs(rr80_dec - float(rep_tri_dec["pause_rejection_ratio_80pct_pooled"])),
            abs(rr80_dec_sess - float(rep_tri_dec["pause_rejection_ratio_80pct_within_sess"])),
        )
        m11c_reduces_rr = bool(rr80 < rr80_raw)
        m11c_beats_rprhf = bool(
            float(b6b["tasks"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]["M11c_ApneaSafe_TCN_RBM"]["auroc"])
            > float(b6b["tasks"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]["r_P_x_r_hf_product"]["auroc"])
        )
        decoupled_pause_safe = bool(rr80_dec <= 1.15 and rr80_dec_sess <= 1.15)

        # Verify M11c outer-LOPO Pareto curve (5 lambda values) & inner-LOPO selection logs
        pareto = b6b.get("apnea_safe_pareto_curve", [])
        expected_lams = [0.0, 2.0, 5.0, 12.0, 25.0]
        pareto_lams_ok = (
            isinstance(pareto, list)
            and len(pareto) == len(expected_lams)
            and all(abs(float(r["lambda_pause"]) - el) < 1e-9 for r, el in zip(pareto, expected_lams))
        )
        max_pareto_diff = 0.0
        pareto_reduces_rr = False
        if pareto_lams_ok:
            for row in pareto:
                lam_f = float(row["lambda_pause"])
                lam_tag = str(lam_f).replace(".", "p")
                pref_p = f"det__M11c_Pareto_lam{lam_tag}__"
                sc_p = np.concatenate([z[f"{pref_p}{m}"] for m in sessions])[in_ov]
                rr_p, rr_s = _clean_rr80_pooled_and_sess(z, sessions, pref_p)
                max_pareto_diff = max(
                    max_pareto_diff,
                    abs(_clean_auroc(sc_p[q], sc_p[a]) - float(row["auroc_vs_quiet"])),
                    abs(_clean_auroc(sc_p[v_ov & p_ov & q], sc_p[a]) - float(row["auroc_vs_pause_gt5s"])),
                    abs(rr_p - float(row["pause_rejection_ratio_80pct_pooled"])),
                    abs(rr_s - float(row["pause_rejection_ratio_80pct_within_sess"])),
                )
            pareto_reduces_rr = bool(
                float(pareto[-1]["pause_rejection_ratio_80pct_pooled"])
                < float(pareto[0]["pause_rejection_ratio_80pct_pooled"])
            )
        sel = b6b.get("inner_lopo_selection", {})
        inner_sel_ok = (
            len(sel.get("m11c_selected_lambda_by_fold", {})) == 11
            and len(sel.get("logreg_full12_selected_C_by_fold", {})) == 11
        )

        # Verify M12b Quiet-Pause state is NOT collapsed (exact recomputation from NPZ)
        p_pause_all = np.concatenate([z[f"m12b_p_pause__{m}"] for m in sessions])
        p_clean_all = np.concatenate([z[f"m12b_p_clean__{m}"] for m in sessions])
        p_rbm_all = np.concatenate([z[f"m12b_p_rbm__{m}"] for m in sessions])
        mask_qp = v1 & pau & q_full
        mask_cl = v1 & mm & (~pau)
        mean_p_pause_qp = float(np.mean(p_pause_all[mask_qp]))
        mean_p_pause_cl = float(np.mean(p_pause_all[mask_cl]))
        reg_sum = b6b["switching_hmm_regime_summary"]
        reg_diff = max(
            abs(mean_p_pause_qp - float(reg_sum["Quiet_Pause_gt5s_Valid"]["mean_p_pause"])),
            abs(mean_p_pause_cl - float(reg_sum["Clean_MinMove_Valid"]["mean_p_pause"])),
            abs(float(np.mean(p_clean_all[mask_cl])) - float(reg_sum["Clean_MinMove_Valid"]["mean_p_clean"])),
            abs(float(np.mean(p_rbm_all[mask_cl])) - float(reg_sum["Clean_MinMove_Valid"]["mean_p_rbm"])),
        )
        m12b_pause_non_collapsed = bool(mean_p_pause_qp > 0.05 and mean_p_pause_qp > mean_p_pause_cl)

    passed = (
        max_det_diff < 1e-10
        and signed_beats_abs
        and rr_diff < 1e-10
        and m11c_reduces_rr
        and m11c_beats_rprhf
        and decoupled_pause_safe
        and pareto_lams_ok
        and pareto_reduces_rr
        and max_pareto_diff < 1e-10
        and inner_sel_ok
        and reg_diff < 1e-10
        and m12b_pause_non_collapsed
    )
    return {
        "passed": bool(passed),
        "b6b_max_auroc_auprc_diff": max_det_diff,
        "a_rel_log_signed_vs_quiet_auroc": signed_vs_q,
        "a_rel_log_signed_vs_pause_auroc": signed_vs_p,
        "signed_beats_abs": signed_beats_abs,
        "m11c_unpenalized_rr80_pooled": rr80_raw,
        "apnea_safe_rr80_pooled": rr80,
        "apnea_safe_rr80_within_sess": rr80_sess,
        "decoupled_u6b_apnea_safe_rr80_pooled": rr80_dec,
        "decoupled_u6b_apnea_safe_rr80_within_sess": rr80_dec_sess,
        "decoupled_pause_safe_le_1p15": decoupled_pause_safe,
        "m11c_reduces_rr_vs_lam0": m11c_reduces_rr,
        "m11c_apneasafe_beats_rprhf_auroc": m11c_beats_rprhf,
        "apnea_safe_rr80_diff": rr_diff,
        "pareto_lams_ok": pareto_lams_ok,
        "pareto_reduces_rr_lam25_vs_lam0": pareto_reduces_rr,
        "pareto_max_diff": max_pareto_diff,
        "inner_lopo_selection_ok": inner_sel_ok,
        "m12b_mean_p_pause_quiet_pause": mean_p_pause_qp,
        "m12b_mean_p_pause_clean_minmove": mean_p_pause_cl,
        "m12b_regime_summary_diff": reg_diff,
        "m12b_pause_non_collapsed": m12b_pause_non_collapsed,
    }


def gate6_sentinel_phantom_and_zero_tax(metrics: dict[str, Any]) -> dict[str, Any]:
    zf6 = np.load(FROZEN_STAGE6_ARCH, allow_pickle=False)
    zf5 = np.load(FROZEN_STAGE5_ARCH, allow_pickle=False)
    rbm_wfs = zf5["rbm_waveforms"]
    lin_op = R.build_linear_istft_kaiser_fft_operator()

    m10a = AI.NeuralSpecMask2DCNN(hidden_channels=8)
    m10a.unpack_params(zf6["m10a_full_params"])
    m10a.mean_ = zf6["m10a_full_mean"].copy(); m10a.scale_ = zf6["m10a_full_scale"].copy()
    m10a_fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    m10a_fs8.theta = zf6["m10a_fs8_full_theta"].copy()

    m10b = AI.NeuralSpecMask2DCNN(hidden_channels=8)
    m10b.unpack_params(zf6["m10b_full_params"])
    m10b.mean_ = zf6["m10b_full_mean"].copy(); m10b.scale_ = zf6["m10b_full_scale"].copy()
    m10b_fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe", decoder="causal_forward")
    m10b_fs8.theta = zf6["m10b_fs8_full_theta"].copy()

    m12a = AI.SwitchingRBMHMM(semi_supervised=False); m12a.params = zf6["m12a_full_params"].copy()
    m12b = AI.SwitchingRBMHMM(semi_supervised=True); m12b.params = zf6["m12b_full_params"].copy()

    b6c = metrics["benchmark_6c_phantom_transfer"]
    sentinels = b6c["scenarios"]
    max_6c_diff = 0.0
    max_m12_clean_tax = 0.0
    max_m10a_clean_rmse = 0.0
    max_m10b_clean_rmse = 0.0

    for sc in ("30BPM_normal", "50BPM_normal", "80BPM_deep"):
        s_idx = sentinels.index(sc)
        rwf = rbm_wfs[s_idx]
        df_iq = pd.read_csv(
            EXT_DIR / sc / f"iq_values_{sc}.csv",
            usecols=["%time", "field.I", "field.Q"],
            dtype={"%time": np.int64, "field.I": np.float64, "field.Q": np.float64},
        )
        t_s = (df_iq["%time"].to_numpy(np.int64) - int(df_iq["%time"].iloc[0])) * 1e-9
        t_u0 = t_s - float(t_s[0])
        i_200 = sig.resample_poly(df_iq["field.I"].to_numpy() - float(np.mean(df_iq["field.I"].to_numpy())), 1, 10, window=("kaiser", 6.5))
        q_200 = sig.resample_poly(df_iq["field.Q"].to_numpy() - float(np.mean(df_iq["field.Q"].to_numpy())), 1, 10, window=("kaiser", 6.5))
        td10 = t_u0[::10][: min(t_u0[::10].size, i_200.size)]
        tu200 = np.arange(int(np.floor(td10[-1] * 200.0)) + 1) / 200.0
        i16 = sig.resample_poly(np.interp(tu200, td10, i_200[: td10.size]), 2, 25, window=("kaiser", 6.5))
        q16 = sig.resample_poly(np.interp(tu200, td10, q_200[: td10.size]), 2, 25, window=("kaiser", 6.5))

        df_l = pd.read_csv(EXT_DIR / sc / f"laser_{sc}.csv", header=None, names=["t", "d"], dtype=np.float64)
        tl, dl = df_l["t"].to_numpy(), df_l["d"].to_numpy()
        fsl = 1.0 / np.median(np.diff(tl))
        dm25 = sig.decimate(
            dl[(tl >= tl[0] + 100.0) & (tl < tl[0] + 700.0)] - np.mean(dl[(tl >= tl[0] + 100.0) & (tl < tl[0] + 700.0)]),
            100, ftype="fir", zero_phase=True,
        )
        sp = np.abs(np.fft.rfft(dm25 * np.hanning(dm25.size), n=262144)) ** 2
        fb = np.fft.rfftfreq(262144, d=100.0 / fsl) * 60.0
        laser_bpm = float(fb[(fb >= 2.0) & (fb <= 100.0)][int(np.argmax(sp[(fb >= 2.0) & (fb <= 100.0)]))])

        s0, seg_len = int(120.0 * C.FS_RADAR), int(120.0 * C.FS_RADAR)
        z_clean = csd(i16[s0 : s0 + seg_len], q16[s0 : s0 + seg_len])
        sig_phi = float(np.std(np.unwrap(np.angle(z_clean - np.mean(z_clean) + 1e-12))))

        n_b = int(round(16.0 * C.FS_RADAR))
        tuk = sig.windows.tukey(n_b, alpha=0.30)
        wf_rs = np.interp(np.linspace(0.0, 1.0, n_b), np.linspace(0.0, 1.0, rwf.size), rwf)
        bu = tuk * wf_rs; bu /= max(1e-9, float(np.std(bu[n_b // 6 : -n_b // 6])))
        phi_b = np.zeros(seg_len, dtype=np.float64)
        for cs in (40.0, 90.0):
            ci = int(round(cs * C.FS_RADAR))
            phi_b[ci - n_b // 2 : ci - n_b // 2 + n_b] += bu

        wlen, hop = int(C.WIN_SAMPLES), int(C.UPDATE_S * C.FS_RADAR)
        starts = np.arange(0, seg_len - wlen + 1, hop, dtype=int)

        def _eval_trace(z_tr: np.ndarray) -> dict[str, float]:
            nw = starts.size
            phi_h0 = np.empty((nw, GRID_1BPM.size, 6))
            wins_bi, wins_bq, banks, v2s = [], [], [], []
            for idx, ws in enumerate(starts):
                bwi, bwq = z_tr.real[ws : ws + wlen], z_tr.imag[ws : ws + wlen]
                wins_bi.append(bwi); wins_bq.append(bwq)
                xc = csd(bwi, bwq); dr = bandpass(xc)
                dh = bandpass(mitigate_hpss(dr)["x_hat"])
                fch = autocorr_coarse(dh)
                phi_h0[idx] = D.extract_salience_features_window(dr, dh, fch, GRID_1BPM)
                v2 = R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3)
                banks.append(v2["bank"]); v2s.append(v2)
            rp = np.array([b["r_p_win"] for b in banks])
            rhf = np.array([b["r_hf_win"] for b in banks])
            rhff = np.stack([x["r_hf_frame"] for x in v2s], axis=0)
            lead = np.array([x["r_hf_lead"] for x in v2s])
            trail = np.array([x["r_hf_trail"] for x in v2s])
            km = AI.extract_stage6_kinematic_features(wins_bi, wins_bq, rp, rhf, rhff, lead, trail, phi_h0)
            sb = {
                "X_band_eq_flat": np.stack([b["X_band_eq"].ravel() for b in banks], axis=0),
                "U_scales": np.stack([b["U_scales"] for b in banks], axis=0),
                "r_p_frame": np.stack([b["r_p_frame"] for b in banks], axis=0),
                "r_p_win_seq": rp, "r_hf_win_seq": rhf, "r_hf_frame": rhff,
                "d_arc_seq": km["d_arc"], "r_lf_drift_seq": km["r_lf_drift"], "a_rel_log_seq": km["a_rel_log"],
                "C_pos": np.stack([x["C_pos"] for x in v2s], axis=0),
                "C_neg": np.stack([x["C_neg"] for x in v2s], axis=0),
                "phi_h0_fs": phi_h0[:, :, [0, 4, 5]],
            }
            p_a = m10a.predict_session_salience_and_nls(sb, lin_op, compute_nls=True, compute_anchor=True)
            phi_a6 = phi_h0.copy()
            phi_a6[:, :, 0] = p_a["phi_ch0"]
            phi_a6[:, :, 4] = p_a["phi_anchor"]

            p_b = m10b.predict_session_salience_and_nls(sb, lin_op, compute_nls=True, compute_anchor=True)
            phi_b6 = phi_h0.copy()
            phi_b6[:, :, 0] = p_b["phi_ch0"]
            phi_b6[:, :, 4] = p_b["phi_anchor"]

            return {
                "M10a_NeuralSpecMask_2DCNN_LOPO": float(np.sqrt(np.mean((p_a["est_nls"] - laser_bpm) ** 2))),
                "M10a_NeuralSpecMask_FS8": float(np.sqrt(np.mean((m10a_fs8.predict_session(phi_a6)["est_mmse"] - laser_bpm) ** 2))),
                "M10b_PhysAug_NeuralMask_2DCNN": float(np.sqrt(np.mean((p_b["est_nls"] - laser_bpm) ** 2))),
                "M10b_PhysAug_NeuralMask_FS8": float(np.sqrt(np.mean((m10b_fs8.predict_session(phi_b6)["est_mmse"] - laser_bpm) ** 2))),
                "M12a_SwitchingHMM_Unsup": float(np.sqrt(np.mean((m12a.predict_session(sb, lin_op)["est_mmse"] - laser_bpm) ** 2))),
                "M12b_SwitchingHMM_SemiSup": float(np.sqrt(np.mean((m12b.predict_session(sb, lin_op)["est_mmse"] - laser_bpm) ** 2))),
            }

        rep_row = next(r for r in b6c["per_scenario"] if r["scenario"] == sc)
        cl_res = _eval_trace(z_clean)
        for k, v in cl_res.items():
            max_6c_diff = max(max_6c_diff, abs(v - float(rep_row["clean_phantom_rmse"][k])))
        max_m12_clean_tax = max(max_m12_clean_tax, cl_res["M12a_SwitchingHMM_Unsup"], cl_res["M12b_SwitchingHMM_SemiSup"])
        max_m10a_clean_rmse = max(max_m10a_clean_rmse, cl_res["M10a_NeuralSpecMask_2DCNN_LOPO"])
        max_m10b_clean_rmse = max(max_m10b_clean_rmse, cl_res["M10b_PhysAug_NeuralMask_2DCNN"])

        z_hyb = z_clean * np.exp(1j * (sig_phi * (10.0 ** (10.0 / 20.0))) * phi_b)
        hyb_res = _eval_trace(z_hyb)
        for k, v in hyb_res.items():
            max_6c_diff = max(max_6c_diff, abs(v - float(rep_row["grid_cells"]["D16s__SAR-10dB"][k]["rmse_all"])))

    cl_mean = b6c["clean_phantom_zero_touch_rmse_bpm"]
    m10a_mean_clean = float(cl_mean["M10a_NeuralSpecMask_2DCNN_LOPO"])
    m12a_mean_clean = float(cl_mean["M12a_SwitchingHMM_Unsup"])
    m12b_mean_clean = float(cl_mean["M12b_SwitchingHMM_SemiSup"])

    passed = (
        max_6c_diff < 1e-8
        and max_m12_clean_tax < 0.06
        and max(m12a_mean_clean, m12b_mean_clean) < 0.06
        and max_m10a_clean_rmse < 1.0
        and m10a_mean_clean < 1.0
        and max_m10b_clean_rmse < 1.0
    )
    return {
        "passed": bool(passed),
        "b6c_sentinel_max_rmse_diff_bpm": max_6c_diff,
        "m12_clean_phantom_max_sentinel_rmse_bpm": max_m12_clean_tax,
        "m12a_clean_phantom_14scen_mean_rmse_bpm": m12a_mean_clean,
        "m12b_clean_phantom_14scen_mean_rmse_bpm": m12b_mean_clean,
        "m10a_clean_phantom_max_sentinel_rmse_bpm": max_m10a_clean_rmse,
        "m10a_clean_phantom_14scen_mean_rmse_bpm": m10a_mean_clean,
        "m10b_clean_phantom_max_sentinel_rmse_bpm": max_m10b_clean_rmse,
    }


def _clean_recompute_mondrian_gate(
    z: Any,
    sessions: list[str],
    pids: list[int],
    gate_block: dict[str, Any],
    rbm_getter: Any,
) -> tuple[float, bool]:
    max_diff = 0.0
    nonvac_ok = True
    conformal_models = (
        ("M3b_Fixed_HPSS_FS8", "sd__M3b_Fixed_HPSS_FS8__"),
        ("M6_Joint_DiffMSHPSS_Coasting_FS14", "sd__M6_Joint_DiffMSHPSS_Coasting_FS14__"),
        ("M9_Unified_FrameDoppler_Agile_DZCoast14", "sd__M9_Unified_FrameDoppler_Agile_DZCoast14__"),
        ("M10b_PhysAug_NeuralMask_FS8", "sd__M10b_PhysAug_NeuralMask_FS8__"),
        ("M12b_SwitchingHMM_SemiSup", "sd__M12b_SwitchingHMM_SemiSup__"),
    )
    models_rep = gate_block["models"]
    for mname, sd_key in conformal_models:
        for var, q_in, a_out in (
            ("C5_unsplit_80pct", 0.80, 0.20),
            ("C5_prod_80pct", float(np.sqrt(0.80)), 1.0 - float(np.sqrt(0.80))),
        ):
            rep_u = models_rep[mname][var]["unstratified"]
            rep_m = models_rep[mname][var]["mondrian"]
            nonvac_ok = nonvac_ok and bool(rep_m["all_folds_nonvacuous_clean"])
            nonvac_ok = nonvac_ok and bool(rep_m["all_folds_nonvacuous_rbm"])

            u_all_h, u_all_hc, u_all_w, u_all_wc = [], [], [], []
            u_cl_h, u_cl_hc, u_cl_w, u_cl_wc = [], [], [], []
            u_rb_h, u_rb_hc, u_rb_w, u_rb_wc = [], [], [], []
            m_all_h, m_all_hc, m_all_w, m_all_wc = [], [], [], []
            m_cl_h, m_cl_hc, m_cl_w, m_cl_wc = [], [], [], []
            m_rb_h, m_rb_hc, m_rb_w, m_rb_wc = [], [], [], []
            pat_u_w, pat_u_wc, pat_m_w, pat_m_wc = [], [], [], []

            for pid in pids:
                tr_ms = [m for m in sessions if int(m.split(".")[0]) != pid]
                te_ms = [m for m in sessions if int(m.split(".")[0]) == pid]
                tr_pids = sorted({int(m.split(".")[0]) for m in tr_ms})

                qs_all, qs_cl, qs_rb = [], [], []
                for tp in tr_pids:
                    ne_l, rb_l = [], []
                    for m in tr_ms:
                        if int(m.split(".")[0]) != tp:
                            continue
                        vv = z[f"valid_1hz__{m}"].astype(bool)
                        ae = np.abs(z[f"pred__{mname}__{m}"][vv] - z[f"ref_1hz__{m}"][vv])
                        sd = np.maximum(z[f"{sd_key}{m}"][vv], 1.0)
                        ne_l.append(ae / sd)
                        rb_l.append(rbm_getter(pid, m)[vv].astype(bool))
                    nec = np.concatenate(ne_l)
                    rbc = np.concatenate(rb_l)
                    qs_all.append(float(np.quantile(nec, q_in)))
                    if np.sum(~rbc) >= 3:
                        qs_cl.append(float(np.quantile(nec[~rbc], q_in)))
                    if np.sum(rbc) >= 3:
                        qs_rb.append(float(np.quantile(nec[rbc], q_in)))

                q_all, _ = _clean_order_stat(np.asarray(qs_all, dtype=np.float64), a_out)
                q_cl, vac_cl = _clean_order_stat(np.asarray(qs_cl, dtype=np.float64), a_out)
                q_rb, vac_rb = _clean_order_stat(np.asarray(qs_rb, dtype=np.float64), a_out)
                if vac_cl:
                    q_cl = q_all
                if vac_rb:
                    q_rb = q_all

                te_yh = np.concatenate([z[f"pred__{mname}__{m}"][z[f"valid_1hz__{m}"].astype(bool)] for m in te_ms])
                te_rf = np.concatenate([z[f"ref_1hz__{m}"][z[f"valid_1hz__{m}"].astype(bool)] for m in te_ms])
                te_ae = np.abs(te_yh - te_rf)
                te_sd = np.concatenate([np.maximum(z[f"{sd_key}{m}"][z[f"valid_1hz__{m}"].astype(bool)], 1.0) for m in te_ms])
                te_rb = np.concatenate([rbm_getter(pid, m)[z[f"valid_1hz__{m}"].astype(bool)].astype(bool) for m in te_ms])
                te_cl = ~te_rb

                rad_u = q_all * te_sd
                hu = te_ae <= rad_u
                wu = 2.0 * rad_u
                lo_u = np.clip(te_yh - rad_u, CLIP_LO_BPM, CLIP_HI_BPM)
                hi_u = np.clip(te_yh + rad_u, CLIP_LO_BPM, CLIP_HI_BPM)
                wcu = np.maximum(0.0, hi_u - lo_u)
                hcu = (te_rf >= lo_u - 1e-12) & (te_rf <= hi_u + 1e-12)

                u_all_h.append(hu); u_all_hc.append(hcu); u_all_w.append(wu); u_all_wc.append(wcu)
                pat_u_w.append(float(np.mean(wu))); pat_u_wc.append(float(np.mean(wcu)))
                if np.any(te_cl):
                    u_cl_h.append(hu[te_cl]); u_cl_hc.append(hcu[te_cl]); u_cl_w.append(wu[te_cl]); u_cl_wc.append(wcu[te_cl])
                if np.any(te_rb):
                    u_rb_h.append(hu[te_rb]); u_rb_hc.append(hcu[te_rb]); u_rb_w.append(wu[te_rb]); u_rb_wc.append(wcu[te_rb])

                rad_m = np.where(te_rb, q_rb, q_cl) * te_sd
                hm = te_ae <= rad_m
                wm = 2.0 * rad_m
                lo_m = np.clip(te_yh - rad_m, CLIP_LO_BPM, CLIP_HI_BPM)
                hi_m = np.clip(te_yh + rad_m, CLIP_LO_BPM, CLIP_HI_BPM)
                wcm = np.maximum(0.0, hi_m - lo_m)
                hcm = (te_rf >= lo_m - 1e-12) & (te_rf <= hi_m + 1e-12)

                m_all_h.append(hm); m_all_hc.append(hcm); m_all_w.append(wm); m_all_wc.append(wcm)
                pat_m_w.append(float(np.mean(wm))); pat_m_wc.append(float(np.mean(wcm)))
                if np.any(te_cl):
                    m_cl_h.append(hm[te_cl]); m_cl_hc.append(hcm[te_cl]); m_cl_w.append(wm[te_cl]); m_cl_wc.append(wcm[te_cl])
                if np.any(te_rb):
                    m_rb_h.append(hm[te_rb]); m_rb_hc.append(hcm[te_rb]); m_rb_w.append(wm[te_rb]); m_rb_wc.append(wcm[te_rb])

            for rep_s, hl, hcl, wl, wcl in (
                (rep_u["overall"], u_all_h, u_all_hc, u_all_w, u_all_wc),
                (rep_u["clean_stratum"], u_cl_h, u_cl_hc, u_cl_w, u_cl_wc),
                (rep_u["active_rbm_stratum"], u_rb_h, u_rb_hc, u_rb_w, u_rb_wc),
                (rep_m["overall"], m_all_h, m_all_hc, m_all_w, m_all_wc),
                (rep_m["clean_stratum"], m_cl_h, m_cl_hc, m_cl_w, m_cl_wc),
                (rep_m["active_rbm_stratum"], m_rb_h, m_rb_hc, m_rb_w, m_rb_wc),
            ):
                max_diff = max(
                    max_diff,
                    abs(float(np.mean(np.concatenate(hl))) - float(rep_s["coverage_pooled"])),
                    abs(float(np.mean(np.concatenate(hcl))) - float(rep_s["coverage_clipped_pooled"])),
                    abs(float(np.mean(np.concatenate(wl))) - float(rep_s["mean_width_bpm"])),
                    abs(float(np.mean(np.concatenate(wcl))) - float(rep_s["mean_width_clipped_bpm"])),
                )
            max_diff = max(
                max_diff,
                abs(float(np.mean(pat_u_w)) - float(rep_u["patient_mean_width_bpm"])),
                abs(float(np.mean(pat_u_wc)) - float(rep_u["patient_mean_width_clipped_bpm"])),
                abs(float(np.mean(pat_m_w)) - float(rep_m["patient_mean_width_bpm"])),
                abs(float(np.mean(pat_m_wc)) - float(rep_m["patient_mean_width_clipped_bpm"])),
            )
    return max_diff, nonvac_ok


def gate7_mondrian_conformal_and_rfc8259(metrics: dict[str, Any]) -> dict[str, Any]:
    def _no_bad(val: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON constant: {val}")

    parsed = json.loads(STAGE6_JSON.read_text(encoding="utf-8"), parse_constant=_no_bad)
    schema_ok = parsed.get("schema_version") == "stage6-ai-rbm-v2"

    with np.load(STAGE6_PRED_ARCH, allow_pickle=False) as z:
        sessions = [str(x) for x in z["sessions"]]
        pids = sorted({int(s.split(".")[0]) for s in sessions})
        disjoint_ok = len(pids) == 11 and len(sessions) == 28

        # Verify primary 0-parameter physics-kinematic gate formula bit-for-bit
        phys_gate_mismatches = 0
        for m in sessions:
            expected_phys = ((z[f"r_p_win__{m}"] * z[f"r_hf_win__{m}"]) >= 0.015) | (z[f"a_rel_log__{m}"] >= 0.35)
            phys_gate_mismatches += int(np.sum(expected_phys != z[f"mondrian_phys_regime__{m}"].astype(bool)))

        b6d_root = parsed["benchmark_6d_mondrian_conformal"]
        prim_gate = b6d_root["mondrian_physics_kinematic_gate"]
        sec_gate = b6d_root["mondrian_fold_consistent_tcn_gate"]

        prim_diff, prim_nonvac = _clean_recompute_mondrian_gate(
            z, sessions, pids, prim_gate,
            lambda _pid, m: z[f"mondrian_phys_regime__{m}"],
        )
        sec_diff, sec_nonvac = _clean_recompute_mondrian_gate(
            z, sessions, pids, sec_gate,
            lambda pid, m: z[f"mondrian_tcn_fold{pid:02d}_regime__{m}"],
        )

    m3b_macro_w = float(prim_gate["models"]["M3b_Fixed_HPSS_FS8"]["C5_unsplit_80pct"]["unstratified"]["patient_mean_width_bpm"])
    m3b_ch5_parity = abs(m3b_macro_w - CH5_M3B_C5_UNSPLIT_MACRO_WIDTH_BPM) < 1e-4

    passed = bool(
        schema_ok
        and disjoint_ok
        and phys_gate_mismatches == 0
        and prim_nonvac
        and prim_diff < 1e-10
        and sec_diff < 1e-10
        and m3b_ch5_parity
    )
    return {
        "passed": passed,
        "schema_ok": schema_ok,
        "disjoint_ok": disjoint_ok,
        "phys_gate_formula_mismatches": phys_gate_mismatches,
        "primary_all_folds_nonvacuous": prim_nonvac,
        "secondary_all_folds_nonvacuous": sec_nonvac,
        "primary_mondrian_max_diff": prim_diff,
        "secondary_mondrian_max_diff": sec_diff,
        "m3b_c5_unsplit_patient_macro_width_bpm": m3b_macro_w,
        "m3b_ch5_24p02_parity_ok": m3b_ch5_parity,
    }


def main() -> None:
    metrics = json.loads(STAGE6_JSON.read_text(encoding="utf-8"))
    sb, lin_op = _load_s73_probe(n_win=12)

    gates = {
        "gate1_immutability_and_cross_stage_parity": gate1_immutability_and_parity(metrics),
        "gate2_central_fd_gradients": gate2_central_fd_gradients(sb, lin_op),
        "gate3_invariance_wiener_and_causality": gate3_invariance_wiener_and_causality(sb, lin_op),
        "gate4_recompute_benchmark_6a": gate4_recompute_b6a(metrics),
        "gate5_recompute_benchmark_6b_pause_safety": gate5_recompute_b6b_and_pause_safety(metrics),
        "gate6_sentinel_benchmark_6c_zero_tax": gate6_sentinel_phantom_and_zero_tax(metrics),
        "gate7_mondrian_conformal_and_rfc8259": gate7_mondrian_conformal_and_rfc8259(metrics),
    }
    all_passed = all(g["passed"] for g in gates.values())
    out = {"schema_version": "stage6-godmode-audit-v2", "all_passed": all_passed, "gates": gates}

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, allow_nan=False)
        fh.write("\n")

    md_lines = ["# Stage 6 (`EXP-6`, `stage6-ai-rbm-v2`) Clean-Room Godmode Audit", "", f"**All 7 Gates Passed:** `{all_passed}`", ""]
    for gname, gres in gates.items():
        md_lines.append(f"- **`{gname}`**: `{'PASS' if gres['passed'] else 'FAIL'}` — `{json.dumps(gres)}`")
    AUDIT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[AUDIT-6] all_passed={all_passed}")
    for gname, gres in gates.items():
        print(f"  {gname}: {'PASS' if gres['passed'] else 'FAIL'}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
