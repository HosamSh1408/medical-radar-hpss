"""Automated pytest suite for Stage 6 (`EXP-6`, `stage6-ai-rbm-v2`: Physics-Guided AI & Switching HMM).

All tests are 100% self-contained and portable across both the full research workspace and
submission bundles (using synthetic signals for mathematical/gradient/invariance/causality/
regression checks without requiring raw Zenodo/Figshare corpora, and validating the sealed
Stage 6 JSON/audit contracts).
"""
from __future__ import annotations

import json

import numpy as np

from paper_workspace.src import config as C
from paper_workspace.src.demod import csd
from paper_workspace.src.filtering import autocorr_coarse, bandpass
from paper_workspace.src.hpss import mitigate_hpss
from thesis import diff_hmm_and_foils as D
from thesis import io_utils as IO
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import rbm_ai_models as AI
from thesis import viterbi_tracker as VT


def _make_synthetic_iq_windows(
    n_win: int = 12,
    seed: int = 20261011,
    with_burst: bool = True,
    rate_bpm: float = 46.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    wlen = int(C.WIN_SAMPLES)
    hop = int(C.UPDATE_S * C.FS_RADAR)
    n_tot = wlen + (n_win - 1) * hop
    t = np.arange(n_tot, dtype=np.float64) / float(C.FS_RADAR)
    d_resp = 0.0008 * np.sin(2.0 * np.pi * (float(rate_bpm) / 60.0) * t)
    d_rbm = np.zeros_like(t)
    if with_burst:
        burst = (t >= 16.0) & (t <= 24.0)
        d_rbm[burst] = 0.005 * rng.standard_normal(int(np.sum(burst)))
    z = np.exp(1j * (0.35 + 4.0 * np.pi * (d_resp + d_rbm) / C.LAMBDA_M))
    z += 0.01 * (rng.standard_normal(n_tot) + 1j * rng.standard_normal(n_tot))
    wins_bi = [z[k * hop : k * hop + wlen].real for k in range(n_win)]
    wins_bq = [z[k * hop : k * hop + wlen].imag for k in range(n_win)]
    wins_csd = [csd(bi, bq) for bi, bq in zip(wins_bi, wins_bq)]
    wins_raw = [bandpass(xc) for xc in wins_csd]
    return wins_bi, wins_bq, wins_csd, wins_raw


def test_stage6_kinematics_o2_scale_invariance_signed_arel_and_strict_causality() -> None:
    """Verify 12-feature kinematics obey O(2) x R_{>0} invariance, signed a_rel_log, and 0.0 causality."""
    wins_bi, wins_bq, wins_csd, wins_raw = _make_synthetic_iq_windows(n_win=12, with_burst=True)
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    v2s = [R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    rp = np.array([v["bank"]["r_p_win"] for v in v2s])
    rhf = np.array([v["bank"]["r_hf_win"] for v in v2s])
    rhff = np.stack([v["r_hf_frame"] for v in v2s], axis=0)
    lead = np.array([v["r_hf_lead"] for v in v2s])
    trail = np.array([v["r_hf_trail"] for v in v2s])
    rng = np.random.default_rng(13)
    phi6 = rng.uniform(-5.0, 0.0, size=(12, VT.BR_GRID_1BPM.size, 6))

    km0 = AI.extract_stage6_kinematic_features(wins_bi, wins_bq, rp, rhf, rhff, lead, trail, phi6)

    # Global O(2) rotation + reflection (I/Q swap) + positive scaling
    sc, th = 3.47, 1.29
    bi_rot = [sc * (np.cos(th) * bi - np.sin(th) * bq) for bi, bq in zip(wins_bi, wins_bq)]
    bq_rot = [sc * (np.sin(th) * bi + np.cos(th) * bq) for bi, bq in zip(wins_bi, wins_bq)]
    bi_swp = [sc * bq for bq in wins_bq]
    bq_swp = [sc * bi for bi in wins_bi]

    km_rot = AI.extract_stage6_kinematic_features(bi_rot, bq_rot, rp, rhf, rhff, lead, trail, phi6)
    km_swp = AI.extract_stage6_kinematic_features(bi_swp, bq_swp, rp, rhf, rhff, lead, trail, phi6)
    assert float(np.max(np.abs(km0["feats_12"] - km_rot["feats_12"]))) < 1e-11
    assert float(np.max(np.abs(km0["feats_12"] - km_swp["feats_12"]))) < 1e-11

    # Signed a_rel_log distinguishes amplitude surge (>0) from quiet-apnea amplitude drop (<0)
    bi_amp = [arr.copy() for arr in wins_bi]
    bq_amp = [arr.copy() for arr in wins_bq]
    bi_amp[8] *= 3.0; bq_amp[8] *= 3.0    # RBM surge
    bi_amp[10] *= 0.25; bq_amp[10] *= 0.25  # Quiet-pause drop
    km_amp = AI.extract_stage6_kinematic_features(bi_amp, bq_amp, rp, rhf, rhff, lead, trail, phi6)
    assert float(km_amp["a_rel_log"][8]) > 0.5
    assert float(km_amp["a_rel_log"][10]) < -0.5

    # Strict causality: perturbing windows >= 7 has 0.0 effect on features < 7
    bi_fut = [arr.copy() for arr in wins_bi]
    bq_fut = [arr.copy() for arr in wins_bq]
    for k in range(7, 12):
        bi_fut[k] *= 15.0
        bq_fut[k] *= 15.0
    km_fut = AI.extract_stage6_kinematic_features(bi_fut, bq_fut, rp, rhf, rhff, lead, trail, phi6)
    assert float(np.max(np.abs(km0["feats_12"][:7] - km_fut["feats_12"][:7]))) == 0.0


def test_neural_spec_mask_2dcnn_wiener_init_symmetry_and_fd_gradients() -> None:
    """Verify M10 Wiener init, tanh bound, O(2) invariance, masked phi_anchor, and <=1e-6 FD gradients."""
    wins_bi, wins_bq, wins_csd, wins_raw = _make_synthetic_iq_windows(n_win=8, with_burst=True)
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    v2s = [R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    U_sc = np.stack([v["bank"]["U_scales"] for v in v2s], axis=0)
    rpf = np.stack([v["bank"]["r_p_frame"] for v in v2s], axis=0)
    rhff = np.stack([v["r_hf_frame"] for v in v2s], axis=0)
    X_eq = np.stack([v["bank"]["X_band_eq"].ravel() for v in v2s], axis=0)
    x_fold = AI.build_folded_spec_input(U_sc, rpf, rhff)

    cnn0 = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=19)
    assert cnn0.n_params == 1097
    M_init, delta_init, phi_init, _ = cnn0.forward_mask_and_salience(x_fold, U_sc[:, 1], X_eq, lin_op)
    M_wiener = 1.0 / (1.0 + np.exp(-2.0 * U_sc[:, 1]))
    assert float(np.max(np.abs(delta_init))) == 0.0
    assert float(np.max(np.abs(M_init - M_wiener))) < 1e-12

    # O(2) reflection/rotation/scaling invariance on folded input & salience + smooth tanh bound
    fac = 2.91 * np.exp(1j * 1.44)
    v2s_rot = [
        R.extract_stage5v2_window_features(np.conj(fac * dr), np.conj(fac * xc), lin_op, lookahead=3)
        for dr, xc in zip(wins_raw, wins_csd)
    ]
    U_rot = np.stack([v["bank"]["U_scales"] for v in v2s_rot], axis=0)
    x_fold_rot = AI.build_folded_spec_input(
        U_rot,
        np.stack([v["bank"]["r_p_frame"] for v in v2s_rot], axis=0),
        np.stack([v["r_hf_frame"] for v in v2s_rot], axis=0),
    )
    rng = np.random.default_rng(23)
    p_probe = cnn0.pack_params() + 0.18 * rng.standard_normal(cnn0.n_params)
    cnn0.unpack_params(p_probe)
    _, df_a, phi_a, _ = cnn0.forward_mask_and_salience(x_fold, U_sc[:, 1], X_eq, lin_op)
    _, _, phi_b, _ = cnn0.forward_mask_and_salience(
        x_fold_rot, U_rot[:, 1], np.stack([v["bank"]["X_band_eq"].ravel() for v in v2s_rot], axis=0), lin_op
    )
    assert 0.1 < float(np.max(np.abs(df_a))) < 4.0
    assert float(np.max(np.abs(phi_a - phi_b))) < 1e-6

    # Recomputed CNN-masked phi_anchor output contract
    sb_min = {
        "x_folded": x_fold,
        "U_scales": U_sc,
        "r_p_frame": rpf,
        "r_hf_frame": rhff,
        "X_band_eq_flat": X_eq,
    }
    pred_out = cnn0.predict_session_salience_and_nls(sb_min, lin_op, compute_nls=True, compute_anchor=True)
    assert pred_out["phi_anchor"].shape == (8, VT.BR_GRID_1BPM.size)
    assert pred_out["dw_clean"].shape == (8, lin_op.sig_len)
    assert np.all(np.isfinite(pred_out["phi_anchor"]))

    # Central FD gradient check (both standalone phi_ch0 and anchored modes, with TV & Wiener reg)
    phi_fs = rng.uniform(-4.0, 0.0, size=(8, VT.BR_GRID_1BPM.size, 3))
    ref_bpm = rng.uniform(35.0, 65.0, size=8)
    t_phi = rng.uniform(-5.0, 0.0, size=(8, VT.BR_GRID_1BPM.size))
    eps = 1e-6

    for use_anch in (False, True):
        def _loss_fn(pv: np.ndarray, ua: bool = use_anch) -> tuple[float, np.ndarray]:
            cnn0.unpack_params(pv)
            l, g = cnn0.loss_and_grad_batch(
                x_fold, U_sc[:, 1], X_eq, phi_fs if ua else None, ref_bpm, lin_op,
                target_phi_ch0=t_phi, spec_weight=0.2, reg_delta=1e-2, tv_weight=2e-2,
                use_anchor_in_loss=ua, salience_beta=2.0,
            )
            return l, np.concatenate([g[k].ravel() for k in cnn0.param_keys])

        _, g_ana = _loss_fn(p_probe)
        max_err = 0.0
        for j in rng.choice(p_probe.size, size=32, replace=False):
            dv = np.zeros_like(p_probe); dv[j] = eps
            fd = (_loss_fn(p_probe + dv)[0] - _loss_fn(p_probe - dv)[0]) / (2.0 * eps)
            max_err = max(max_err, abs(g_ana[j] - fd) / max(1.0, abs(fd)))
        assert max_err < 1e-6


def test_m10_no_2f_harmonic_doubling_on_clean_50bpm() -> None:
    """Regression: bounded tanh + Wiener/TV reg standalone M10 prevents 2f doubling on clean 50 bpm."""
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    _, _, wins_csd_cl, wins_raw_cl = _make_synthetic_iq_windows(n_win=8, seed=501, with_burst=False, rate_bpm=50.0)
    _, _, wins_csd_rb, wins_raw_rb = _make_synthetic_iq_windows(n_win=8, seed=502, with_burst=True, rate_bpm=50.0)

    def _pack(csds: list[np.ndarray], raws: list[np.ndarray]) -> dict[str, np.ndarray]:
        v2s = [R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3) for dr, xc in zip(raws, csds)]
        u_sc = np.stack([v["bank"]["U_scales"] for v in v2s], axis=0)
        rpf = np.stack([v["bank"]["r_p_frame"] for v in v2s], axis=0)
        rhff = np.stack([v["r_hf_frame"] for v in v2s], axis=0)
        xeq = np.stack([v["bank"]["X_band_eq"].ravel() for v in v2s], axis=0)
        xf = AI.build_folded_spec_input(u_sc, rpf, rhff)
        return {
            "x_folded": xf,
            "U_scales": u_sc,
            "U_2": u_sc[:, 1],
            "r_p_frame": rpf,
            "r_hf_frame": rhff,
            "X_band_eq_flat": xeq,
            "ref_bpm": np.full(len(raws), 50.0, dtype=np.float64),
        }

    cl_d = _pack(wins_csd_cl, wins_raw_cl)
    rb_d = _pack(wins_csd_rb, wins_raw_rb)
    tr_d = {
        k: np.concatenate([cl_d[k], rb_d[k]], axis=0)
        for k in ("x_folded", "U_2", "X_band_eq_flat", "ref_bpm")
    }
    cnn = AI.NeuralSpecMask2DCNN(hidden_channels=8, seed=501)
    cnn.fit_minibatch(
        tr_d, lin_op, val_data=None, lr=2e-3, batch_size=8, max_epochs=5,
        reg_delta=1e-2, tv_weight=2e-2, use_anchor_in_loss=False, salience_beta=2.0,
    )
    out_cl = cnn.predict_session_salience_and_nls(cl_d, lin_op, compute_nls=True, compute_anchor=True)
    rmse_clean_50 = float(np.sqrt(np.mean((out_cl["est_nls"] - 50.0) ** 2)))
    assert rmse_clean_50 < 1.0, f"2f harmonic explosion detected on clean 50 bpm: RMSE={rmse_clean_50:.3f} bpm"


def test_causal_rbm_tcn_causality_and_fd_gradients() -> None:
    """Verify M11c CausalRBMTCN strict 0.0 causality and <=1e-6 central FD gradients."""
    rng = np.random.default_rng(31)
    tcn = AI.CausalRBMTCN(in_dim=12, channels=8, dilations=(1, 2, 4), seed=31)
    x = rng.standard_normal((16, 12))
    x_fut = x.copy()
    x_fut[9:] += 25.0
    p0 = tcn.predict_proba_session(x)
    pf = tcn.predict_proba_session(x_fut)
    assert float(np.max(np.abs(p0[:9] - pf[:9]))) == 0.0

    y = rng.integers(0, 2, size=16).astype(np.float64)
    sw = rng.uniform(0.5, 3.0, size=16)
    vp = np.array([i % 3 == 0 for i in range(16)], dtype=bool)
    vnp = ~vp
    pv = tcn.pack_params()

    for lam_p in (0.0, 12.0):
        def _fn(vec: np.ndarray, lp: float = lam_p) -> tuple[float, np.ndarray]:
            tcn.unpack_params(vec)
            l, g = tcn.loss_and_grad([(x, y, sw, vp, vnp)], weight_decay=1e-3, pause_safety_weight=lp)
            return l, np.concatenate([g[k].ravel() for k in tcn.param_keys])

        _, g_ana = _fn(pv)
        eps = 1e-6
        max_err = 0.0
        for j in range(pv.size):
            dv = np.zeros_like(pv); dv[j] = eps
            fd = (_fn(pv + dv)[0] - _fn(pv - dv)[0]) / (2.0 * eps)
            max_err = max(max_err, abs(g_ana[j] - fd) / max(1.0, abs(fd)))
        assert max_err < 1e-6


def test_switching_rbm_hmm_219state_bptt_fd_gradients_causality_and_3state_separation() -> None:
    """Verify 30p M12 BPTT FD gradients, batch parity, causality, passivity, and signed 3-state separation."""
    wins_bi, wins_bq, wins_csd, wins_raw = _make_synthetic_iq_windows(n_win=12, with_burst=False)
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    v2s = [R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    rp = np.array([v["bank"]["r_p_win"] for v in v2s])
    rhf = np.array([v["bank"]["r_hf_win"] for v in v2s])
    rhff = np.stack([v["r_hf_frame"] for v in v2s], axis=0)
    lead = np.array([v["r_hf_lead"] for v in v2s])
    trail = np.array([v["r_hf_trail"] for v in v2s])
    rng = np.random.default_rng(43)
    phi6 = rng.uniform(-4.0, 0.0, size=(12, VT.BR_GRID_1BPM.size, 6))
    km = AI.extract_stage6_kinematic_features(wins_bi, wins_bq, rp, rhf, rhff, lead, trail, phi6)

    sb_clean = {
        "C_pos": np.stack([v["C_pos"] for v in v2s], axis=0),
        "C_neg": np.stack([v["C_neg"] for v in v2s], axis=0),
        "r_hf_frame": rhff,
        "r_hf_win_seq": rhf,
        "r_p_win_seq": rp,
        "d_arc_seq": km["d_arc"],
        "r_lf_drift_seq": km["r_lf_drift"],
        "a_rel_log_seq": km["a_rel_log"],
        "phi_h0_fs": phi6[:, :, list(R.D.FILTERSAFE_CH_IDX)],
        "ref_seq": rng.uniform(40.0, 55.0, size=12),
        "valid_mask": np.array([i != 5 for i in range(12)], dtype=bool),
        "reg_target": rng.integers(0, 3, size=12, dtype=np.intp),
        "reg_weight": rng.uniform(0.0, 2.0, size=12),
    }

    # Probe activating all 6 signed deadzone features (RBM surge at idx 2, Quiet-Pause drop at idx 6)
    sb_fd = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sb_clean.items()}
    sb_fd["r_hf_win_seq"][2] = 0.12
    sb_fd["d_arc_seq"][2] = 0.55
    sb_fd["r_lf_drift_seq"][2] = 0.45
    sb_fd["a_rel_log_seq"][2] = 0.50
    sb_fd["r_p_win_seq"][2] = 0.45
    sb_fd["a_rel_log_seq"][6] = -0.45
    sb_fd["r_p_win_seq"][6] = 0.48

    dz = AI.extract_deadzone_regime_features(sb_fd)
    assert dz.shape == (12, 6)
    assert float(dz[2, 3]) > 0.0 and float(dz[2, 5]) == 0.0   # RBM surge activates dz_arel_pos only
    assert float(dz[6, 5]) > 0.0 and float(dz[6, 3]) == 0.0   # Quiet pause drop activates dz_arel_neg only

    for semi_sup in (False, True):
        mdl = AI.SwitchingRBMHMM(semi_supervised=semi_sup)
        assert mdl.n_params == 30
        pv = mdl.params.copy()
        _, g_ana = mdl.loss_and_grad(pv, [sb_fd], lin_op)
        eps = 1e-6
        max_err = 0.0
        for j in range(pv.size):
            dv = np.zeros_like(pv); dv[j] = eps
            fd = (mdl.loss_and_grad(pv + dv, [sb_fd], lin_op)[0] - mdl.loss_and_grad(pv - dv, [sb_fd], lin_op)[0]) / (2.0 * eps)
            max_err = max(max_err, abs(g_ana[j] - fd) / max(1.0, abs(fd)))
        assert max_err < 1e-6

    # Batched vs. sequential BPTT exact parity
    sb_short = {k: v[:8] for k, v in sb_fd.items()}
    mdl = AI.SwitchingRBMHMM(semi_supervised=True)
    l_seq, g_seq = mdl.loss_and_grad(mdl.params, [sb_fd, sb_short], lin_op)
    b_pack = AI.prepare_switching_batch([sb_fd, sb_short], semi_supervised=True)
    l_bat, g_bat = mdl.batch_loss_and_grad(mdl.params, b_pack, lin_op)
    assert max(abs(l_seq - l_bat), float(np.max(np.abs(g_seq - g_bat)))) < 1e-12

    # Clean passivity & strict causality
    pr0 = mdl.predict_session(sb_clean, lin_op)
    assert float(np.min(pr0["p_clean"])) > 0.90
    sb_fut = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sb_clean.items()}
    sb_fut["r_hf_win_seq"][7:] = 0.85
    sb_fut["r_hf_frame"][7:] = 0.85
    sb_fut["d_arc_seq"][7:] = 1.2
    pr_f = mdl.predict_session(sb_fut, lin_op)
    assert float(np.max(np.abs(pr0["est_mmse"][:7] - pr_f["est_mmse"][:7]))) < 1e-12
    assert float(np.max(np.abs(pr0["p_rbm"][:7] - pr_f["p_rbm"][:7]))) < 1e-12

    # 3-state non-collapsed separation probe: Clean vs Quiet-Pause drop vs Active-RBM surge
    sb_3s = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sb_clean.items()}
    sb_3s["r_p_win_seq"][4:7] = 0.52
    sb_3s["a_rel_log_seq"][4:7] = -0.55
    sb_3s["r_hf_win_seq"][8:11] = 0.20
    sb_3s["d_arc_seq"][8:11] = 0.65
    sb_3s["a_rel_log_seq"][8:11] = 0.65
    pr_3s = mdl.predict_session(sb_3s, lin_op)
    assert float(np.mean(pr_3s["p_clean"][:3])) > 0.90
    assert float(np.mean(pr_3s["p_pause"][5:7])) > 0.25
    assert float(np.mean(pr_3s["p_pause"][5:7])) > float(np.mean(pr_3s["p_rbm"][5:7]))
    assert float(np.mean(pr_3s["p_rbm"][9:11])) > 0.25
    assert float(np.mean(pr_3s["p_rbm"][9:11])) > float(np.mean(pr_3s["p_pause"][9:11]))


def test_mondrian_hierarchical_conformal_finite_k_clipped_and_fold_maps() -> None:
    """Verify Mondrian C5 & C5_prod non-vacuity, [18, 90] clipped widths, and fold_regime_maps."""
    sessions = IO.get_cohort_sessions("pool30_sync", include_zero_valid=False)
    folds = list(IO.iter_lopo_folds("pool30_sync"))
    rng = np.random.default_rng(99)
    ref_valid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rbm_map: dict[str, np.ndarray] = {}
    preds_m: dict[str, np.ndarray] = {}
    sds_m: dict[str, np.ndarray] = {}

    for m in sessions:
        nw = 200
        y = np.full(nw, 24.0, dtype=np.float64)  # near lower bound so [18, 90] clipping is exercised
        vv = np.ones(nw, dtype=bool)
        is_rbm = np.zeros(nw, dtype=bool)
        is_rbm[50:100] = True
        sd = np.where(is_rbm, 4.0, 1.2)
        noise = np.where(is_rbm, 6.0, 1.0) * rng.standard_normal(nw)
        ref_valid[m] = (y, vv)
        rbm_map[m] = is_rbm
        preds_m[m] = np.clip(y + noise, 18.0, 90.0)
        sds_m[m] = sd

    res_static = AI.evaluate_mondrian_rbm_conformal(
        "pool30_sync", {"SynthHMM": (preds_m, sds_m)}, ref_valid,
        causal_rbm_regime_map=rbm_map, alpha=0.20, clip_bounds_bpm=(18.0, 90.0),
    )
    fold_maps = {int(f.patient_id): rbm_map for f in folds}
    res_fold = AI.evaluate_mondrian_rbm_conformal(
        "pool30_sync", {"SynthHMM": (preds_m, sds_m)}, ref_valid,
        fold_regime_maps=fold_maps, alpha=0.20, clip_bounds_bpm=(18.0, 90.0),
    )
    assert res_static["uses_fold_regime_maps"] is False
    assert res_fold["uses_fold_regime_maps"] is True

    for var in ("C5_unsplit_80pct", "C5_prod_80pct"):
        block = res_static["models"]["SynthHMM"][var]
        block_f = res_fold["models"]["SynthHMM"][var]
        assert block["mondrian"]["all_folds_nonvacuous_clean"] is True
        assert block["mondrian"]["all_folds_nonvacuous_rbm"] is True
        assert block["mondrian"]["active_rbm_stratum"]["mean_width_bpm"] > block["mondrian"]["clean_stratum"]["mean_width_bpm"]
        assert block["mondrian"]["active_rbm_stratum"]["coverage_pooled"] > block["unstratified"]["active_rbm_stratum"]["coverage_pooled"]
        # [18, 90] physical clipping reduces width while preserving identical coverage
        assert block["mondrian"]["active_rbm_stratum"]["mean_width_clipped_bpm"] < block["mondrian"]["active_rbm_stratum"]["mean_width_bpm"]
        assert abs(block["mondrian"]["overall"]["coverage_clipped_pooled"] - block["mondrian"]["overall"]["coverage_pooled"]) < 1e-12
        assert abs(block["mondrian"]["patient_mean_width_bpm"] - block_f["mondrian"]["patient_mean_width_bpm"]) < 1e-12
        assert abs(block["mondrian"]["patient_mean_width_clipped_bpm"] - block_f["mondrian"]["patient_mean_width_clipped_bpm"]) < 1e-12


def test_references_bib_and_frozen_manifests_intact() -> None:
    """Verify frozen seed_references.bib stays 71/71 and manuscript/references.bib has DOI-verified AI cites."""
    seed_txt = (IO.BUNDLE_DIR / "seed_references.bib").read_text(encoding="utf-8")
    seed_count = sum(1 for ln in seed_txt.splitlines() if ln.lstrip().startswith("@"))
    assert seed_count == 71

    bib_txt = (IO.ROOT / "manuscript" / "references.bib").read_text(encoding="utf-8")
    bib_count = sum(1 for ln in bib_txt.splitlines() if ln.lstrip().startswith("@"))
    assert bib_count >= 75
    for key, doi in (
        ("vovk2005algorithmic", "10.1007/b106715"),
        ("ghahramani2000variational", "10.1162/089976600300015619"),
        ("wang2018supervised", "10.1109/TASLP.2018.2842159"),
        ("bai2018empirical", "10.48550/arXiv.1803.01271"),
        ("jansson2017singing", "10.5281/zenodo.1414934"),
    ):
        assert key in bib_txt and doi in bib_txt


def test_stage6_metrics_json_and_cleanroom_audit_gates() -> None:
    """Verify sealed Stage 6 v2 JSON, 7/7 clean-room audit gates, signed a_rel_log, Pareto sweep,
    non-collapsed M12b Quiet-Pause, no-2f M10a phantom, and 0-param Mondrian + [18, 90] widths."""
    m6_path = IO.BUNDLE_DIR / "metrics_stage6_ai_rbm.json"
    a6_path = IO.AUDIT_DIR / "stage6_godmode_audit.json"
    m5_path = IO.BUNDLE_DIR / "metrics_stage5_rbm.json"
    assert m6_path.exists(), f"Missing {m6_path}"
    assert a6_path.exists(), f"Missing {a6_path}"

    m6 = json.loads(m6_path.read_text(encoding="utf-8"))
    a6 = json.loads(a6_path.read_text(encoding="utf-8"))
    m5 = json.loads(m5_path.read_text(encoding="utf-8"))

    assert m6["schema_version"] == "stage6-ai-rbm-v2"
    assert a6["schema_version"] == "stage6-godmode-audit-v2"
    assert a6["all_passed"] is True
    assert len(a6["gates"]) == 7

    pc = m6["exact_parameter_counts"]
    assert pc["M10_2DCNN"] == 1097
    assert pc["M10_plus_FS8"] == 1105
    assert pc["M11c_CausalRBMTCN"] == AI.CausalRBMTCN(in_dim=12, channels=16).n_params == 2577
    assert pc["M12_SwitchingRBMHMM"] == 30

    # Stage 5v2 anchor parity & paired_vs_M3 presence
    s5_all = m5["benchmark_5a_stratified_nicu_lopo"]["strata"]["all_valid"]["br_1hz_30s"]["methods"]
    s6_all_blk = m6["benchmark_6a_ai_vs_physics_lopo"]["strata"]["all_valid"]["br_1hz_30s"]
    s6_all = s6_all_blk["methods"]
    assert "paired_vs_M3_Fixed_HPSS_NLS" in s6_all_blk
    for k in ("M3_Fixed_HPSS_NLS", "M3b_Fixed_HPSS_FS8", "M6_Joint_DiffMSHPSS_Coasting_FS14", "M9_Unified_FrameDoppler_Agile_DZCoast14"):
        assert abs(float(s6_all[k]["rmse_sess"]) - float(s5_all[k]["rmse_sess"])) < 1e-10

    # Benchmark 6B: signed a_rel_log beats abs, inner-val Pareto sweep, pause safety, non-collapsed M12b pause
    b6b = m6["benchmark_6b_supervised_detectors"]
    det_q = b6b["tasks"]["Active_RBM_ge20pct_vs_Clinical_Quiet"]["detectors"]
    det_p = b6b["tasks"]["Active_RBM_ge20pct_vs_Quiet_Apnea_Pause_gt5s"]["detectors"]
    assert float(det_q["a_rel_log_signed"]["auroc"]) > float(det_q["a_rel_log_abs"]["auroc"]) + 0.05
    assert float(det_p["a_rel_log_signed"]["auroc"]) > float(det_p["a_rel_log_abs"]["auroc"]) + 0.05
    assert float(det_q["M11c_ApneaSafe_TCN_RBM"]["auroc"]) > float(det_q["r_P_x_r_hf_product"]["auroc"])

    triage_raw = b6b["three_state_pause_safety"]["M11c_CausalSeq_TCN_RBM"]
    triage_safe = b6b["three_state_pause_safety"]["M11c_ApneaSafe_TCN_RBM"]
    triage_dec = b6b["three_state_pause_safety"]["Decoupled_U6b_ApneaSafe_TCN"]
    assert float(triage_safe["pause_rejection_ratio_80pct_pooled"]) < float(triage_raw["pause_rejection_ratio_80pct_pooled"])
    assert float(triage_dec["pause_rejection_ratio_80pct_pooled"]) <= 1.15
    assert float(triage_dec["pause_rejection_ratio_80pct_within_sess"]) <= 1.15
    assert bool(triage_dec["apnea_pause_safe_at_80pct_pooled"]) is True
    assert bool(triage_dec["apnea_pause_safe_at_80pct_within_sess"]) is True

    pareto = b6b["apnea_safe_pareto_curve"]
    assert [float(r["lambda_pause"]) for r in pareto] == [0.0, 2.0, 5.0, 12.0, 25.0]
    assert float(pareto[-1]["pause_rejection_ratio_80pct_pooled"]) < float(pareto[0]["pause_rejection_ratio_80pct_pooled"])
    assert len(b6b["inner_lopo_selection"]["m11c_selected_lambda_by_fold"]) == 11

    reg_s = b6b["switching_hmm_regime_summary"]
    assert float(reg_s["Quiet_Pause_gt5s_Valid"]["mean_p_pause"]) > 0.05
    assert float(reg_s["Quiet_Pause_gt5s_Valid"]["mean_p_pause"]) > float(reg_s["Clean_MinMove_Valid"]["mean_p_pause"])

    # Benchmark 6C: zero clean-phantom tax on M12 & no 2f harmonic explosion on M10a/M10b
    clean_p = m6["benchmark_6c_phantom_transfer"]["clean_phantom_zero_touch_rmse_bpm"]
    assert float(clean_p["M12a_SwitchingHMM_Unsup"]) < 0.06
    assert float(clean_p["M12b_SwitchingHMM_SemiSup"]) < 0.06
    assert float(clean_p["M10a_NeuralSpecMask_2DCNN_LOPO"]) < 1.0
    assert float(clean_p["M10b_PhysAug_NeuralMask_2DCNN"]) < 1.0

    # Benchmark 6D: 0-parameter primary Mondrian gate + [18, 90] clipped widths + Ch. 5 M3b parity
    b6d = m6["benchmark_6d_mondrian_conformal"]
    assert b6d["primary_gate"] == "mondrian_physics_kinematic_gate"
    prim = b6d["mondrian_physics_kinematic_gate"]["models"]
    m3b_un = prim["M3b_Fixed_HPSS_FS8"]["C5_unsplit_80pct"]["unstratified"]
    assert abs(float(m3b_un["patient_mean_width_bpm"]) - 24.015987) < 1e-4
    m12b_m = prim["M12b_SwitchingHMM_SemiSup"]["C5_prod_80pct"]["mondrian"]
    assert m12b_m["all_folds_nonvacuous_clean"] is True
    assert m12b_m["all_folds_nonvacuous_rbm"] is True
    assert float(m12b_m["active_rbm_stratum"]["mean_width_clipped_bpm"]) <= float(m12b_m["active_rbm_stratum"]["mean_width_bpm"])
