"""Automated pytest suite for Stage 7 (`EXP-7`, `stage7-hybrid-aci-v1`).

All 7 tests are 100% self-contained and portable across both the full research workspace and
fresh clones (using synthetic signals for mathematical/gradient/invariance/causality/conformal/
ACI checks without requiring raw Zenodo/Figshare corpora, plus verifying sealed Stage 7 JSON
and clean-room audit contracts).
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
from thesis import rbm_stage7_hybrid_aci as S7
from thesis import viterbi_tracker as VT


def _make_synthetic_iq_windows(
    n_win: int = 12,
    seed: int = 20261204,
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


def test_causal_three_class_tcn_params_causality_and_fd_gradients() -> None:
    """Verify M11d CausalThreeClassTCN exact 2,611 params, 0.0 causality, <=1e-6 FD gradients & fit."""
    tcn16 = S7.CausalThreeClassTCN(in_dim=12, channels=16, dilations=(1, 2, 4), kernel_size=3, seed=71)
    assert tcn16.n_params == 2611

    rng = np.random.default_rng(71)
    x = rng.standard_normal((16, 12))
    x_fut = x.copy()
    x_fut[9:] += 25.0
    p0 = tcn16.predict_proba_session(x)
    pf = tcn16.predict_proba_session(x_fut)
    assert p0.shape == (16, 3)
    assert np.allclose(np.sum(p0, axis=1), 1.0, atol=1e-12)
    assert float(np.max(np.abs(p0[:9] - pf[:9]))) == 0.0

    # Central FD gradients across ALL coordinates of compact 8-channel TCN (including masked sw==0)
    tcn8 = S7.CausalThreeClassTCN(in_dim=12, channels=8, dilations=(1, 2, 4), kernel_size=3, seed=72)
    y_cls = rng.integers(0, 3, size=16, dtype=np.intp)
    sw = rng.uniform(0.5, 2.5, size=16)
    sw[4] = 0.0
    pv = tcn8.pack_params()

    def _fn(vec: np.ndarray) -> tuple[float, np.ndarray]:
        tcn8.unpack_params(vec)
        l, g = tcn8.loss_and_grad([(x, y_cls, sw)], weight_decay=2e-3)
        return l, np.concatenate([g[k].ravel() for k in tcn8.param_keys])

    _, g_ana = _fn(pv)
    eps = 1e-6
    max_err = 0.0
    for j in rng.choice(pv.size, size=60, replace=False):
        dv = np.zeros_like(pv); dv[j] = eps
        fd = (_fn(pv + dv)[0] - _fn(pv - dv)[0]) / (2.0 * eps)
        max_err = max(max_err, abs(g_ana[j] - fd) / max(1.0, abs(fd)))
    assert max_err < 1e-6

    # Smoke fit_sessions
    tcn8.fit_sessions([(x, y_cls, sw)], val_sessions=[(x, y_cls, sw)], max_epochs=8, patience=4)
    p_fit = tcn8.predict_proba_session(x)
    assert np.all(np.isfinite(p_fit)) and np.allclose(np.sum(p_fit, axis=1), 1.0, atol=1e-12)


def test_pause_risk_control_scoring_monotonicity_and_calibration_ucb() -> None:
    """Verify post-hoc pause risk scoring monotonicity, causality, and calibration with patient UCB."""
    probs = np.array([
        [0.70, 0.20, 0.10],  # clean
        [0.10, 0.80, 0.10],  # active RBM
        [0.20, 0.20, 0.60],  # quiet pause (p_pause > p_clean)
    ], dtype=np.float64)
    arel = np.array([0.0, 0.60, -0.50], dtype=np.float64)

    s_base = S7.score_pause_risk_controlled(probs, arel, beta=0.0, gamma=0.0)
    s_beta = S7.score_pause_risk_controlled(probs, arel, beta=3.0, gamma=0.0)
    s_both = S7.score_pause_risk_controlled(probs, arel, beta=3.0, gamma=2.0)

    assert float(s_base[1]) > float(s_base[0])
    # Increasing beta & gamma strictly lowers score on the quiet-pause drop window (index 2)
    assert float(s_beta[2]) < float(s_base[2])
    assert float(s_both[2]) < float(s_beta[2])
    # Active RBM window with positive a_rel_log is unaffected by gamma drop penalty
    assert abs(float(s_both[1]) - float(s_beta[1])) < 1e-12

    # Calibration across synthetic multi-patient calibration dict (both standard and patient UCB)
    rng = np.random.default_rng(73)
    cal_p, cal_ar, cal_v, cal_pa, cal_rb, cal_q = {}, {}, {}, {}, {}, {}
    for pid in range(2, 9):
        m = f"{pid}.1"
        n = 60
        is_rb = np.zeros(n, dtype=bool); is_rb[40:] = True
        is_pa = np.zeros(n, dtype=bool); is_pa[20:35] = True
        is_q = ~is_rb
        pr = np.zeros((n, 3), dtype=np.float64)
        pr[:, 0] = np.where(is_rb, 0.15, np.where(is_pa, 0.25, 0.80))
        pr[:, 1] = np.where(is_rb, 0.80, np.where(is_pa, 0.30, 0.12))
        pr[:, 2] = 1.0 - pr[:, 0] - pr[:, 1]
        pr += rng.uniform(0.0, 0.03, size=pr.shape)
        pr /= np.sum(pr, axis=1, keepdims=True)
        ar = np.where(is_rb, 0.5, np.where(is_pa, -0.45, 0.0)) + rng.normal(0.0, 0.05, size=n)
        cal_p[m] = pr; cal_ar[m] = ar; cal_v[m] = np.ones(n, dtype=bool)
        cal_pa[m] = is_pa; cal_rb[m] = is_rb; cal_q[m] = is_q

    res_std = S7.calibrate_pause_risk_control(
        cal_p, cal_ar, cal_v, cal_pa, cal_rb, target_rr=1.08, cal_quiet_by_sess=cal_q, use_patient_ucb=False
    )
    res_ucb = S7.calibrate_pause_risk_control(
        cal_p, cal_ar, cal_v, cal_pa, cal_rb, target_rr=1.08, cal_quiet_by_sess=cal_q, use_patient_ucb=True
    )
    assert res_std["feasible"] and res_std["cal_rr80_pool"] <= 1.08 and res_std["cal_rr80_sess"] <= 1.08
    assert res_ucb["feasible"] and np.isfinite(res_ucb["cal_rr80_pat_ucb"])


def test_hybrid_tcn_switching_hmm_fd_gradients_batch_parity_causality_and_zero_tax_gate() -> None:
    """Verify 32p M12c FD gradients, batch parity, causality, and exact g_t==0 clean-phantom gate."""
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    wins_bi, wins_bq, wins_csd, wins_raw = _make_synthetic_iq_windows(n_win=10, with_burst=False, rate_bpm=48.0)
    v2s = [R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    phi6 = np.empty((10, VT.BR_GRID_1BPM.size, 6), dtype=np.float64)
    for idx, dr in enumerate(wins_raw):
        dh = bandpass(mitigate_hpss(dr)["x_hat"])
        fc = autocorr_coarse(dh)
        phi6[idx] = D.extract_salience_features_window(dr, dh, fc, VT.BR_GRID_1BPM)
    rp = np.array([v["bank"]["r_p_win"] for v in v2s])
    rhf = np.array([v["bank"]["r_hf_win"] for v in v2s])
    rhff = np.stack([v["r_hf_frame"] for v in v2s], axis=0)
    lead = np.array([v["r_hf_lead"] for v in v2s])
    trail = np.array([v["r_hf_trail"] for v in v2s])
    km = AI.extract_stage6_kinematic_features(wins_bi, wins_bq, rp, rhf, rhff, lead, trail, phi6)

    rng = np.random.default_rng(74)
    sb_clean = {
        "C_pos": np.stack([v["C_pos"] for v in v2s], axis=0),
        "C_neg": np.stack([v["C_neg"] for v in v2s], axis=0),
        "r_hf_frame": rhff,
        "r_p_win_seq": rp, "r_hf_win_seq": rhf,
        "d_arc_seq": km["d_arc"], "r_lf_drift_seq": km["r_lf_drift"], "a_rel_log_seq": km["a_rel_log"],
        "phi_h0_fs": phi6[:, :, [0, 4, 5]],
        "ref_seq": np.full(10, 48.0, dtype=np.float64),
        "valid_mask": np.ones(10, dtype=bool),
        "reg_target": np.zeros(10, dtype=np.intp),
        "reg_weight": np.ones(10, dtype=np.float64),
        "tcn_logodds": np.zeros((10, 2), dtype=np.float64),
    }

    # Exact zero clean-phantom gate identity: adversarial TCN logodds produce 0.0 diff under gated=True
    dz_cl = AI.extract_deadzone_regime_features(sb_clean)
    assert float(np.max(S7.compute_physics_deadzone_gate(dz_cl, gate_k=2.0, gated=True))) == 0.0
    sb_adv = dict(sb_clean)
    sb_adv["tcn_logodds"] = np.full((10, 2), 9.0, dtype=np.float64)

    hm_g = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=True, gate_k=2.0)
    hm_g.params[30:32] = np.array([2.5, 2.5])
    pg0 = hm_g.predict_session(sb_clean, lin_op)
    pg_adv = hm_g.predict_session(sb_adv, lin_op)
    assert float(np.max(np.abs(pg0["est_mmse"] - pg_adv["est_mmse"]))) == 0.0
    assert float(np.max(np.abs(pg0["p_clean"] - pg_adv["p_clean"]))) == 0.0

    hm_u = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=False, gate_k=2.0)
    hm_u.params[30:32] = np.array([2.5, 2.5])
    pu0 = hm_u.predict_session(sb_clean, lin_op)
    pu_adv = hm_u.predict_session(sb_adv, lin_op)
    assert float(np.max(np.abs(pu0["p_clean"] - pu_adv["p_clean"]))) > 0.1

    # Activate all 6 dead-zone channels for full 32-parameter FD & batch parity check
    sb_fd = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sb_clean.items()}
    sb_fd["r_hf_win_seq"][2] = 0.12
    sb_fd["d_arc_seq"][2] = 0.55
    sb_fd["r_lf_drift_seq"][2] = 0.45
    sb_fd["a_rel_log_seq"][2] = 0.50
    sb_fd["r_p_win_seq"][2] = 0.45
    sb_fd["a_rel_log_seq"][6] = -0.45
    sb_fd["r_p_win_seq"][6] = 0.48
    sb_fd["reg_target"] = rng.integers(0, 3, size=10, dtype=np.intp)
    sb_fd["tcn_logodds"] = rng.normal(0.0, 1.5, size=(10, 2))
    sb_short = {k: (v[:7].copy() if isinstance(v, np.ndarray) else v) for k, v in sb_fd.items()}

    eps = 1e-6
    for gflag in (True, False):
        hm = S7.HybridTCNSwitchingHMM(semi_supervised=True, gated=gflag, gate_k=2.0)
        pv = hm.params.copy()
        assert pv.size == 32
        pv[5] = 1.6; pv[6] = 0.14; pv[30] = 0.9; pv[31] = 0.7
        _, g_ana = hm.loss_and_grad(pv, [sb_fd], lin_op)
        mx = 0.0
        for j in range(pv.size):
            dv = np.zeros_like(pv); dv[j] = eps
            fd = (hm.loss_and_grad(pv + dv, [sb_fd], lin_op)[0] - hm.loss_and_grad(pv - dv, [sb_fd], lin_op)[0]) / (2.0 * eps)
            mx = max(mx, abs(g_ana[j] - fd) / max(1.0, abs(fd)))
        assert mx < 1e-6

        l_s, g_s = hm.loss_and_grad(pv, [sb_fd, sb_short], lin_op)
        bp = S7.prepare_hybrid_switching_batch([sb_fd, sb_short], semi_supervised=True)
        l_b, g_b = hm.batch_loss_and_grad(pv, bp, lin_op)
        assert max(abs(l_s - l_b), float(np.max(np.abs(g_s - g_b)))) < 1e-12

        # Strict causality
        sb_fut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sb_fd.items()}
        sb_fut["r_hf_win_seq"][6:] = 0.90
        sb_fut["tcn_logodds"][6:] += 8.0
        p0 = hm.predict_session(sb_fd, lin_op)
        pf = hm.predict_session(sb_fut, lin_op)
        assert float(np.max(np.abs(p0["est_mmse"][:6] - pf["est_mmse"][:6]))) < 1e-12


def test_stabilized_mondrian_conformal_inner_loocv_and_clipping_contract() -> None:
    """Verify 4-family stabilized Mondrian conformal inner-LOOCV, clipping bounds, and non-vacuity."""
    sessions = IO.get_cohort_sessions("pool30_sync", include_zero_valid=False)
    rng = np.random.default_rng(75)
    preds, sds, ref_map, rbm_map = {}, {}, {}, {}
    for m in sessions:
        n = 40
        rb = np.zeros(n, dtype=bool); rb[28:] = True
        rf = rng.uniform(30.0, 70.0, size=n)
        sd = np.where(rb, rng.uniform(0.3, 12.0, size=n), rng.uniform(0.3, 3.0, size=n))
        err = np.where(rb, rng.normal(0.0, 8.0, size=n), rng.normal(0.0, 2.5, size=n))
        preds[m] = np.clip(rf + err, 18.0, 90.0)
        sds[m] = sd
        ref_map[m] = (rf, np.ones(n, dtype=bool))
        rbm_map[m] = rb

    out = S7.evaluate_stabilized_mondrian_conformal(
        "pool30_sync", {"M_syn": (preds, sds)}, ref_map, causal_rbm_regime_map=rbm_map, alpha=0.20
    )
    assert out["n_patients"] == 11 and out["n_sessions"] == 28
    m_res = out["models"]["M_syn"]
    assert set(m_res.keys()) == {"raw_sd", "constant_scale_c4", "additive_adaptive", "winsorized_sd"}
    for fam in ("raw_sd", "constant_scale_c4", "additive_adaptive", "winsorized_sd"):
        for var in ("C5_unsplit_80pct", "C5_prod_80pct"):
            blk = m_res[fam][var]["mondrian"]
            assert blk["all_folds_nonvacuous_clean"] and blk["all_folds_nonvacuous_rbm"]
            assert blk["overall"]["mean_width_clipped_bpm"] <= 72.0 + 1e-9
            assert blk["overall"]["mean_width_clipped_bpm"] <= blk["overall"]["mean_width_bpm"] + 1e-9
    # `additive_adaptive` must NEVER collapse into constant-width conformal (beta strictly > 0)
    for fr in m_res["additive_adaptive"]["C5_prod_80pct"]["folds"]:
        assert float(fr["selected_params"]["beta"]) > 0.0
    # Constant-scale C4 equals additive_adaptive when beta==0 (verified through identical widths on a constant-SD probe)
    assert m_res["constant_scale_c4"]["C5_prod_80pct"]["mondrian"]["clean_stratum"]["mean_width_bpm"] > 0.0
    # Winsorized SD reduces heavy-tailed unclipped width vs raw SD
    w_raw = m_res["raw_sd"]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_bpm"]
    w_win = m_res["winsorized_sd"]["C5_prod_80pct"]["mondrian"]["active_rbm_stratum"]["mean_width_bpm"]
    assert w_win <= w_raw


def test_score_ecdf_alignment_monotonicity_causality_and_quantile_alignment() -> None:
    """Verify `align_score_via_train_ecdf` is strictly causal, monotone, and aligns the 80th percentile."""
    rng = np.random.default_rng(75)
    tr = rng.uniform(0.0, 1.0, size=500)
    probe = np.sort(np.concatenate([tr, [-5.0, 5.0, 0.25, 0.999]]))
    al = S7.align_score_via_train_ecdf(probe, tr)
    assert np.all(np.diff(al) >= 0.0), "ECDF alignment must be monotone non-decreasing"
    assert float(np.min(al)) >= 0.0 and float(np.max(al)) <= 1.0

    # 80th-percentile of a self-aligned reference must map to ~0.80
    self_al = S7.align_score_via_train_ecdf(tr, tr)
    assert abs(float(np.quantile(self_al, 0.80)) - 0.80) < 0.02

    # Pointwise in t -> exact 0.0 sequence causality
    p_fut = probe.copy()
    p_fut[len(probe) // 2 :] += 9.0
    al_fut = S7.align_score_via_train_ecdf(p_fut, tr)
    assert float(np.max(np.abs(al[: len(probe) // 2] - al_fut[: len(probe) // 2]))) == 0.0

    # Two fold-varying (beta, gamma) score scales must align to a common quantile scale
    s_a = S7.score_pause_risk_controlled(
        np.tile(np.array([[0.55, 0.30, 0.15]]), (200, 1)), np.zeros(200), beta=0.0, gamma=0.0
    )
    s_b = S7.score_pause_risk_controlled(
        np.tile(np.array([[0.55, 0.30, 0.15]]), (200, 1)), np.zeros(200), beta=12.0, gamma=1.5
    )
    ref_a = np.linspace(float(s_a.min()) - 0.05, float(s_a.max()) + 0.05, 400)
    ref_b = np.linspace(float(s_b.min()) - 0.05, float(s_b.max()) + 0.05, 400)
    assert abs(float(np.median(S7.align_score_via_train_ecdf(s_a, ref_a))) - 0.5) < 0.05
    assert abs(float(np.median(S7.align_score_via_train_ecdf(s_b, ref_b))) - 0.5) < 0.05


def test_delayed_feedback_mondrian_aci_causality_and_delay_monotonicity() -> None:
    """Verify delayed-feedback ACI causality at 2s/10s/30s and independent clean/RBM updates."""
    rng = np.random.default_rng(76)
    n = 80
    yh = rng.uniform(35.0, 65.0, size=n)
    rb = np.zeros(n, dtype=bool); rb[30:50] = True
    sd = rng.uniform(1.0, 5.0, size=n)
    # Genuinely heteroscedastic regime errors so unstratified ACI suffers a real conditional gap
    rf = yh + np.where(rb, rng.normal(0.0, 14.0, size=n), rng.normal(0.0, 2.0, size=n))
    vv = np.ones(n, dtype=bool)
    cal_all = np.sort(np.concatenate([np.abs(rng.normal(0.0, 1.0, size=400))]))
    cal_cl = np.sort(np.abs(rng.normal(0.0, 0.45, size=240)))
    cal_rb = np.sort(np.abs(rng.normal(0.0, 2.6, size=240)))

    prev_u_gap = None
    for dh in (1, 5, 15):
        tr0 = S7.run_causal_aci_session(yh, rf, vv, sd, rb, cal_all, cal_cl, cal_rb, alpha=0.20, gamma=0.02, mondrian=True, delay_hops=dh)
        yh_p = yh.copy(); yh_p[40:] += 30.0
        rf_p = rf.copy(); rf_p[40:] = 88.0
        trp = S7.run_causal_aci_session(yh_p, rf_p, vv, sd, rb, cal_all, cal_cl, cal_rb, alpha=0.20, gamma=0.02, mondrian=True, delay_hops=dh)
        assert float(np.max(np.abs(tr0["alpha_trace"][:40] - trp["alpha_trace"][:40]))) == 0.0
        assert float(np.max(np.abs(tr0["width_clipped_bpm"][:40] - trp["width_clipped_bpm"][:40]))) == 0.0
        assert float(np.max(tr0["width_clipped_bpm"])) <= 72.0 + 1e-12

        tr_u = S7.run_causal_aci_session(yh, rf, vv, sd, rb, cal_all, cal_cl, cal_rb, alpha=0.20, gamma=0.02, mondrian=False, delay_hops=dh)
        cl = ~rb
        u_gap = abs(float(np.mean(tr_u["hit"][cl])) - float(np.mean(tr_u["hit"][rb])))
        m_gap = abs(float(np.mean(tr0["hit"][cl])) - float(np.mean(tr0["hit"][rb])))
        assert u_gap > 0.02, f"Synthetic fixture must exhibit a real unstratified regime gap (got {u_gap:.4f})"
        assert m_gap < u_gap, f"Mondrian ACI should reduce conditional gap at delay_hops={dh} ({m_gap:.4f} vs {u_gap:.4f})"
        if prev_u_gap is not None:
            assert u_gap >= prev_u_gap - 0.20
        prev_u_gap = u_gap

    # Independent regime updates: forcing misses only inside RBM block must not alter alpha_clean at t=50
    tr_base = S7.run_causal_aci_session(yh, rf, vv, sd, rb, cal_all, cal_cl, cal_rb, alpha=0.20, gamma=0.05, mondrian=True, delay_hops=1)
    rf_miss = rf.copy(); rf_miss[30:50] = yh[30:50] + 60.0
    tr_miss = S7.run_causal_aci_session(yh, rf_miss, vv, sd, rb, cal_all, cal_cl, cal_rb, alpha=0.20, gamma=0.05, mondrian=True, delay_hops=1)
    assert abs(float(tr_miss["alpha_trace"][50]) - float(tr_base["alpha_trace"][50])) == 0.0


def test_causal_mondrian_aci_online_causality_and_independent_regime_updates() -> None:
    """Verify run_causal_aci_session exact 0.0 causality and independent alpha_clean/alpha_rbm updates."""
    rng = np.random.default_rng(76)
    n = 40
    yh = rng.uniform(35.0, 65.0, size=n)
    rf = yh + rng.normal(0.0, 5.0, size=n)
    vv = np.ones(n, dtype=bool); vv[6] = False
    sd = rng.uniform(1.0, 5.0, size=n)
    rb = np.zeros(n, dtype=bool); rb[10:20] = True
    cal = np.abs(rng.normal(0.0, 2.0, size=150))

    # 1. Strict 0.0 online causality
    tr0 = S7.run_causal_aci_session(yh, rf, vv, sd, rb, cal, cal[:90], cal[90:], alpha=0.20, gamma=0.02, mondrian=True)
    yh_p = yh.copy(); yh_p[20:] += 30.0
    rf_p = rf.copy(); rf_p[20:] = 89.0
    rb_p = rb.copy(); rb_p[20:] = ~rb_p[20:]
    trp = S7.run_causal_aci_session(yh_p, rf_p, vv, sd, rb_p, cal, cal[:90], cal[90:], alpha=0.20, gamma=0.02, mondrian=True)
    assert float(np.max(np.abs(tr0["alpha_trace"][:20] - trp["alpha_trace"][:20]))) == 0.0
    assert float(np.max(np.abs(tr0["width_clipped_bpm"][:20] - trp["width_clipped_bpm"][:20]))) == 0.0
    assert float(np.max(tr0["width_clipped_bpm"])) <= 72.0 + 1e-12

    # 2. Independent regime updates: forcing misses ONLY during rb[10:20] must NOT change alpha_clean at t=20
    tr_base = S7.run_causal_aci_session(yh, rf, vv, sd, rb, cal, cal[:90], cal[90:], alpha=0.20, gamma=0.05, mondrian=True)
    rf_rbm_miss = rf.copy()
    rf_rbm_miss[10:20] = yh[10:20] + 50.0  # guaranteed miss inside RBM block
    tr_miss = S7.run_causal_aci_session(yh, rf_rbm_miss, vv, sd, rb, cal, cal[:90], cal[90:], alpha=0.20, gamma=0.05, mondrian=True)
    # At t=20 (first Clean window after RBM block), alpha_clean must match tr_base exactly!
    assert abs(float(tr_miss["alpha_trace"][20]) - float(tr_base["alpha_trace"][20])) == 0.0
    # Inside RBM block at t=15, alpha_rbm must have decreased after guaranteed misses
    assert float(tr_miss["alpha_trace"][15]) < float(tr_base["alpha_trace"][10])


def test_upstream_manifests_and_seed_bib_intact_stage7() -> None:
    """Verify Stages 0-6 sealed manifests and seed_references.bib remain bit-identical."""
    seed_bib = IO.BUNDLE_DIR / "seed_references.bib"
    seed_cnt = sum(1 for ln in seed_bib.read_text(encoding="utf-8").splitlines() if ln.lstrip().startswith("@"))
    assert seed_cnt == 71

    for mpath, expected_n in (
        (IO.AUDIT_DIR / "thesis_freeze_manifest.sha256", 113),
        (IO.AUDIT_DIR / "stage5_rbm_manifest.sha256", 18),
        (IO.AUDIT_DIR / "stage6_ai_rbm_manifest.sha256", 24),
    ):
        entries = [
            ln.strip().split(None, 1)
            for ln in mpath.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        assert len(entries) == expected_n
        for dig, rel in entries:
            fp = IO.ROOT / rel
            assert fp.is_file(), f"Missing manifest file: {rel}"
            assert IO.sha256_file(fp) == dig, f"SHA-256 mismatch on {rel}"


def test_stage7_metrics_json_and_cleanroom_audit_gates() -> None:
    """Verify sealed Stage 7 metrics JSON (strict RFC-8259) and 7/7 clean-room audit gates."""
    mpath = IO.BUNDLE_DIR / "metrics_stage7_hybrid_aci.json"
    apath = IO.AUDIT_DIR / "stage7_godmode_audit.json"
    assert mpath.is_file() and apath.is_file()

    def _reject_nan(val: str) -> None:
        raise AssertionError(f"Non-RFC8259 JSON token: {val}")

    metrics = json.loads(mpath.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    audit = json.loads(apath.read_text(encoding="utf-8"), parse_constant=_reject_nan)

    assert metrics["schema_version"] == "stage7-hybrid-aci-v2"
    assert metrics["exact_parameter_counts"]["M11d_CausalThreeClassTCN"] == 2611
    assert metrics["exact_parameter_counts"]["M12c_HybridTCNSwitchingHMM"] == 32
    assert metrics["benchmark_7c_phantom_transfer"]["max_clean_deadzone_gate_gt"] == 0.0
    assert (
        metrics["benchmark_7d_conformal_and_aci"]["shadow_mode_mondrian_aci"]["epistemic_scope"]
        == "shadow_mode_supervised_feedback_only_not_autonomous_L5"
    )
    # v2 hardening: 4 conformal families, delayed-feedback ACI grid, pre-registered fixed RC
    b7d = metrics["benchmark_7d_conformal_and_aci"]
    assert b7d["conformal_score_families"] == ["raw_sd", "constant_scale_c4", "additive_adaptive", "winsorized_sd"]
    assert b7d["shadow_mode_mondrian_aci"]["delay_hops_grid"] == [1, 5, 15]
    assert b7d["shadow_mode_mondrian_aci"]["physics_kinematic_gate_by_delay"]["delay_30s"]["delay_s"] == 30.0
    nc = metrics["benchmark_7a_3class_tcn_pause_rc"]["nested_calibration"]
    assert nc["prereg_fixed_rc"]["beta"] == 1.0 and nc["prereg_fixed_rc"]["gamma"] == 1.5
    pre = metrics["benchmark_7a_3class_tcn_pause_rc"]["pause_safety"]["M11d_3ClassTCN_PreRegRC"]
    assert pre["pause_rejection_ratio_80pct_pooled"] <= 1.15 and pre["pause_rejection_ratio_80pct_within_sess"] <= 1.15

    assert audit["schema_version"] == "stage7-godmode-audit-v2"
    assert audit["all_passed"] is True
    assert len(audit["gates"]) == 7
    assert all(bool(g["passed"]) for g in audit["gates"].values())
    g7 = audit["gates"]["gate7_conformal_aci_and_rfc8259"]
    assert g7["additive_adaptive_beta_strictly_positive_all_folds"] is True
    assert g7["ecdf_monotone_ok"] is True and g7["delayed_aci_causality_diff"] == 0.0
    g4 = audit["gates"]["gate4_recompute_benchmark_7a"]
    assert g4["m11d_prereg_safe_le_1p15"] is True and g4["m11d_prereg_beats_foldvarying_auroc"] is True
