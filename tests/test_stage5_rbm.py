"""Automated pytest suite for Stage 5v2 (`EXP-5`, Chapter 7 RBM Mitigation).

All 8 numerical, operator, clinical-annotation, gradient, invariance, coasting-limit,
and JSON/audit contract tests execute self-contained without requiring unbundled raw
datasets, so they pass identically in both the full research workspace and the
portable submission bundle.
"""
from __future__ import annotations

import json

import numpy as np

from paper_workspace.src import config as C
from paper_workspace.src.demod import csd
from paper_workspace.src.estimation import psd_fft
from paper_workspace.src.filtering import bandpass
from paper_workspace.src.rbm_nmf import istft_complex
from thesis import clinical_annotations as CA
from thesis import diff_hmm_and_foils as D
from thesis import io_utils as IO
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import viterbi_tracker as VT


def _make_synthetic_rbm_session(
    n_win: int = 16,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Generate deterministic synthetic 24 GHz complex breathing + transient RBM windows."""
    rng = np.random.default_rng(20261011)
    w_len = int(C.WIN_SAMPLES)
    hop = int(C.UPDATE_S * C.FS_RADAR)
    n_tot = w_len + (n_win - 1) * hop
    t = np.arange(n_tot, dtype=np.float64) / float(C.FS_RADAR)

    d_resp = 0.0008 * np.sin(2.0 * np.pi * (48.0 / 60.0) * t)
    d_rbm = np.zeros_like(t)
    burst = (t >= 18.0) & (t <= 26.0)
    d_rbm[burst] = 0.006 * rng.standard_normal(int(np.sum(burst)))
    z = np.exp(1j * (0.3 + 4.0 * np.pi * (d_resp + d_rbm) / C.LAMBDA_M))
    z += 0.01 * (rng.standard_normal(n_tot) + 1j * rng.standard_normal(n_tot))

    wins_bi = [z[k * hop : k * hop + w_len].real for k in range(n_win)]
    wins_bq = [z[k * hop : k * hop + w_len].imag for k in range(n_win)]
    wins_csd = [csd(bi, bq) for bi, bq in zip(wins_bi, wins_bq)]
    wins_raw = [bandpass(xc) for xc in wins_csd]
    return wins_raw, wins_csd, wins_bi, wins_bq


def test_diff_ms_hpss_psi0_wiener_identity_and_linear_operator_parity() -> None:
    """Verify Diff-MS-HPSS at PSI0 reduces to Wiener HPSS and linear operator matches sample-domain."""
    wins_raw, wins_csd, _, _ = _make_synthetic_rbm_session(n_win=6)
    lin_op = R.build_linear_istft_kaiser_fft_operator()

    for dr, xc in zip(wins_raw, wins_csd):
        bk = R.extract_multiscale_hpss_bank(dr, x_csd=xc, lookahead=3)
        m_diff, _ = R.compute_diff_ms_hpss_mask(bk["U_scales"], bk["r_p_frame"], R.PSI0_LOCKED_HPSS)
        h2, p2 = bk["H_scales"][1], bk["P_scales"][1]
        eps = bk["eps1"]
        m_wiener = ((h2 + eps) ** 2) / (((h2 + eps) ** 2) + ((p2 + eps) ** 2))
        assert float(np.max(np.abs(m_diff - m_wiener))) < 1e-12

        rec = R.reconstruct_diff_ms_hpss_waveform(dr, R.PSI0_LOCKED_HPSS, lookahead=3, lin_op=lin_op)
        x_full = np.zeros((int(C.STFT_NFFT), lin_op.n_frames), dtype=np.complex128)
        x_full[lin_op.band_idx, :] = rec["M_mask"] * bk["X_band_eq"]
        td_ref = bandpass(istft_complex(x_full, len(dr)))
        assert float(np.max(np.abs(rec["d_clean"] - td_ref))) < 1e-11

        f_psd, p_psd = psd_fft(td_ref)
        p_ref = np.interp(VT.BR_GRID_1BPM / 60.0, f_psd, p_psd)
        zp = lin_op.F_grid_pos @ rec["d_clean"]
        zn = lin_op.F_grid_neg @ rec["d_clean"]
        p_lin = lin_op.W_interp_1f @ (np.abs(zp) ** 2 + np.abs(zn) ** 2)
        assert float(np.max(np.abs(p_lin - p_ref)) / max(1e-12, float(np.max(p_ref)))) < 1e-11


def test_diff_ms_hpss_and_coasting_bptt_finite_difference_gradients() -> None:
    """Verify exact analytical vs central finite-difference BPTT gradients for M4, M5, and M6."""
    wins_raw, wins_csd, _, _ = _make_synthetic_rbm_session(n_win=12)
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    banks = [R.extract_multiscale_hpss_bank(dr, x_csd=xc, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    rng = np.random.default_rng(7)
    sb = {
        "X_band_eq_flat": np.stack([b["X_band_eq"].ravel() for b in banks], axis=0),
        "U_scales": np.stack([b["U_scales"] for b in banks], axis=0),
        "r_p_frame": np.stack([b["r_p_frame"] for b in banks], axis=0),
        "r_p_win_seq": np.array([b["r_p_win"] for b in banks], dtype=np.float64),
        "phi_h0_fs": rng.uniform(-5.0, 0.0, size=(len(banks), VT.BR_GRID_1BPM.size, 3)),
        "ref_seq": rng.uniform(35.0, 65.0, size=len(banks)),
        "valid_mask": np.array([i != 3 for i in range(len(banks))], dtype=bool),
    }

    eps = 1e-6
    psi_probe = np.array([0.3, 1.9, 0.4, -0.2, 0.5], dtype=np.float64)

    def _max_fd_err(fn, vec: np.ndarray) -> float:
        _, g_ana = fn(vec)
        g_fd = np.zeros_like(vec)
        for j in range(vec.size):
            dv = np.zeros_like(vec); dv[j] = eps
            g_fd[j] = (fn(vec + dv)[0] - fn(vec - dv)[0]) / (2.0 * eps)
        return float(np.max(np.abs(g_ana - g_fd)))

    assert _max_fd_err(lambda p: R.DifferentiableMultiScaleHPSSReadout().loss_and_grad(p, [sb], lin_op), psi_probe) < 1e-7
    m5 = R.PercussiveGatedDiffHMM(joint_ms_hpss=False); p5 = m5.params.copy(); p5[8] = 2.0
    assert _max_fd_err(lambda p: m5.loss_and_grad(p, [sb], lin_op=None), p5) < 1e-7
    m6 = R.PercussiveGatedDiffHMM(joint_ms_hpss=True); p6 = m6.params.copy(); p6[8] = 2.0; p6[9:14] = psi_probe
    assert _max_fd_err(lambda p: m6.loss_and_grad(p, [sb], lin_op=lin_op), p6) < 1e-7


def test_stage5_so2_scale_invariance_and_strict_causality() -> None:
    """Verify exact SO(2) x R_{>0} invariance and zero future-frame sequence leakage."""
    wins_raw, wins_csd, _, _ = _make_synthetic_rbm_session(n_win=14)
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    fac = 4.25 * np.exp(1j * 2.13)

    b_a = [R.extract_multiscale_hpss_bank(dr, x_csd=xc, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    b_b = [R.extract_multiscale_hpss_bank(fac * dr, x_csd=fac * xc, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]

    psi_t = np.array([0.4, 1.8, 0.35, -0.15, 0.45], dtype=np.float64)
    p0_a, _ = R.forward_diff_ms_hpss_salience_ch0(
        np.stack([b["X_band_eq"].ravel() for b in b_a], axis=0),
        np.stack([b["U_scales"] for b in b_a], axis=0),
        np.stack([b["r_p_frame"] for b in b_a], axis=0), psi_t, lin_op,
    )
    p0_b, _ = R.forward_diff_ms_hpss_salience_ch0(
        np.stack([b["X_band_eq"].ravel() for b in b_b], axis=0),
        np.stack([b["U_scales"] for b in b_b], axis=0),
        np.stack([b["r_p_frame"] for b in b_b], axis=0), psi_t, lin_op,
    )
    assert float(np.max(np.abs(p0_a - p0_b))) < 1e-11
    assert float(np.max(np.abs(np.array([b["r_p_win"] for b in b_a]) - np.array([b["r_p_win"] for b in b_b])))) < 1e-12
    assert float(np.max(np.abs(np.array([b["r_hf_win"] for b in b_a]) - np.array([b["r_hf_win"] for b in b_b])))) < 1e-12


def test_percussive_gate_exact_prior_coasting_and_eta_zero_reduction() -> None:
    """Verify exact Markov prior coasting at r_P=1 and exact FilterSafe-8 reduction at eta_rbm=0."""
    wins_raw, wins_csd, _, _ = _make_synthetic_rbm_session(n_win=12)
    b_a = [R.extract_multiscale_hpss_bank(dr, x_csd=xc, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    rng = np.random.default_rng(29)
    phi_fs = rng.uniform(-5.0, 0.0, size=(len(b_a), VT.BR_GRID_1BPM.size, 3))
    sb = {"r_p_win_seq": np.array([b["r_p_win"] for b in b_a], dtype=np.float64), "phi_h0_fs": phi_fs}
    sb["r_p_win_seq"][6] = 1.0

    m5 = R.PercussiveGatedDiffHMM(joint_ms_hpss=False); m5.params[8] = 5.5
    out_c = m5.predict_session(sb)
    t_mat, _ = D.build_mixture_transition_and_grad(VT.BR_GRID_1BPM, m5.params[5], m5.params[6], m5.params[7])
    assert float(np.max(np.abs(out_c["alpha"][6] - t_mat.T @ out_c["alpha"][5]))) < 1e-13

    fs8 = D.DifferentiableSymmetricHMM(mode="linear_filtersafe")
    m5.params = np.concatenate([fs8.theta, [0.0]])
    phi6 = np.zeros((len(b_a), VT.BR_GRID_1BPM.size, 6), dtype=np.float64)
    phi6[:, :, [0, 4, 5]] = phi_fs
    assert float(np.max(np.abs(m5.predict_session(sb)["est_mmse"] - fs8.predict_session(phi6)["est_mmse"]))) < 1e-13


def test_clinical_annotations_completeness_and_protocol_parity() -> None:
    """Verify all 36 sessions from annotations.pdf parse cleanly with 100% protocols.py parity."""
    summary = CA.summarize_cohort_annotations()
    assert summary["protocol_parity"] is True
    assert summary["n_sessions"] == 36
    assert summary["n_patients"] == 12
    assert summary["total_events"] == 262
    lbl = CA.label_session_windows("7.3", 736)
    assert int(lbl["is_direct_bedside"].sum()) > 15
    assert int(lbl["is_clinical_quiet"].sum()) > 650


def test_stage5v2_frame_doppler_agile_deadzone_gradients_and_invariance() -> None:
    """Verify exact FD BPTT gradients, SO(2) invariance & 0.0 causality for M1b, M7, M8, M9."""
    wins_raw, wins_csd, _, _ = _make_synthetic_rbm_session(n_win=14)
    lin_op = R.build_linear_istft_kaiser_fft_operator()
    v2s = [R.extract_stage5v2_window_features(dr, xc, lin_op, lookahead=3) for dr, xc in zip(wins_raw, wins_csd)]
    rng = np.random.default_rng(17)
    sb = {
        "r_p_win_seq": np.array([v["bank"]["r_p_win"] for v in v2s], dtype=np.float64),
        "r_hf_win_seq": np.array([v["bank"]["r_hf_win"] for v in v2s], dtype=np.float64),
        "r_hf_frame": np.stack([v["r_hf_frame"] for v in v2s], axis=0),
        "r_hf_lead": np.array([v["r_hf_lead"] for v in v2s], dtype=np.float64),
        "r_hf_trail": np.array([v["r_hf_trail"] for v in v2s], dtype=np.float64),
        "C_pos": np.stack([v["C_pos"] for v in v2s], axis=0),
        "C_neg": np.stack([v["C_neg"] for v in v2s], axis=0),
        "phi_agile12_ch0": np.stack([v["phi_agile12_ch0"] for v in v2s], axis=0),
        "phi_h0_fs": rng.uniform(-5.0, 0.0, size=(len(v2s), VT.BR_GRID_1BPM.size, 3)),
        "ref_seq": rng.uniform(35.0, 65.0, size=len(v2s)),
        "valid_mask": np.array([i != 4 for i in range(len(v2s))], dtype=bool),
    }

    eps = 2e-7

    def _max_fd_err(fn, vec: np.ndarray) -> float:
        _, g_ana = fn(vec)
        g_fd = np.zeros_like(vec)
        for j in range(vec.size):
            dv = np.zeros_like(vec); dv[j] = eps
            g_fd[j] = (fn(vec + dv)[0] - fn(vec - dv)[0]) / (2.0 * eps)
        return float(np.max(np.abs(g_ana - g_fd) / np.maximum(1.0, np.abs(g_fd))))

    assert _max_fd_err(lambda p: R.FrameDopplerHPSSReadout().loss_and_grad(p, [sb], lin_op), np.array([15.0, 0.032])) < 1e-7
    for mode, pv in (
        ("agile_dual_horizon", np.array([2.2, 3.8, -0.4, 0.12, 0.04, 0.5, 1.8, -5.0, 0.45, 0.015])),
        ("deadzone_doppler_coast", np.array([2.2, 3.8, -0.4, 0.12, 0.04, 0.5, 1.8, -5.0, 5.5, 0.022, 2.5])),
        ("unified_two_stage", np.array([2.2, 3.8, -0.4, 0.12, 0.04, 0.5, 1.8, -5.0, 5.5, 0.022, 2.5, 12.0, 0.030, 0.45])),
    ):
        m = R.Stage5v2RBMHMM(mode=mode)
        assert _max_fd_err(lambda p: m.loss_and_grad(p, [sb], lin_op=lin_op), pv) < 1e-7

    # Sequence causality for unified_two_stage M9
    sb_fut = {k: v.copy() for k, v in sb.items()}
    sb_fut["r_p_win_seq"][8:] = 0.99; sb_fut["r_hf_win_seq"][8:] = 0.85
    sb_fut["r_hf_frame"][8:] = 0.85; sb_fut["phi_h0_fs"][8:] = 0.0
    sb_fut["C_pos"][8:] = 0.0; sb_fut["C_neg"][8:] = 0.0
    m9 = R.Stage5v2RBMHMM(mode="unified_two_stage")
    assert float(np.max(np.abs(m9.predict_session(sb, lin_op=lin_op)["est_mmse"][:8] - m9.predict_session(sb_fut, lin_op=lin_op)["est_mmse"][:8]))) == 0.0


def test_stage5v2_huber_vel_invariance_and_clean_deadzone_identity() -> None:
    """Verify M1c O(2)xR+ invariance, M8 eta=0 FilterSafe-8 identity, and clean dead-zone passivity."""
    _, _, wins_bi, wins_bq = _make_synthetic_rbm_session(n_win=4)
    th, sc = 0.91, 3.33
    zi = sc * (np.cos(th) * wins_bi[1] - np.sin(th) * wins_bq[1])
    zq = sc * (np.sin(th) * wins_bi[1] + np.cos(th) * wins_bq[1])
    e0, _ = R.robust_phase_vel_huber_nls(wins_bi[1], wins_bq[1])
    er, _ = R.robust_phase_vel_huber_nls(zi, zq)
    es, _ = R.robust_phase_vel_huber_nls(zq, zi)
    assert abs(e0 - er) < 1e-11 and abs(e0 - es) < 1e-11

    g_clean, _, _, _ = R.deadzone_doppler_gate_and_grad(np.array([0.25]), np.array([0.0]), 8.0, 0.025, 5.0)
    assert float(g_clean[0]) > 0.9999


def test_stage5_metrics_json_and_cleanroom_audit_gates() -> None:
    """Verify frozen Stage 5v2 metrics JSON, 8/8 clean-room audit gates, pause safety, and Stage 2 parity."""
    m5_path = IO.BUNDLE_DIR / "metrics_stage5_rbm.json"
    a5_path = IO.AUDIT_DIR / "stage5_godmode_audit.json"
    s2_path = IO.BUNDLE_DIR / "metrics_stage2_complexity.json"
    assert m5_path.exists(), f"Missing {m5_path}"
    assert a5_path.exists(), f"Missing {a5_path}"
    assert s2_path.exists(), f"Missing {s2_path}"

    m5 = json.loads(m5_path.read_text(encoding="utf-8"))
    a5 = json.loads(a5_path.read_text(encoding="utf-8"))
    s2 = json.loads(s2_path.read_text(encoding="utf-8"))

    assert m5["schema_version"] == "stage5-rbm-v2"
    assert a5["all_passed"] is True
    assert len(a5["gates"]) == 8

    s2_m = s2["cohorts"]["pool30_sync"]["br_1hz_30s"]["methods"]
    s5_all = m5["benchmark_5a_stratified_nicu_lopo"]["strata"]["all_valid"]["br_1hz_30s"]["methods"]
    assert abs(s5_all["M3_Fixed_HPSS_NLS"]["rmse_sess"] - s2_m["R0_HPSS_NLS_Locked"]["rmse_sess"]) < 1e-11
    assert abs(s5_all["M3b_Fixed_HPSS_FS8"]["rmse_sess"] - s2_m["R2e_Causal_DiffHMM_FilterSafe8"]["rmse_sess"]) < 1e-11

    b5b = m5["benchmark_5b_ungated_rbm_and_triage"]
    dec = b5b["three_state_clinical_triage"]["Decoupled_PauseSafe_R2e_DopplerTriage"]
    assert dec["apnea_pause_safe_at_80pct_pooled"] is True
    assert float(dec["pause_rejection_ratio_80pct_pooled"]) <= 1.15
    assert (IO.BUNDLE_FIG_DIR / "stage5_rbm_separation_and_sar_transfer.pdf").exists()
    assert (IO.BUNDLE_FIG_DIR / "stage5_ungated_coasting_and_triage.pdf").exists()
    assert (IO.BUNDLE_FIG_DIR / "stage5_rf_phase_phantom_transfer.pdf").exists()
