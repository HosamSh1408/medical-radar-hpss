"""Stage 6 (`EXP-6`): Physics-Guided AI & Switching State-Space RBM Mitigation.

Implements five pure-NumPy/SciPy/scikit-learn components while keeping `paper_workspace/`,
`beltrao_data/`, `external_data/`, and Stages 0-5v2 frozen artifacts strictly read-only:

  1. `extract_stage6_kinematic_features`: Causal slow-squirm & bedside-proximity kinematics
     (`d_arc`, `r_lf_drift`, `c_env`, `a_rel_log`) combined with Stage 5v2 observables into a
     12-feature strictly causal, $O(2) \\times \\mathbb{R}_{>0}$-invariant vector.
  2. `M10` `NeuralSpecMask2DCNN`: Folded `(44, 28, 6)` 3-layer 2D-CNN time-frequency mask
     residual-initialized around locked Wiener HPSS logit `2 U_2`, with exact vectorized
     analytical backprop chained through Stage 5's `LinearSynthesisSpectrumOperator`.
     Supports both NICU LOPO (`M10a`) and physics-informed self-supervised training on
     synthetic multi-harmonic CW traces modulated by training-fold-only NICU RBM bursts (`M10b`).
  3. `M11` Supervised LOPO ML & Causal Sequence Detectors (`M11a_LogReg_L2_LOPO`,
     `M11b_HistGBT_LOPO`, `M11c_CausalSeq_TCN_RBM`, and `M11c_ApneaSafe_TCN_RBM` with 3.0x
     quiet-pause negative penalty) trained on `annotations.pdf`.
  4. `M12` `SwitchingRBMHMM`: Unified 3-mode (`Clean`, `Active-RBM`, `Quiet-Pause`)
     differentiable switching state-space HMM over 219 joint states `(f_t, s_t)` with
     learned 3x3 regime transition `T_reg`, regime-conditioned rate transitions `A_{s_t}`,
     `M1b`-excised clean salience, dead-zone regime emissions, and exact forward-backward BPTT
     (`M12a_SwitchingHMM_Unsup` & `M12b_SwitchingHMM_SemiSup`).
  5. `evaluate_mondrian_rbm_conformal`: 80% `C5` unsplit & `C5_prod` product-valid
     patient-exchangeable Mondrian hierarchical conformal calibration stratified by causal
     `Clean` vs. `Active-RBM` across `M3b`, `M6`, `M9`, `M10b+FS8`, and `M12b`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import optimize
from scipy.special import expit

from paper_workspace.src import config as C
from paper_workspace.src.demod import csd
from paper_workspace.src.estimation import dft_estimate, nls_estimate
from paper_workspace.src.filtering import autocorr_coarse, bandpass
from thesis import diff_hmm_and_foils as D
from thesis import io_utils as IO
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import viterbi_tracker as VT
from thesis import wp3_wp4_uncertainty_conformal as UQ

STAGE6_FEATURE_NAMES: tuple[str, ...] = (
    "r_p_win",
    "r_hf_win",
    "r_prod",
    "max_frm_rhf",
    "r_hf_lead",
    "r_hf_trail",
    "d_arc",
    "r_lf_drift",
    "c_env",
    "a_rel_log",
    "u_spec_raw",
    "hqi_def",
)

ABLATION_RP_RHF_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
ABLATION_PLUS_SQUIRM_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11)
ABLATION_FULL_12_IDX: tuple[int, ...] = tuple(range(12))

SWITCHING_REGIMES: tuple[str, ...] = ("Clean", "Active-RBM", "Quiet-Pause")
DZ_REG_BETA: float = 10.0


# ---------------------------------------------------------------------------
# 1. Causal Slow-Squirm & Bedside-Proximity Kinematics (12-Feature Vector)
# ---------------------------------------------------------------------------

def extract_window_kinematics(
    bw_i: np.ndarray,
    bw_q: np.ndarray,
    fs: float = float(C.FS_RADAR),
    n_sub: int = 6,
) -> dict[str, float]:
    """Compute strictly $O(2) \\times \\mathbb{R}_{>0}$-invariant window kinematics.

    Returns
    -------
    dict with keys:
      - `d_arc`: normalized RMS of consecutive sub-window complex I/Q arc-center velocity
        `RMS(|mu_b - mu_{b-1}|) / rms_x` (`n_sub=6`, 5 s each).
      - `r_lf_drift`: `[0.033, 0.25) Hz` slow-squirm drift power fraction over `[0.033, 7.5] Hz`.
      - `c_env`: smoothed 0.5-s envelope crest factor on bandpassed signal.
      - `a_rms_log`: `log(RMS(|x_csd|))` for causal trailing 5-min self-normalization `a_rel_log`.
    """
    xc = csd(np.asarray(bw_i, dtype=np.float64), np.asarray(bw_q, dtype=np.float64))
    n = xc.size
    rms_x = float(np.sqrt(np.mean(np.abs(xc) ** 2)))

    if n < n_sub or int(n_sub) < 2 or rms_x <= 1e-12:
        return {"d_arc": 0.0, "r_lf_drift": 0.0, "c_env": 1.0, "a_rms_log": float(np.log(1e-12))}

    sub_len = n // int(n_sub)
    trim = sub_len * int(n_sub)
    sub_means = np.mean(xc[:trim].reshape(int(n_sub), sub_len), axis=1)
    sub_diffs = np.diff(sub_means)
    d_arc = float(np.sqrt(np.mean(np.abs(sub_diffs) ** 2)) / (rms_x + 1e-24))

    spec = np.abs(np.fft.fft(xc, n=512)) ** 2
    freqs = np.abs(np.fft.fftfreq(512, d=1.0 / float(fs)))
    e_lf = float(np.sum(spec[(freqs >= 0.033) & (freqs < 0.25)]))
    e_tot = float(np.sum(spec[(freqs >= 0.033) & (freqs <= 7.5)]))
    r_lf_drift = float(e_lf / (e_tot + 1e-30)) if e_tot > 1e-28 else 0.0

    dr = bandpass(xc)
    rms_d = float(np.sqrt(np.mean(np.abs(dr) ** 2)))
    if rms_d <= 1e-12:
        c_env = 1.0
    else:
        p_inst = np.abs(dr) ** 2
        k8 = np.ones(8, dtype=np.float64) / 8.0
        env_sq = np.convolve(np.pad(p_inst, (4, 3), mode="edge"), k8, mode="valid")
        env = np.sqrt(np.maximum(env_sq, 0.0))
        c_env = float(np.max(env) / (rms_d + 1e-24))

    return {
        "d_arc": float(np.clip(d_arc, 0.0, 2.5)),
        "r_lf_drift": float(np.clip(r_lf_drift, 0.0, 1.0)),
        "c_env": float(np.clip(c_env, 0.5, 10.0)),
        "a_rms_log": float(np.log(max(rms_x, 1e-12))),
    }


def compute_causal_trailing_rel_log_amp(
    a_rms_log_seq: np.ndarray,
    trailing_hops: int = 150,
) -> np.ndarray:
    """Strictly causal trailing 5-min (`150` hops) self-normalized log-amplitude ratio.

    Invariant to global positive gain scaling $s > 0$ and orthogonal I/Q transformations $O(2)$,
    with exact `0.0` future-window leakage (`a_rel_log[t]` depends only on `0..t`).
    """
    arr = np.asarray(a_rms_log_seq, dtype=np.float64).ravel()
    n = arr.size
    out = np.zeros(n, dtype=np.float64)
    w = max(1, int(trailing_hops))
    for t in range(n):
        t0 = max(0, t - w + 1)
        med = float(np.median(arr[t0 : t + 1]))
        out[t] = float(arr[t] - med)
    return out


def extract_stage6_kinematic_features(
    wins_bi: list[np.ndarray] | np.ndarray,
    wins_bq: list[np.ndarray] | np.ndarray,
    r_p_win: np.ndarray,
    r_hf_win: np.ndarray,
    r_hf_frame: np.ndarray,
    r_hf_lead: np.ndarray,
    r_hf_trail: np.ndarray,
    phi_h0: np.ndarray,
    fs: float = float(C.FS_RADAR),
    trailing_hops: int = 150,
) -> dict[str, np.ndarray]:
    """Build strictly causal, $O(2) \\times \\mathbb{R}_{>0}$-invariant `(N_w, 12)` feature matrix."""
    n_w = len(wins_bi)
    if n_w == 0:
        empty = np.empty(0, dtype=np.float64)
        return {
            "feats_12": np.empty((0, 12), dtype=np.float64),
            "d_arc": empty,
            "r_lf_drift": empty,
            "c_env": empty,
            "a_rms_log": empty,
            "a_rel_log": empty,
            "u_spec_raw": empty,
            "hqi_def": empty,
        }
    d_arc = np.empty(n_w, dtype=np.float64)
    r_lf_drift = np.empty(n_w, dtype=np.float64)
    c_env = np.empty(n_w, dtype=np.float64)
    a_rms_log = np.empty(n_w, dtype=np.float64)

    for idx in range(n_w):
        km = extract_window_kinematics(wins_bi[idx], wins_bq[idx], fs=fs)
        d_arc[idx] = km["d_arc"]
        r_lf_drift[idx] = km["r_lf_drift"]
        c_env[idx] = km["c_env"]
        a_rms_log[idx] = km["a_rms_log"]

    a_rel_log = compute_causal_trailing_rel_log_amp(a_rms_log, trailing_hops=trailing_hops)
    rp = np.asarray(r_p_win, dtype=np.float64).ravel()
    rhf = np.asarray(r_hf_win, dtype=np.float64).ravel()
    r_prod = rp * rhf
    max_frm = np.max(np.asarray(r_hf_frame, dtype=np.float64), axis=1)
    lead = np.asarray(r_hf_lead, dtype=np.float64).ravel()
    trail = np.asarray(r_hf_trail, dtype=np.float64).ravel()

    phi6 = np.asarray(phi_h0, dtype=np.float64)
    u_spec_raw = UQ.spectral_shannon_entropy_from_log_salience(phi6[:, :, 5])
    hqi_def = np.clip(1.0 - UQ.harmonic_quality_index_from_salience(phi6), 0.0, 1.0)

    feats_12 = np.column_stack([
        rp, rhf, r_prod, max_frm, lead, trail,
        d_arc, r_lf_drift, c_env, a_rel_log, u_spec_raw, hqi_def,
    ])
    return {
        "feats_12": feats_12,
        "d_arc": d_arc,
        "r_lf_drift": r_lf_drift,
        "c_env": c_env,
        "a_rms_log": a_rms_log,
        "a_rel_log": a_rel_log,
        "u_spec_raw": u_spec_raw,
        "hqi_def": hqi_def,
    }


# ---------------------------------------------------------------------------
# 2. M10: Deep 2D-CNN Spectrogram Masking (`NeuralSpecMask2DCNN`)
# ---------------------------------------------------------------------------

def build_folded_spec_input(
    U_scales: np.ndarray,
    r_p_frame: np.ndarray,
    r_hf_frame: np.ndarray,
) -> np.ndarray:
    """Fold mirror-symmetric `(N_w, 3, 88, 28)` + frame scalars into `(N_w, 44, 28, 6)` float32.

    Channels are strictly $O(2) \\times \\mathbb{R}_{>0}$-invariant (including I/Q reflection
    $z \\mapsto \\bar{z}$, which exchanges positive bins `0..43` with reversed negative bins
    `44..87`):
      0: `0.5 * (U_1^+ + U_1^-)` (short-scale symmetric HPSS margin)
      1: `0.5 * (U_2^+ + U_2^-)` (nominal-scale symmetric HPSS margin)
      2: `0.5 * (U_3^+ + U_3^-)` (long-scale symmetric HPSS margin)
      3: `|U_2^+ - U_2^-|`       (nominal-scale directional I/Q asymmetry magnitude)
      4: `r_p_frame`             (per-frame passband percussive fraction, broadcast across freq)
      5: `r_hf_frame`            (per-frame `[3.0, 7.5] Hz` Doppler splatter, broadcast)
    """
    u = np.asarray(U_scales, dtype=np.float32)
    rp = np.asarray(r_p_frame, dtype=np.float32)
    rhf = np.asarray(r_hf_frame, dtype=np.float32)
    n_w, _, f_band, t_f = u.shape
    half_f = f_band // 2  # 44
    u_pos = u[:, :, :half_f, :]
    u_neg = u[:, :, half_f:, :][:, :, ::-1, :]

    out = np.empty((n_w, half_f, t_f, 6), dtype=np.float32)
    out[:, :, :, 0] = 0.5 * (u_pos[:, 0] + u_neg[:, 0])
    out[:, :, :, 1] = 0.5 * (u_pos[:, 1] + u_neg[:, 1])
    out[:, :, :, 2] = 0.5 * (u_pos[:, 2] + u_neg[:, 2])
    out[:, :, :, 3] = np.abs(u_pos[:, 1] - u_neg[:, 1])
    out[:, :, :, 4] = rp[:, None, :]
    out[:, :, :, 5] = rhf[:, None, :]
    return out


def _conv2d_3x3_same_forward(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 3x3 Same-padding 2D convolution via `sliding_window_view` + BLAS gemm."""
    b_sz, h_dim, w_dim, c_in = x.shape
    c_out = int(b.size)
    x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(x_pad, (3, 3), axis=(1, 2))
    col = np.ascontiguousarray(win.transpose(0, 1, 2, 4, 5, 3)).reshape(
        b_sz * h_dim * w_dim, 9 * c_in
    )
    w_mat = w.reshape(9 * c_in, c_out)
    out = (col @ w_mat + b).reshape(b_sz, h_dim, w_dim, c_out)
    return out, col


def _conv2d_3x3_same_backward(
    g_out: np.ndarray,
    col: np.ndarray,
    w: np.ndarray,
    x_shape: tuple[int, int, int, int],
    need_gx: bool = True,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Exact vectorized adjoint for `_conv2d_3x3_same_forward`."""
    b_sz, h_dim, w_dim, c_in = x_shape
    c_out = int(w.shape[3])
    g_flat = g_out.reshape(b_sz * h_dim * w_dim, c_out)
    w_mat = w.reshape(9 * c_in, c_out)

    gw = (col.T @ g_flat).reshape(3, 3, c_in, c_out)
    gb = np.sum(g_flat, axis=0)
    if not need_gx:
        return None, gw, gb
    g_col = (g_flat @ w_mat.T).reshape(b_sz, h_dim, w_dim, 3, 3, c_in)

    g_pad = np.zeros((b_sz, h_dim + 2, w_dim + 2, c_in), dtype=g_out.dtype)
    for kh in range(3):
        for kw in range(3):
            g_pad[:, kh : kh + h_dim, kw : kw + w_dim, :] += g_col[:, :, :, kh, kw, :]
    gx = g_pad[:, 1 : h_dim + 1, 1 : w_dim + 1, :]
    return gx, gw, gb


class NeuralSpecMask2DCNN:
    """3-layer 2D-CNN spectrogram mask residual-initialized around locked Wiener HPSS (`2 U_2`).

    Takes folded `(N_w, 44, 28, 6)` input, predicts symmetric residual logit `delta_z_fold`,
    unfolds across positive/negative frequencies into `M_mask = sigmoid(2 U_2 + delta_z)`,
    and backpropagates analytically through `LinearSynthesisSpectrumOperator` `L_{g, +-}`.
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_channels: int = 8,
        grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
        seed: int = IO.RANDOM_SEED,
    ) -> None:
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.grid_bpm = np.asarray(grid_bpm, dtype=np.float64).ravel()
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        c = self.hidden_channels
        self.params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(1.0 / (9.0 * self.in_channels)), size=(3, 3, self.in_channels, c)),
            "b1": np.zeros(c, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(1.0 / (9.0 * c)), size=(3, 3, c, c)),
            "b2": np.zeros(c, dtype=np.float64),
            # Exact zero initialization at step 0 -> M_mask == M_Wiener_H0 identically
            "W3": np.zeros((3, 3, c, 1), dtype=np.float64),
            "b3": np.zeros(1, dtype=np.float64),
        }
        self.param_keys = tuple(self.params.keys())
        self.n_params = int(sum(v.size for v in self.params.values()))
        self.mean_ = np.zeros(self.in_channels, dtype=np.float64)
        self.scale_ = np.ones(self.in_channels, dtype=np.float64)
        self.best_val_loss_: float = float("nan")
        self.best_epoch_: int = 0

    def pack_params(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in self.param_keys])

    def unpack_params(self, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float64).ravel()
        pos = 0
        for k in self.param_keys:
            sz = self.params[k].size
            self.params[k] = v[pos : pos + sz].reshape(self.params[k].shape).copy()
            pos += sz

    def forward_mask_and_salience(
        self,
        x_folded: np.ndarray,
        U_2: np.ndarray,
        X_band_eq_flat: np.ndarray,
        lin_op: R.LinearSynthesisSpectrumOperator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Forward pass from folded `(B, 44, 28, 6)` to `M_mask (B, 88, 28)` & `phi_ch0 (B, 73)`."""
        x_std = (np.asarray(x_folded, dtype=np.float64) - self.mean_) / self.scale_
        z1, col1 = _conv2d_3x3_same_forward(x_std, self.params["W1"], self.params["b1"])
        h1 = np.tanh(z1)
        z2, col2 = _conv2d_3x3_same_forward(h1, self.params["W2"], self.params["b2"])
        h2 = np.tanh(z2)
        z3, col3 = _conv2d_3x3_same_forward(h2, self.params["W3"], self.params["b3"])
        delta_raw = z3[:, :, :, 0]  # (B, 44, 28)
        # Smooth bounded residual logit delta_eff = 4 * tanh(delta / 4) in (-4, 4);
        # preserves exact delta_eff == 0.0 Wiener identity at zero-initialized head.
        th_delta = np.tanh(delta_raw / 4.0)
        delta_fold = 4.0 * th_delta

        b_sz, half_f, t_f = delta_fold.shape
        delta_z = np.empty((b_sz, 2 * half_f, t_f), dtype=np.float64)
        delta_z[:, :half_f, :] = delta_fold
        delta_z[:, half_f:, :] = delta_fold[:, ::-1, :]

        z_mask = 2.0 * np.asarray(U_2, dtype=np.float64) + delta_z
        M_mask = expit(z_mask)

        x_c128 = np.asarray(X_band_eq_flat, dtype=np.complex128)
        y_flat = M_mask.reshape(b_sz, -1) * x_c128
        z_pos = y_flat @ lin_op.L_grid_pos_T
        z_neg = y_flat @ lin_op.L_grid_neg_T
        phi_ch0, lp_cache = R._lp_salience_from_zpos_zneg(z_pos, z_neg, lin_op.W_interp_1f)

        cache = {
            "x_shape": x_std.shape,
            "col1": col1,
            "h1": h1,
            "col2": col2,
            "h2": h2,
            "col3": col3,
            "th_delta": th_delta,
            "delta_fold": delta_fold,
            "M_mask": M_mask,
            "X_band_eq_flat": x_c128,
            "lp_cache": lp_cache,
        }
        return M_mask, delta_fold, phi_ch0, cache

    def backward_from_salience(
        self,
        g_phi_ch0: np.ndarray,
        g_delta_fold_reg: np.ndarray,
        cache: dict[str, Any],
        lin_op: R.LinearSynthesisSpectrumOperator,
    ) -> dict[str, np.ndarray]:
        """Exact analytical adjoint from `dL/dphi_ch0` + mask reg through `L_{g,+-}` & 2D-CNN."""
        gz_pos, gz_neg = R._lp_salience_adjoint_zpos_zneg(
            g_phi_ch0, cache["lp_cache"], lin_op.W_interp_1f
        )
        g_y = (gz_pos @ lin_op.L_grid_pos_conj) + (gz_neg @ lin_op.L_grid_neg_conj)
        g_m_flat = np.real(g_y * np.conj(cache["X_band_eq_flat"]))
        M_mask = cache["M_mask"]
        g_m = g_m_flat.reshape(M_mask.shape)
        g_z = g_m * M_mask * (1.0 - M_mask)

        half_f = M_mask.shape[1] // 2
        g_delta_eff = g_z[:, :half_f, :] + g_z[:, half_f:, :][:, ::-1, :] + g_delta_fold_reg
        # Chain rule through delta_eff = 4 * tanh(delta_raw / 4): d(delta_eff)/d(delta_raw) = sech^2(delta_raw / 4)
        sech2 = 1.0 - cache["th_delta"] ** 2
        g_z3 = (g_delta_eff * sech2)[:, :, :, None]

        g_h2, gW3, gb3 = _conv2d_3x3_same_backward(
            g_z3, cache["col3"], self.params["W3"], cache["h2"].shape
        )
        g_z2 = g_h2 * (1.0 - cache["h2"] ** 2)
        g_h1, gW2, gb2 = _conv2d_3x3_same_backward(
            g_z2, cache["col2"], self.params["W2"], cache["h1"].shape
        )
        g_z1 = g_h1 * (1.0 - cache["h1"] ** 2)
        _, gW1, gb1 = _conv2d_3x3_same_backward(
            g_z1, cache["col1"], self.params["W1"], cache["x_shape"], need_gx=False
        )
        return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}

    def loss_and_grad_batch(
        self,
        x_folded: np.ndarray,
        U_2: np.ndarray,
        X_band_eq_flat: np.ndarray,
        phi_h0_fs: np.ndarray | None,
        ref_bpm: np.ndarray,
        lin_op: R.LinearSynthesisSpectrumOperator,
        target_phi_ch0: np.ndarray | None = None,
        huber_delta: float = 5.0,
        spec_weight: float = 0.0,
        reg_delta: float = 1e-2,
        tv_weight: float = 2e-2,
        weight_decay: float = 1e-4,
        use_anchor_in_loss: bool = False,
        salience_beta: float = 2.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Compute smooth pseudo-Huber rate loss (+ optional clean spectral loss, Wiener L2 & TV reg) & exact grads."""
        M_mask, delta_fold, phi_ch0, cache = self.forward_mask_and_salience(
            x_folded, U_2, X_band_eq_flat, lin_op
        )
        b_sz = float(x_folded.shape[0])
        w1 = float(salience_beta)
        if use_anchor_in_loss:
            if phi_h0_fs is None:
                raise ValueError("phi_h0_fs must be provided when use_anchor_in_loss=True")
            w5, w6 = 4.0, -0.5
            logits = w1 * phi_ch0 + w5 * phi_h0_fs[:, :, 1] + w6 * phi_h0_fs[:, :, 2]
        else:
            logits = w1 * phi_ch0
        l_shift = logits - np.max(logits, axis=1, keepdims=True)
        ez = np.exp(l_shift)
        prob = ez / np.sum(ez, axis=1, keepdims=True)
        yhat = prob @ self.grid_bpm

        err = yhat - np.asarray(ref_bpm, dtype=np.float64)
        d = float(huber_delta)
        s_root = np.sqrt(1.0 + (err / d) ** 2)
        loss_rate = float(np.mean((d ** 2) * (s_root - 1.0)))
        g_yhat = err / (b_sz * s_root)
        g_prob = g_yhat[:, None] * self.grid_bpm[None, :]
        g_logits = prob * (g_prob - np.sum(g_prob * prob, axis=1, keepdims=True))
        g_phi_ch0 = w1 * g_logits

        loss_spec = 0.0
        if target_phi_ch0 is not None and float(spec_weight) > 0.0:
            diff_phi = phi_ch0 - np.asarray(target_phi_ch0, dtype=np.float64)
            n_el = float(diff_phi.size)
            loss_spec = float(spec_weight) * float(np.mean(diff_phi ** 2))
            g_phi_ch0 = g_phi_ch0 + (2.0 * float(spec_weight) / n_el) * diff_phi

        # Wiener-anchor L2 deviation + smooth temporal finite-difference TV regularization on delta_eff
        n_df = float(delta_fold.size)
        loss_df = float(reg_delta) * float(np.mean(delta_fold ** 2))
        g_delta_fold_reg = (2.0 * float(reg_delta) / n_df) * delta_fold

        loss_tv = 0.0
        if float(tv_weight) > 0.0 and delta_fold.shape[2] > 1:
            dt = delta_fold[:, :, 1:] - delta_fold[:, :, :-1]
            n_tv = float(dt.size)
            loss_tv = float(tv_weight) * float(np.mean(dt ** 2))
            g_dt = (2.0 * float(tv_weight) / n_tv) * dt
            g_delta_fold_reg = g_delta_fold_reg.copy()
            g_delta_fold_reg[:, :, 1:] += g_dt
            g_delta_fold_reg[:, :, :-1] -= g_dt

        grads = self.backward_from_salience(g_phi_ch0, g_delta_fold_reg, cache, lin_op)

        loss_wd = 0.0
        if weight_decay > 0.0:
            for k in ("W1", "W2", "W3"):
                w = self.params[k]
                loss_wd += 0.5 * float(weight_decay) * float(np.sum(w * w))
                grads[k] = grads[k] + float(weight_decay) * w

        return float(loss_rate + loss_spec + loss_df + loss_tv + loss_wd), grads

    def fit_minibatch(
        self,
        train_data: dict[str, np.ndarray],
        lin_op: R.LinearSynthesisSpectrumOperator,
        val_data: dict[str, np.ndarray] | None = None,
        lr: float = 2e-3,
        batch_size: int = 128,
        max_epochs: int = 16,
        patience: int = 5,
        huber_delta: float = 5.0,
        spec_weight: float = 0.0,
        reg_delta: float = 1e-2,
        tv_weight: float = 2e-2,
        weight_decay: float = 1e-4,
        use_anchor_in_loss: bool = False,
        salience_beta: float = 2.0,
    ) -> "NeuralSpecMask2DCNN":
        """Train `NeuralSpecMask2DCNN` with Adam, mini-batch shuffling, and val early stopping."""
        x_tr = train_data["x_folded"]
        n_tr = int(x_tr.shape[0])
        self.mean_ = np.mean(x_tr, axis=(0, 1, 2), dtype=np.float64)
        sd = np.std(x_tr, axis=(0, 1, 2), dtype=np.float64)
        self.scale_ = np.where(sd > 1e-6, sd, 1.0)

        rng = np.random.default_rng(self.seed + 313)
        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        best_val = float("inf")
        best_epoch = 0
        best_params = {k: v.copy() for k, v in self.params.items()}
        no_imp = 0

        def _eval_val(vd: dict[str, np.ndarray]) -> float:
            nv = int(vd["x_folded"].shape[0])
            errs = []
            w1 = float(salience_beta)
            for s0 in range(0, nv, 256):
                s1 = min(nv, s0 + 256)
                _, _, phi_v, _ = self.forward_mask_and_salience(
                    vd["x_folded"][s0:s1], vd["U_2"][s0:s1], vd["X_band_eq_flat"][s0:s1], lin_op
                )
                if use_anchor_in_loss:
                    lg = w1 * phi_v + 4.0 * vd["phi_h0_fs"][s0:s1, :, 1] - 0.5 * vd["phi_h0_fs"][s0:s1, :, 2]
                else:
                    lg = w1 * phi_v
                lg -= np.max(lg, axis=1, keepdims=True)
                pr = np.exp(lg)
                pr /= np.sum(pr, axis=1, keepdims=True)
                yh = pr @ self.grid_bpm
                errs.append(yh - vd["ref_bpm"][s0:s1])
            ec = np.concatenate(errs)
            return float(np.sqrt(np.mean(ec ** 2)))

        if val_data is not None and val_data["x_folded"].shape[0] > 0:
            best_val = _eval_val(val_data)

        for ep in range(1, int(max_epochs) + 1):
            perm = rng.permutation(n_tr)
            ep_losses = []
            for s0 in range(0, n_tr, int(batch_size)):
                idx = perm[s0 : s0 + int(batch_size)]
                t_phi = train_data["target_phi_ch0"][idx] if "target_phi_ch0" in train_data else None
                p_fs = train_data["phi_h0_fs"][idx] if "phi_h0_fs" in train_data else None
                loss_b, grads = self.loss_and_grad_batch(
                    x_tr[idx],
                    train_data["U_2"][idx],
                    train_data["X_band_eq_flat"][idx],
                    p_fs,
                    train_data["ref_bpm"][idx],
                    lin_op,
                    target_phi_ch0=t_phi,
                    huber_delta=huber_delta,
                    spec_weight=spec_weight,
                    reg_delta=reg_delta,
                    tv_weight=tv_weight,
                    weight_decay=weight_decay,
                    use_anchor_in_loss=use_anchor_in_loss,
                    salience_beta=salience_beta,
                )
                ep_losses.append(loss_b)
                gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
                clip = min(1.0, 5.0 / max(gnorm, 1e-12))
                step += 1
                b1, b2, eps = 0.9, 0.999, 1e-8
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for k in self.param_keys:
                    gk = grads[k] * clip
                    m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * gk
                    v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (gk * gk)
                    self.params[k] -= float(lr) * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + eps)

            score = _eval_val(val_data) if (val_data is not None and val_data["x_folded"].shape[0] > 0) else float(np.mean(ep_losses))
            if score < best_val - 1e-4:
                best_val = score
                best_epoch = ep
                best_params = {k: v.copy() for k, v in self.params.items()}
                no_imp = 0
            else:
                no_imp += 1
                if val_data is not None and no_imp >= int(patience):
                    break

        self.params = best_params
        self.best_val_loss_ = float(best_val)
        self.best_epoch_ = int(best_epoch)
        return self

    def predict_session_salience_and_nls(
        self,
        sb: dict[str, Any],
        lin_op: R.LinearSynthesisSpectrumOperator,
        compute_nls: bool = True,
        compute_anchor: bool = True,
    ) -> dict[str, np.ndarray]:
        """Predict `phi_ch0`, `M_mask`, masked `dw_clean` + `phi_anchor` (ch 4), and optional NLS readout."""
        x_folded = sb["x_folded"] if "x_folded" in sb else build_folded_spec_input(
            sb["U_scales"], sb["r_p_frame"], sb["r_hf_frame"]
        )
        u2 = sb["U_scales"][:, 1, :, :]
        n_w = int(x_folded.shape[0])
        phi_out = np.empty((n_w, self.grid_bpm.size), dtype=np.float64)
        m_out = np.empty((n_w, 88, lin_op.n_frames), dtype=np.float64)
        for s0 in range(0, n_w, 256):
            s1 = min(n_w, s0 + 256)
            mm, _, ph, _ = self.forward_mask_and_salience(
                x_folded[s0:s1], u2[s0:s1], sb["X_band_eq_flat"][s0:s1], lin_op
            )
            m_out[s0:s1] = mm
            phi_out[s0:s1] = ph

        out: dict[str, np.ndarray] = {"phi_ch0": phi_out, "M_mask": m_out}
        if compute_nls or compute_anchor:
            d_clean_all = np.empty((n_w, lin_op.sig_len), dtype=np.complex128)
            f_coarse = np.empty(n_w, dtype=np.float64)
            phi_anchor = np.full((n_w, self.grid_bpm.size), np.log(1e-3), dtype=np.float64)
            est = np.empty(n_w, dtype=np.float64) if compute_nls else None

            x_eq_src = sb["X_band_eq_flat"]
            s_td_t = lin_op.S_td.T
            grid = self.grid_bpm
            rad_bpm = float(C.NLS_RADIUS_BPM)
            fs_hz = float(lin_op.fs_hz)

            for s0 in range(0, n_w, 256):
                s1 = min(n_w, s0 + 256)
                y_chunk = m_out[s0:s1].reshape(s1 - s0, -1) * np.asarray(x_eq_src[s0:s1], dtype=np.complex128)
                d_clean_all[s0:s1] = y_chunk @ s_td_t

            for w in range(n_w):
                dw = d_clean_all[w]
                clean_ok = np.all(np.isfinite(dw)) and float(np.sum(np.abs(dw) ** 2)) > 1e-30
                if clean_ok:
                    fc = float(autocorr_coarse(dw))
                    f_coarse[w] = fc
                    if np.isfinite(fc):
                        centre = fc * 60.0
                    else:
                        centre, _, _ = dft_estimate(dw, fs=fs_hz)
                    if np.isfinite(centre):
                        centre = float(np.clip(centre, grid[0], grid[-1]))
                        gauss = np.exp(-0.5 * ((grid - centre) / rad_bpm) ** 2)
                        env = np.maximum(0.05, gauss)
                    else:
                        env = np.full(grid.size, 0.05, dtype=np.float64)
                    phi_anchor[w] = np.log(env + 1e-3)
                else:
                    fc = float("nan")
                    f_coarse[w] = fc
                if est is not None:
                    est[w] = float(nls_estimate(dw, fc)[0])

            out["dw_clean"] = d_clean_all
            out["f_coarse_hz"] = f_coarse
            out["phi_anchor"] = phi_anchor
            if est is not None:
                out["est_nls"] = est
        return out


# ---------------------------------------------------------------------------
# 3. M11: Supervised LOPO ML & Causal Sequence RBM Detector (`CausalRBMTCN`)
# ---------------------------------------------------------------------------

class CausalRBMTCN:
    """Strictly causal 3-layer dilated 1D-TCN (`dilations=(1, 2, 4)`, `k=3`) for binary RBM detection.

    Uses smooth `tanh` residual blocks so analytical backprop matches central finite differences
    to `<= 1e-6`, with exact `0.0` future-window leakage across sequences.
    """

    def __init__(
        self,
        in_dim: int = 12,
        channels: int = 16,
        dilations: tuple[int, ...] = (1, 2, 4),
        kernel_size: int = 3,
        seed: int = IO.RANDOM_SEED,
    ) -> None:
        self.in_dim = int(in_dim)
        self.channels = int(channels)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        c = self.channels
        k = self.kernel_size
        self.params: dict[str, np.ndarray] = {
            "W0": rng.normal(0.0, np.sqrt(1.0 / self.in_dim), size=(self.in_dim, c)),
            "b0": np.zeros(c, dtype=np.float64),
        }
        for idx, _ in enumerate(self.dilations):
            self.params[f"Wk_{idx}"] = rng.normal(0.0, np.sqrt(1.0 / (k * c)), size=(k, c, c))
            self.params[f"bk_{idx}"] = np.zeros(c, dtype=np.float64)
        self.params["Wo"] = rng.normal(0.0, 1.0 / np.sqrt(c), size=(c,))
        self.params["bo"] = np.array([0.0], dtype=np.float64)

        self.param_keys = tuple(self.params.keys())
        self.n_params = int(sum(v.size for v in self.params.values()))
        self.mean_ = np.zeros(self.in_dim, dtype=np.float64)
        self.scale_ = np.ones(self.in_dim, dtype=np.float64)
        self.best_val_score_: float = float("nan")

    def pack_params(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in self.param_keys])

    def unpack_params(self, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float64).ravel()
        pos = 0
        for k in self.param_keys:
            sz = self.params[k].size
            self.params[k] = v[pos : pos + sz].reshape(self.params[k].shape).copy()
            pos += sz

    def _forward_logits(self, x_std: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        n_t = x_std.shape[0]
        z0 = x_std @ self.params["W0"] + self.params["b0"]
        h = np.tanh(z0)
        blocks: list[dict[str, Any]] = []
        for idx, dil in enumerate(self.dilations):
            wk = self.params[f"Wk_{idx}"]
            bk = self.params[f"bk_{idx}"]
            y_lin = np.broadcast_to(bk, (n_t, self.channels)).copy()
            for k_pos in range(self.kernel_size):
                shift = (self.kernel_size - 1 - k_pos) * dil
                if shift == 0:
                    y_lin += h @ wk[k_pos]
                elif shift < n_t:
                    y_lin[shift:] += h[: n_t - shift] @ wk[k_pos]
            act = np.tanh(y_lin)
            h_next = h + act
            blocks.append({"h_in": h, "act": act, "dil": dil})
            h = h_next
        logits = h @ self.params["Wo"] + float(self.params["bo"][0])
        return logits, {"x_std": x_std, "h0": np.tanh(z0), "blocks": blocks, "h_final": h}

    def _backward_logits(
        self,
        g_logits: np.ndarray,
        fcache: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        grads: dict[str, np.ndarray] = {}
        grads["Wo"] = fcache["h_final"].T @ g_logits
        grads["bo"] = np.array([float(np.sum(g_logits))], dtype=np.float64)
        g_h = g_logits[:, None] * self.params["Wo"][None, :]
        n_t = g_h.shape[0]

        for idx in range(len(self.dilations) - 1, -1, -1):
            bc = fcache["blocks"][idx]
            h_in = bc["h_in"]
            act = bc["act"]
            dil = int(bc["dil"])
            wk = self.params[f"Wk_{idx}"]

            g_y = g_h * (1.0 - act * act)
            g_wk = np.zeros_like(wk)
            g_h_prev = g_h.copy()
            for k_pos in range(self.kernel_size):
                shift = (self.kernel_size - 1 - k_pos) * dil
                if shift == 0:
                    g_wk[k_pos] = h_in.T @ g_y
                    g_h_prev += g_y @ wk[k_pos].T
                elif shift < n_t:
                    g_wk[k_pos] = h_in[: n_t - shift].T @ g_y[shift:]
                    g_h_prev[: n_t - shift] += g_y[shift:] @ wk[k_pos].T
            grads[f"Wk_{idx}"] = g_wk
            grads[f"bk_{idx}"] = np.sum(g_y, axis=0)
            g_h = g_h_prev

        g_z0 = g_h * (1.0 - fcache["h0"] ** 2)
        grads["W0"] = fcache["x_std"].T @ g_z0
        grads["b0"] = np.sum(g_z0, axis=0)
        return grads

    def loss_and_grad(
        self,
        sessions_std: list[tuple[np.ndarray, ...]],
        weight_decay: float = 1e-3,
        pause_safety_weight: float = 0.0,
        pause_safety_tau: float = 0.4,
        pause_safety_temp: float = 2.0,
        pause_safety_target_ratio: float = 1.00,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Weighted BCE loss + smooth pause-safety parity hinge + L2 decay."""
        total_w = float(sum(float(np.sum(item[2])) for item in sessions_std))
        total_w = max(total_w, 1e-12)
        total_loss = 0.0
        acc_grads = {k: np.zeros_like(v) for k, v in self.params.items()}

        lam_p = float(pause_safety_weight)
        tau_p = float(pause_safety_tau)
        temp_p = float(pause_safety_temp)
        tr_p = float(pause_safety_target_ratio)

        f_items: list[tuple[np.ndarray, dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        pr_p_list, pr_np_list = [], []
        for item in sessions_std:
            x_std, y_bin, sw = item[0], item[1], item[2]
            vp = np.asarray(item[3], dtype=bool) if len(item) >= 5 else None
            vnp = np.asarray(item[4], dtype=bool) if len(item) >= 5 else None
            logits, fcache = self._forward_logits(x_std)
            sw_f = np.asarray(sw, dtype=np.float64)
            yb = np.asarray(y_bin, dtype=np.float64)
            bce = np.logaddexp(0.0, logits) - yb * logits
            total_loss += float(np.sum(sw_f * bce)) / total_w
            f_items.append((logits, fcache, sw_f, yb, vp, vnp))
            if lam_p > 0.0 and vp is not None and vnp is not None:
                if np.any(vp):
                    pr_p_list.append(expit(temp_p * (logits[vp] - tau_p)))
                if np.any(vnp):
                    pr_np_list.append(expit(temp_p * (logits[vnp] - tau_p)))

        n_vp = sum(a.size for a in pr_p_list)
        n_vnp = sum(a.size for a in pr_np_list)
        diff_r = 0.0
        if lam_p > 0.0 and n_vp > 0 and n_vnp > 0:
            rate_p = float(np.mean(np.concatenate(pr_p_list)))
            rate_np = float(np.mean(np.concatenate(pr_np_list)))
            diff_r = max(0.0, rate_p - tr_p * rate_np)
            total_loss += lam_p * (diff_r ** 2)

        for logits, fcache, sw_f, yb, vp, vnp in f_items:
            g_logits = (sw_f / total_w) * (expit(logits) - yb)
            if diff_r > 0.0 and lam_p > 0.0 and vp is not None and vnp is not None:
                pr = expit(temp_p * (logits - tau_p))
                dpr = temp_p * pr * (1.0 - pr)
                g_logits = g_logits + (2.0 * lam_p * diff_r) * (
                    np.where(vp, dpr / float(n_vp), 0.0) - np.where(vnp, tr_p * dpr / float(n_vnp), 0.0)
                )
            g_s = self._backward_logits(g_logits, fcache)
            for k in self.param_keys:
                acc_grads[k] += g_s[k]

        if weight_decay > 0.0:
            for k in self.param_keys:
                if k.startswith("W"):
                    w = self.params[k]
                    total_loss += 0.5 * float(weight_decay) * float(np.sum(w * w))
                    acc_grads[k] += float(weight_decay) * w
        return total_loss, acc_grads

    def fit(
        self,
        train_sessions: list[tuple[np.ndarray, ...]],
        val_sessions: list[tuple[np.ndarray, ...]] | None = None,
        lr: float = 4e-3,
        weight_decay: float = 2e-3,
        max_epochs: int = 120,
        patience: int = 22,
        pause_safety_weight: float = 0.0,
        pause_safety_tau: float = 0.4,
        pause_safety_temp: float = 2.0,
        pause_safety_target_ratio: float = 1.00,
    ) -> "CausalRBMTCN":
        """Fit TCN on training `(x_raw, y_bin, sample_weight[, vp, vnp])` with strict fold standardization."""
        active_x = np.concatenate([item[0][item[2] > 0.0] for item in train_sessions if np.any(item[2] > 0.0)], axis=0)
        self.mean_ = np.mean(active_x, axis=0)
        sd = np.std(active_x, axis=0)
        self.scale_ = np.where(sd > 1e-6, sd, 1.0)

        def _std_list(s_list: list[tuple[np.ndarray, ...]]) -> list[tuple[np.ndarray, ...]]:
            out: list[tuple[np.ndarray, ...]] = []
            for item in s_list:
                xs = (item[0] - self.mean_) / self.scale_
                out.append((xs, *item[1:]))
            return out

        tr_std = _std_list(train_sessions)
        val_std = _std_list(val_sessions) if val_sessions else None

        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        best_val = float("inf")
        best_params = {k: v.copy() for k, v in self.params.items()}
        no_imp = 0

        for ep in range(1, int(max_epochs) + 1):
            loss, grads = self.loss_and_grad(
                tr_std,
                weight_decay=weight_decay,
                pause_safety_weight=pause_safety_weight,
                pause_safety_tau=pause_safety_tau,
                pause_safety_temp=pause_safety_temp,
                pause_safety_target_ratio=pause_safety_target_ratio,
            )
            gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
            clip = min(1.0, 5.0 / max(gnorm, 1e-12))
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - b1 ** ep
            bc2 = 1.0 - b2 ** ep
            for k in self.param_keys:
                gk = grads[k] * clip
                m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * gk
                v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (gk * gk)
                self.params[k] -= float(lr) * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + eps)

            if val_std:
                v_loss, _ = self.loss_and_grad(
                    val_std,
                    weight_decay=0.0,
                    pause_safety_weight=pause_safety_weight,
                    pause_safety_tau=pause_safety_tau,
                    pause_safety_temp=pause_safety_temp,
                    pause_safety_target_ratio=pause_safety_target_ratio,
                )
                score = v_loss
            else:
                score = loss
            if score < best_val - 1e-5:
                best_val = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                no_imp = 0
            else:
                no_imp += 1
                if val_std and no_imp >= int(patience):
                    break

        self.params = best_params
        self.best_val_score_ = float(best_val)
        return self

    def predict_proba_session(self, x_raw: np.ndarray) -> np.ndarray:
        x_std = (np.asarray(x_raw, dtype=np.float64) - self.mean_) / self.scale_
        logits, _ = self._forward_logits(x_std)
        return expit(logits)


# ---------------------------------------------------------------------------
# 4. M12: Unified 3-Mode Differentiable Switching State-Space HMM (`SwitchingRBMHMM`)
# ---------------------------------------------------------------------------

def _softplus_beta(x: np.ndarray, beta: float = DZ_REG_BETA) -> tuple[np.ndarray, np.ndarray]:
    u = float(beta) * np.asarray(x, dtype=np.float64)
    return np.logaddexp(0.0, u) / float(beta), expit(u)


def extract_deadzone_regime_features(sb: dict[str, Any]) -> np.ndarray:
    """Compute `(T, 6)` signed dead-zone excess features for the 3-mode Switching HMM.

    Columns (exact `0.0` on clean breathing & stationary `gleichauf2024` phantoms including `80BPM_deep`):
      0: `dz_rhf      = relu(r_p * r_hf - 0.016) / 0.020`(percussive-gated Doppler splatter; immune to 80BPM Bessel harmonics)
      1: `dz_darc     = relu(d_arc - 0.250) / 0.150`     (consecutive sub-block arc velocity)
      2: `dz_rlf      = relu(r_lf - 0.250) / 0.100`      (slow-squirm low-freq drift)
      3: `dz_arel_pos = relu(a_rel_log - 0.150) / 0.350` (Active-RBM amplitude SURGE cue)
      4: `dz_rp       = relu(r_p - 0.300) / 0.080`       (passband percussive / harmonic loss)
      5: `dz_arel_neg = relu(-a_rel_log - 0.120) / 0.350`(Quiet-Pause amplitude DROP cue)
    """
    rhf = np.asarray(sb["r_hf_win_seq"], dtype=np.float64).ravel()
    rp = np.asarray(sb["r_p_win_seq"], dtype=np.float64).ravel()
    d_arc = np.asarray(sb["d_arc_seq"], dtype=np.float64).ravel()
    rlf = np.asarray(sb["r_lf_drift_seq"], dtype=np.float64).ravel()
    arel = np.asarray(sb["a_rel_log_seq"], dtype=np.float64).ravel()

    dz_rhf = np.maximum(0.0, rp * rhf - 0.016) / 0.020
    dz_darc = np.maximum(0.0, d_arc - 0.250) / 0.150
    dz_rlf = np.maximum(0.0, rlf - 0.250) / 0.100
    dz_arel_pos = np.maximum(0.0, arel - 0.150) / 0.350
    dz_rp = np.maximum(0.0, rp - 0.300) / 0.080
    dz_arel_neg = np.maximum(0.0, -arel - 0.120) / 0.350
    return np.column_stack([dz_rhf, dz_darc, dz_rlf, dz_arel_pos, dz_rp, dz_arel_neg])


def build_regime_transition_and_grad(logits6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build 3x3 row-stochastic `T_reg` from 6 off-diagonal logits (diagonal = 0.0 reference).

    Parameter ordering of `logits6`:
      `[L_01, L_02, L_10, L_12, L_20, L_21]`.
    Returns `(T_reg (3, 3), dT_dlogits (6, 3, 3))`.
    """
    L = np.zeros((3, 3), dtype=np.float64)
    off_pairs = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))
    for k, (i, j) in enumerate(off_pairs):
        L[i, j] = float(logits6[k])

    L_sh = L - np.max(L, axis=1, keepdims=True)
    e = np.exp(L_sh)
    T_reg = e / np.sum(e, axis=1, keepdims=True)

    dT = np.zeros((6, 3, 3), dtype=np.float64)
    for k, (i, j) in enumerate(off_pairs):
        for col in range(3):
            delta_jc = 1.0 if j == col else 0.0
            dT[k, i, col] = T_reg[i, col] * (delta_jc - T_reg[i, j])
    return T_reg, dT


def forward_switching_hmm_and_bptt(
    ell_joint: np.ndarray,
    T_reg: np.ndarray,
    A_mats: tuple[np.ndarray, np.ndarray, np.ndarray],
    grid_bpm: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact causal forward filter over 219 joint states `(3 regimes x 73 rate bins)`."""
    n_t, n_s, n_b = ell_joint.shape
    l_shift = ell_joint - np.max(ell_joint, axis=(1, 2), keepdims=True)
    e_mat = np.exp(l_shift)

    alpha = np.empty((n_t, n_s, n_b), dtype=np.float64)
    alpha_tilde = np.empty((n_t, n_s, n_b), dtype=np.float64)
    a_prev = np.empty((n_t, n_s, n_b), dtype=np.float64)
    c_norm = np.empty(n_t, dtype=np.float64)

    pi_reg0 = np.array([0.90, 0.05, 0.05], dtype=np.float64)[:, None]
    a0 = np.broadcast_to(pi_reg0 / float(n_b), (n_s, n_b)).copy()
    a_prev[0] = a0
    alpha_tilde[0] = a0
    u0 = a0 * e_mat[0]
    c0 = float(np.sum(u0))
    if not np.isfinite(c0) or c0 <= 0.0:
        alpha[0] = a0
        c_norm[0] = 1.0
    else:
        alpha[0] = u0 / c0
        c_norm[0] = c0

    T_reg_T = T_reg.T
    A0, A1, A2 = A_mats
    for t in range(1, n_t):
        at_til = T_reg_T @ alpha[t - 1]  # (3, 73)
        alpha_tilde[t] = at_til
        ap = np.empty((n_s, n_b), dtype=np.float64)
        ap[0] = at_til[0] @ A0
        ap[1] = at_til[1] @ A1
        ap[2] = at_til[2] @ A2
        a_prev[t] = ap

        ut = ap * e_mat[t]
        ct = float(np.sum(ut))
        if not np.isfinite(ct) or ct <= 0.0:
            alpha[t] = a0
            c_norm[t] = 1.0
        else:
            alpha[t] = ut / ct
            c_norm[t] = ct

    p_rate = np.sum(alpha, axis=1)  # (T, 73)
    p_reg = np.sum(alpha, axis=2)   # (T, 3)
    est_mmse = p_rate @ grid_bpm
    diff_g = grid_bpm[None, :] - est_mmse[:, None]
    post_sd = np.sqrt(np.maximum(np.sum(p_rate * (diff_g ** 2), axis=1), 0.0))

    preds = {
        "est_mmse": est_mmse,
        "post_sd_bpm": post_sd,
        "p_rate": p_rate,
        "p_reg": p_reg,
        "p_clean": p_reg[:, 0],
        "p_rbm": p_reg[:, 1],
        "p_pause": p_reg[:, 2],
        "alpha": alpha,
    }
    cache = {
        "e_mat": e_mat,
        "alpha": alpha,
        "alpha_tilde": alpha_tilde,
        "c_norm": c_norm,
    }
    return preds, cache


def bptt_switching_hmm_adjoint(
    g_yhat: np.ndarray,
    g_p_reg: np.ndarray,
    T_reg: np.ndarray,
    A_mats: tuple[np.ndarray, np.ndarray, np.ndarray],
    grid_bpm: np.ndarray,
    cache: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact reverse-mode BPTT adjoint through the 219-state factorized Switching HMM."""
    alpha = cache["alpha"]
    alpha_tilde = cache["alpha_tilde"]
    e_mat = cache["e_mat"]
    c_norm = cache["c_norm"]
    n_t, n_s, n_b = alpha.shape

    g_ell = np.empty_like(alpha)
    g_T_reg = np.zeros_like(T_reg)
    g_A0 = np.zeros_like(A_mats[0])
    g_A1 = np.zeros_like(A_mats[1])
    g_A2 = np.zeros_like(A_mats[2])

    A0_T = A_mats[0].T
    A1_T = A_mats[1].T
    A2_T = A_mats[2].T

    g_alpha = np.zeros((n_s, n_b), dtype=np.float64)
    for t in range(n_t - 1, -1, -1):
        g_alpha += g_yhat[t] * grid_bpm[None, :] + g_p_reg[t][:, None]
        al_t = alpha[t]
        dot_ga = float(np.sum(g_alpha * al_t))
        g_u = (g_alpha - dot_ga) / c_norm[t]
        g_ell[t] = al_t * (g_alpha - dot_ga)

        if t > 0:
            g_ap = g_u * e_mat[t]
            at_til = alpha_tilde[t]
            g_A0 += np.outer(at_til[0], g_ap[0])
            g_A1 += np.outer(at_til[1], g_ap[1])
            g_A2 += np.outer(at_til[2], g_ap[2])

            g_til = np.empty((n_s, n_b), dtype=np.float64)
            g_til[0] = g_ap[0] @ A0_T
            g_til[1] = g_ap[1] @ A1_T
            g_til[2] = g_ap[2] @ A2_T

            g_T_reg += alpha[t - 1] @ g_til.T
            g_alpha = T_reg @ g_til

    return g_ell, g_T_reg, (g_A0, g_A1, g_A2)


def prepare_switching_batch(
    sessions_bank: list[dict[str, Any]],
    semi_supervised: bool = True,
) -> dict[str, Any]:
    """Pack variable-length session dicts into contiguous padded `(T_max, S, ...)` batch tensors."""
    n_sess = len(sessions_bank)
    lengths = [int(sb["phi_h0_fs"].shape[0]) for sb in sessions_bank]
    t_max = max(lengths)

    act_st = np.zeros((n_sess, t_max), dtype=bool)
    ref_pad = np.zeros((t_max, n_sess), dtype=np.float64)
    valid_pad = np.zeros((t_max, n_sess), dtype=bool)
    reg_t_pad = np.zeros((t_max, n_sess), dtype=np.intp)
    reg_w_pad = np.zeros((t_max, n_sess), dtype=np.float64)

    c_pos_list, c_neg_list, rhf_f_list, phi_fs_list, dz_list = [], [], [], [], []
    for s_idx, sb in enumerate(sessions_bank):
        l_s = lengths[s_idx]
        act_st[s_idx, :l_s] = True
        ref_pad[:l_s, s_idx] = np.asarray(sb["ref_seq"], dtype=np.float64)
        valid_pad[:l_s, s_idx] = np.asarray(sb["valid_mask"], dtype=bool)
        if semi_supervised and "reg_target" in sb and "reg_weight" in sb:
            reg_t_pad[:l_s, s_idx] = np.asarray(sb["reg_target"], dtype=np.intp)
            reg_w_pad[:l_s, s_idx] = np.asarray(sb["reg_weight"], dtype=np.float64)
        c_pos_list.append(np.asarray(sb["C_pos"]))
        c_neg_list.append(np.asarray(sb["C_neg"]))
        rhf_f_list.append(np.asarray(sb["r_hf_frame"]))
        phi_fs_list.append(np.asarray(sb["phi_h0_fs"], dtype=np.float64))
        dz_list.append(sb["dz_reg_feat"] if "dz_reg_feat" in sb else extract_deadzone_regime_features(sb))

    n_val = np.maximum(1.0, np.sum(valid_pad, axis=0).astype(np.float64))
    w_reg_tot = float(np.sum(reg_w_pad)) if semi_supervised else 0.0
    return {
        "n_sess": n_sess,
        "t_max": t_max,
        "act_st": act_st,
        "ref_pad": ref_pad,
        "valid_pad": valid_pad,
        "n_val": n_val,
        "reg_t_pad": reg_t_pad,
        "reg_w_pad": reg_w_pad,
        "w_reg_tot": w_reg_tot,
        "C_pos_act": np.concatenate(c_pos_list, axis=0),
        "C_neg_act": np.concatenate(c_neg_list, axis=0),
        "r_hf_frame_act": np.concatenate(rhf_f_list, axis=0),
        "phi_h0_fs_act": np.concatenate(phi_fs_list, axis=0),
        "dz_act": np.concatenate(dz_list, axis=0),
    }


class SwitchingRBMHMM:
    """Unified 3-Mode Differentiable Switching State-Space HMM (`M12a` Unsup & `M12b` SemiSup).

    Joint 219-state `(f_t, s_t)` with `s_t in {Clean, Active-RBM, Quiet-Pause}`:
      - Rate salience: `M1b` intra-window Frame-Doppler soft excision + FilterSafe 5-tap stencil.
      - Dead-zone regime log-emissions over `(r_hf, d_arc, r_lf_drift, a_rel_log, r_p_win)`.
      - Learned 3x3 regime transition matrix `T_reg` & regime-conditioned rate transitions `A_{s_t}`.
      - Exact analytical BPTT through all 219 states and Frame-Doppler excision.
    """

    def __init__(
        self,
        semi_supervised: bool = True,
        grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
        reg_l2: float = 5e-3,
    ) -> None:
        self.semi_supervised = bool(semi_supervised)
        self.grid_bpm = np.asarray(grid_bpm, dtype=np.float64).ravel()
        self.reg_l2 = float(reg_l2)
        self.params, self.bounds = self._init_params_and_bounds()
        self.n_params = int(self.params.size)
        self.train_history_: dict[str, Any] = {}

    def _init_params_and_bounds(self) -> tuple[np.ndarray, list[tuple[float, float]]]:
        # 30 parameters total:
        # [0..2]: w_fs(3) [w1, w5, w6]; [3..4]: k1, k2; [5..6]: M1b(lam_hf, tau_hf)
        # [7..9]: log_sig_slow(Clean, RBM, Pause); [10..11]: log_sig_jump, logit_pi
        # [12..17]: T_reg off-diag logits [L01, L02, L10, L12, L20, L21]
        # [18..19]: logit_gamma_rbm, logit_gamma_pause
        # [20..25]: Active-RBM deadzone [b1, w_hf, w_arc, w_lf, w_arel_pos, w_rp]
        # [26..29]: Quiet-Pause deadzone [b2, c2_rp, c2_drop, c2_mot]
        init = np.array([
            2.2, 3.8, -0.4, 0.0, 0.0,            # FilterSafe emissions (5)
            15.0, 0.115,                         # M1b Frame-Doppler excision (2)
            np.log(2.2), np.log(0.9), np.log(1.0), np.log(12.0), -3.5,  # Rate transitions (5)
            -4.2, -3.8, -2.0, -4.0, -2.2, -4.0,  # 3x3 T_reg logits (6)
            -1.0, 0.0,                           # gamma_rbm, gamma_pause logits (2)
            -4.2, 2.5, 1.5, 1.5, 2.0, 1.0,       # RBM dead-zone emission (6)
            -2.8, 2.2, 0.5, 2.5,                 # Pause dead-zone emission (4)
        ], dtype=np.float64)
        bounds: list[tuple[float, float]] = [
            (2.0, 6.0), (2.0, 6.0), (-0.5, 0.5), (0.0, 0.02), (0.0, 0.02),
            (0.0, 80.0), (0.105, 0.250),
            (np.log(1.0), np.log(6.0)), (np.log(0.25), np.log(4.0)), (np.log(0.25), np.log(4.0)),
            (np.log(4.0), np.log(35.0)), (-8.0, 0.0),
            (-6.5, -3.0), (-6.0, -2.5), (-6.0, 1.0), (-6.0, 1.0), (-6.0, 1.0), (-6.0, 1.0),
            (-5.0, 3.0), (-1.5, 3.0),
            (-7.0, -2.5), (0.0, 8.0), (0.0, 8.0), (0.0, 8.0), (0.0, 8.0), (0.0, 8.0),
            (-5.0, -1.8), (0.5, 8.0), (0.0, 8.0), (0.0, 8.0),
        ]
        return init, bounds

    def _build_joint_emissions(
        self,
        sb: dict[str, Any],
        p: np.ndarray,
        lin_op: R.LinearSynthesisSpectrumOperator,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        w_fs = p[:3]
        k1, k2 = float(p[3]), float(p[4])
        lam_hf, tau_hf = float(p[5]), float(p[6])

        phi_exc, frm_cache = R.forward_frame_doppler_ch0(
            sb["C_pos"], sb["C_neg"], sb["r_hf_frame"], lam_hf, tau_hf, lin_op
        )
        phi_fs = np.empty_like(sb["phi_h0_fs"])
        phi_fs[:, :, 0] = phi_exc
        phi_fs[:, :, 1] = sb["phi_h0_fs"][:, :, 1]
        phi_fs[:, :, 2] = sb["phi_h0_fs"][:, :, 2]
        ell_fs, s_pad = D._symmetric_edge_conv5(phi_fs @ w_fs, k1, k2)

        sig_rbm = float(expit(p[18]))
        sig_pau = float(expit(p[19]))
        gam_rbm = 0.35 * sig_rbm
        gam_pau = 0.65 * sig_pau

        dz_feat = sb["dz_reg_feat"] if "dz_reg_feat" in sb else extract_deadzone_regime_features(sb)
        # dz_feat cols: 0:dz_rhf, 1:dz_darc, 2:dz_rlf, 3:dz_arel_pos, 4:dz_rp, 5:dz_arel_neg
        psi_reg = np.zeros((ell_fs.shape[0], 3), dtype=np.float64)
        psi_reg[:, 1] = p[20] + dz_feat[:, :5] @ p[21:26]
        # Exclude dz_darc from State 2 motion suppression (low signal during pause inflates d_arc)
        mot_sum = dz_feat[:, 0] + dz_feat[:, 2] + dz_feat[:, 3]
        psi_reg[:, 2] = p[26] + p[27] * dz_feat[:, 4] + p[28] * dz_feat[:, 5] - p[29] * mot_sum

        def _log_softmax(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            zm = z - np.max(z, axis=1, keepdims=True)
            ez = np.exp(zm)
            sz = np.sum(ez, axis=1, keepdims=True)
            return zm - np.log(sz), ez / sz

        lsm0, sm0 = _log_softmax(ell_fs)
        lsm1, sm1 = _log_softmax(gam_rbm * ell_fs)
        lsm2, sm2 = _log_softmax(gam_pau * ell_fs)

        ell_joint = np.empty((ell_fs.shape[0], 3, self.grid_bpm.size), dtype=np.float64)
        ell_joint[:, 0, :] = lsm0
        ell_joint[:, 1, :] = lsm1 + psi_reg[:, 1:2]
        ell_joint[:, 2, :] = lsm2 + psi_reg[:, 2:3]

        cache = {
            "phi_fs": phi_fs,
            "s_pad": s_pad,
            "ell_fs": ell_fs,
            "sm0": sm0,
            "sm1": sm1,
            "sm2": sm2,
            "frm_cache": frm_cache,
            "gam_rbm": gam_rbm,
            "gam_pau": gam_pau,
            "sig_rbm": sig_rbm,
            "sig_pau": sig_pau,
            "dz_feat": dz_feat,
            "mot_sum": mot_sum,
        }
        return ell_joint, cache

    def _regularization_and_grad(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        if self.reg_l2 <= 0.0:
            return 0.0, np.zeros_like(p)
        prior, _ = self._init_params_and_bounds()
        prior[5] = 0.0  # shrink M1b lambda toward 0 unless needed
        w = np.full_like(p, 0.25 * self.reg_l2)
        w[5] = 0.001 * self.reg_l2
        w[7:12] = 0.05 * self.reg_l2
        w[12:18] = 0.05 * self.reg_l2
        w[20:30] = 0.05 * self.reg_l2
        diff = p - prior
        return float(np.sum(w * (diff ** 2))), 2.0 * w * diff

    def loss_and_grad(
        self,
        params: np.ndarray,
        sessions_bank: list[dict[str, Any]],
        lin_op: R.LinearSynthesisSpectrumOperator,
        huber_delta: float = 5.0,
        reg_ce_weight: float = 0.8,
    ) -> tuple[float, np.ndarray]:
        p = np.asarray(params, dtype=np.float64).ravel()
        k1, k2 = float(p[3]), float(p[4])
        A0, (dA0_s, dA0_j, dA0_p) = D.build_mixture_transition_and_grad(self.grid_bpm, p[7], p[10], p[11])
        A1, (dA1_s, dA1_j, dA1_p) = D.build_mixture_transition_and_grad(self.grid_bpm, p[8], p[10], p[11])
        A2, (dA2_s, dA2_j, dA2_p) = D.build_mixture_transition_and_grad(self.grid_bpm, p[9], p[10], p[11])
        A_mats = (A0, A1, A2)

        T_reg, dT_reg = build_regime_transition_and_grad(p[12:18])

        n_sess = float(len(sessions_bank))
        total_loss = 0.0
        total_grad = np.zeros_like(p)
        g_T_acc = np.zeros_like(T_reg)
        g_A0_acc = np.zeros_like(A0)
        g_A1_acc = np.zeros_like(A1)
        g_A2_acc = np.zeros_like(A2)

        w_reg_tot = 0.0
        if self.semi_supervised:
            w_reg_tot = max(1e-12, float(sum(float(np.sum(sb["reg_weight"])) for sb in sessions_bank)))

        for sb in sessions_bank:
            ell_joint, e_cache = self._build_joint_emissions(sb, p, lin_op)
            preds, f_cache = forward_switching_hmm_and_bptt(ell_joint, T_reg, A_mats, self.grid_bpm)
            yhat = preds["est_mmse"]
            vm = sb["valid_mask"]
            n_val = max(1, int(np.sum(vm)))
            err = np.where(vm, yhat - sb["ref_seq"], 0.0)

            d = float(huber_delta)
            s_root = np.sqrt(1.0 + (err / d) ** 2)
            loss_r = float(np.sum(np.where(vm, (d ** 2) * (s_root - 1.0), 0.0)) / float(n_val))
            total_loss += loss_r / n_sess
            g_yhat = np.where(vm, err / (n_sess * float(n_val) * s_root), 0.0)

            g_p_reg = np.zeros((ell_joint.shape[0], 3), dtype=np.float64)
            if self.semi_supervised and "reg_target" in sb and "reg_weight" in sb:
                rw = np.asarray(sb["reg_weight"], dtype=np.float64)
                rt = np.asarray(sb["reg_target"], dtype=np.intp)
                p_reg_eps = preds["p_reg"] + 1e-12
                idx_t = np.arange(ell_joint.shape[0])
                ce = -np.log(p_reg_eps[idx_t, rt])
                total_loss += float(reg_ce_weight) * float(np.sum(rw * ce)) / w_reg_tot
                g_p_reg[idx_t, rt] = -(float(reg_ce_weight) * rw / w_reg_tot) / p_reg_eps[idx_t, rt]

            g_ell_joint, g_T_s, (g_A0_s, g_A1_s, g_A2_s) = bptt_switching_hmm_adjoint(
                g_yhat, g_p_reg, T_reg, A_mats, self.grid_bpm, f_cache
            )
            g_T_acc += g_T_s
            g_A0_acc += g_A0_s
            g_A1_acc += g_A1_s
            g_A2_acc += g_A2_s

            # Adjoint through log-softmax normalization + dead-zone regime emissions & gammas
            g_z0 = g_ell_joint[:, 0, :] - e_cache["sm0"] * np.sum(g_ell_joint[:, 0, :], axis=1, keepdims=True)
            g_z1 = g_ell_joint[:, 1, :] - e_cache["sm1"] * np.sum(g_ell_joint[:, 1, :], axis=1, keepdims=True)
            g_z2 = g_ell_joint[:, 2, :] - e_cache["sm2"] * np.sum(g_ell_joint[:, 2, :], axis=1, keepdims=True)
            g_ell_fs = g_z0 + e_cache["gam_rbm"] * g_z1 + e_cache["gam_pau"] * g_z2
            ell_fs = e_cache["ell_fs"]
            sig_rbm = e_cache["sig_rbm"]
            sig_pau = e_cache["sig_pau"]
            total_grad[18] += float(np.sum(g_z1 * ell_fs)) * 0.35 * sig_rbm * (1.0 - sig_rbm)
            total_grad[19] += float(np.sum(g_z2 * ell_fs)) * 0.65 * sig_pau * (1.0 - sig_pau)

            g_psi1 = np.sum(g_ell_joint[:, 1, :], axis=1)
            g_psi2 = np.sum(g_ell_joint[:, 2, :], axis=1)
            dz_feat = e_cache["dz_feat"]
            total_grad[20] += float(np.sum(g_psi1))
            total_grad[21:26] += g_psi1 @ dz_feat[:, :5]
            total_grad[26] += float(np.sum(g_psi2))
            total_grad[27] += float(np.sum(g_psi2 * dz_feat[:, 4]))
            total_grad[28] += float(np.sum(g_psi2 * dz_feat[:, 5]))
            total_grad[29] += float(np.sum(g_psi2 * (-e_cache["mot_sum"])))

            # Adjoint through 5-tap edge conv & M1b Frame-Doppler excision
            g_spt, g_k1, g_k2 = D._symmetric_edge_conv5_grad(g_ell_fs, e_cache["s_pad"], k1, k2)
            total_grad[:3] += np.einsum("tb,tbc->c", g_spt, e_cache["phi_fs"])
            total_grad[3] += g_k1
            total_grad[4] += g_k2
            total_grad[5:7] += R.backward_frame_doppler_ch0(
                float(p[0]) * g_spt, e_cache["frm_cache"], lin_op
            )

        total_grad[7] += float(np.sum(g_A0_acc * dA0_s))
        total_grad[8] += float(np.sum(g_A1_acc * dA1_s))
        total_grad[9] += float(np.sum(g_A2_acc * dA2_s))
        total_grad[10] += float(np.sum(g_A0_acc * dA0_j) + np.sum(g_A1_acc * dA1_j) + np.sum(g_A2_acc * dA2_j))
        total_grad[11] += float(np.sum(g_A0_acc * dA0_p) + np.sum(g_A1_acc * dA1_p) + np.sum(g_A2_acc * dA2_p))
        for k in range(6):
            total_grad[12 + k] += float(np.sum(g_T_acc * dT_reg[k]))

        l_reg, g_reg = self._regularization_and_grad(p)
        return float(total_loss + l_reg), (total_grad + g_reg)

    def fit(
        self,
        sessions_bank: list[dict[str, Any]],
        lin_op: R.LinearSynthesisSpectrumOperator,
        maxiter: int = 40,
        huber_delta: float = 5.0,
        reg_ce_weight: float = 0.8,
        use_batched: bool = True,
    ) -> "SwitchingRBMHMM":
        if use_batched and len(sessions_bank) > 1:
            batch = prepare_switching_batch(sessions_bank, semi_supervised=self.semi_supervised)
            fun = lambda pv: self.batch_loss_and_grad(pv, batch, lin_op, huber_delta, reg_ce_weight)
        else:
            batch = None
            fun = lambda pv: self.loss_and_grad(pv, sessions_bank, lin_op, huber_delta, reg_ce_weight)
        lo_b = np.array([b[0] for b in self.bounds], dtype=np.float64)
        hi_b = np.array([b[1] for b in self.bounds], dtype=np.float64)
        x0 = np.clip(self.params.copy(), lo_b, hi_b)
        res = optimize.minimize(
            fun=fun,
            x0=x0,
            method="L-BFGS-B",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-7, "gtol": 1e-4},
        )
        del batch, fun
        self.params = np.asarray(res.x, dtype=np.float64)
        self.train_history_ = {
            "success": bool(res.success),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
        }
        return self

    def batch_loss_and_grad(
        self,
        params: np.ndarray,
        batch: dict[str, Any],
        lin_op: R.LinearSynthesisSpectrumOperator,
        huber_delta: float = 5.0,
        reg_ce_weight: float = 0.8,
    ) -> tuple[float, np.ndarray]:
        """BLAS-batched exact objective & BPTT gradient over padded `(T_max, S, 3, N_B)` batch."""
        p = np.asarray(params, dtype=np.float64).ravel()
        w_fs = p[:3]
        k1, k2 = float(p[3]), float(p[4])
        lam_hf, tau_hf = float(p[5]), float(p[6])

        A0, (dA0_s, dA0_j, dA0_p) = D.build_mixture_transition_and_grad(self.grid_bpm, p[7], p[10], p[11])
        A1, (dA1_s, dA1_j, dA1_p) = D.build_mixture_transition_and_grad(self.grid_bpm, p[8], p[10], p[11])
        A2, (dA2_s, dA2_j, dA2_p) = D.build_mixture_transition_and_grad(self.grid_bpm, p[9], p[10], p[11])
        A_stack = np.stack([A0, A1, A2], axis=0)  # (3, 73, 73)
        A_stack_T = np.ascontiguousarray(A_stack.transpose(0, 2, 1))
        T_reg, dT_reg = build_regime_transition_and_grad(p[12:18])
        T_reg_T = np.ascontiguousarray(T_reg.T)

        n_sess = int(batch["n_sess"])
        t_max = int(batch["t_max"])
        n_b = int(self.grid_bpm.size)
        act_st = batch["act_st"]  # (S, T_max)

        n_act = int(batch["phi_h0_fs_act"].shape[0])
        phi_exc_act = np.empty((n_act, n_b), dtype=np.float64)
        chunk = 512
        for s0 in range(0, n_act, chunk):
            s1 = min(n_act, s0 + chunk)
            ph_c, _ = R.forward_frame_doppler_ch0(
                batch["C_pos_act"][s0:s1], batch["C_neg_act"][s0:s1],
                batch["r_hf_frame_act"][s0:s1], lam_hf, tau_hf, lin_op,
            )
            phi_exc_act[s0:s1] = ph_c
        phi_fs_act = np.empty_like(batch["phi_h0_fs_act"])
        phi_fs_act[:, :, 0] = phi_exc_act
        phi_fs_act[:, :, 1] = batch["phi_h0_fs_act"][:, :, 1]
        phi_fs_act[:, :, 2] = batch["phi_h0_fs_act"][:, :, 2]

        s_pt_act = phi_fs_act @ w_fs  # (N_act, 73)
        ell_fs_act, s_pad_act = D._symmetric_edge_conv5(s_pt_act, k1, k2)

        sig_rbm = float(expit(p[18]))
        sig_pau = float(expit(p[19]))
        gam_rbm = 0.35 * sig_rbm
        gam_pau = 0.65 * sig_pau

        dz_act = batch["dz_act"]
        psi1_act = p[20] + dz_act[:, :5] @ p[21:26]
        mot_act = dz_act[:, 0] + dz_act[:, 2] + dz_act[:, 3]
        psi2_act = p[26] + p[27] * dz_act[:, 4] + p[28] * dz_act[:, 5] - p[29] * mot_act

        def _log_softmax_b(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            zm = z - np.max(z, axis=1, keepdims=True)
            ez = np.exp(zm)
            sz = np.sum(ez, axis=1, keepdims=True)
            return zm - np.log(sz), ez / sz

        lsm0, sm0 = _log_softmax_b(ell_fs_act)
        lsm1, sm1 = _log_softmax_b(gam_rbm * ell_fs_act)
        lsm2, sm2 = _log_softmax_b(gam_pau * ell_fs_act)

        ell_joint_st = np.zeros((n_sess, t_max, 3, n_b), dtype=np.float64)
        ell_joint_act = np.empty((phi_fs_act.shape[0], 3, n_b), dtype=np.float64)
        ell_joint_act[:, 0, :] = lsm0
        ell_joint_act[:, 1, :] = lsm1 + psi1_act[:, None]
        ell_joint_act[:, 2, :] = lsm2 + psi2_act[:, None]
        ell_joint_st[act_st] = ell_joint_act
        ell_joint = np.ascontiguousarray(ell_joint_st.transpose(1, 0, 2, 3))  # (T_max, S, 3, 73)

        l_shift = ell_joint - np.max(ell_joint, axis=(2, 3), keepdims=True)
        e_mat = np.exp(l_shift)

        alpha = np.empty((t_max, n_sess, 3, n_b), dtype=np.float64)
        alpha_tilde = np.empty((t_max, n_sess, 3, n_b), dtype=np.float64)
        c_norm = np.empty((t_max, n_sess), dtype=np.float64)

        pi_reg0 = np.array([0.90, 0.05, 0.05], dtype=np.float64)[None, :, None]
        a0 = np.broadcast_to(pi_reg0 / float(n_b), (n_sess, 3, n_b)).copy()
        alpha_tilde[0] = a0
        u0 = a0 * e_mat[0]
        c0 = np.sum(u0, axis=(1, 2))
        bad0 = (~np.isfinite(c0)) | (c0 <= 0.0)
        c0_safe = np.where(bad0, 1.0, c0)
        alpha[0] = np.where(bad0[:, None, None], a0, u0 / c0_safe[:, None, None])
        c_norm[0] = c0_safe

        for t in range(1, t_max):
            at_til = T_reg_T @ alpha[t - 1]  # (S, 3, 73) via BLAS broadcast
            alpha_tilde[t] = at_til
            ap = np.matmul(at_til.transpose(1, 0, 2), A_stack).transpose(1, 0, 2)
            ut = ap * e_mat[t]
            ct = np.sum(ut, axis=(1, 2))
            bad = (~np.isfinite(ct)) | (ct <= 0.0)
            ct_safe = np.where(bad, 1.0, ct)
            alpha[t] = np.where(bad[:, None, None], a0, ut / ct_safe[:, None, None])
            c_norm[t] = ct_safe

        p_rate = np.sum(alpha, axis=2)  # (T_max, S, 73)
        p_reg = np.sum(alpha, axis=3)   # (T_max, S, 3)
        yhat = p_rate @ self.grid_bpm   # (T_max, S)

        vm = batch["valid_pad"]         # (T_max, S)
        n_val = batch["n_val"]          # (S,)
        err = np.where(vm, yhat - batch["ref_pad"], 0.0)
        d = float(huber_delta)
        s_root = np.sqrt(1.0 + (err / d) ** 2)
        loss_per_s = np.sum(np.where(vm, (d ** 2) * (s_root - 1.0), 0.0), axis=0) / n_val
        total_loss = float(np.mean(loss_per_s))
        g_yhat = np.where(vm, err / (float(n_sess) * n_val[None, :] * s_root), 0.0)

        g_p_reg = np.zeros((t_max, n_sess, 3), dtype=np.float64)
        if self.semi_supervised and batch["w_reg_tot"] > 0.0:
            rw = batch["reg_w_pad"]  # (T_max, S)
            rt = batch["reg_t_pad"]  # (T_max, S)
            pr_eps = p_reg + 1e-12
            t_idx = np.arange(t_max)[:, None]
            s_idx = np.arange(n_sess)[None, :]
            ce = -np.log(pr_eps[t_idx, s_idx, rt])
            total_loss += float(reg_ce_weight) * float(np.sum(rw * ce)) / batch["w_reg_tot"]
            g_p_reg[t_idx, s_idx, rt] = -(float(reg_ce_weight) * rw / batch["w_reg_tot"]) / pr_eps[t_idx, s_idx, rt]

        g_ell = np.empty_like(alpha)
        g_ap_all = np.zeros_like(alpha)
        g_til_all = np.zeros_like(alpha)
        g_alpha = np.zeros((n_sess, 3, n_b), dtype=np.float64)
        for t in range(t_max - 1, -1, -1):
            g_alpha += g_yhat[t, :, None, None] * self.grid_bpm[None, None, :] + g_p_reg[t, :, :, None]
            al_t = alpha[t]
            dot_ga = np.sum(g_alpha * al_t, axis=(1, 2), keepdims=True)
            g_ell[t] = al_t * (g_alpha - dot_ga)
            if t > 0:
                g_u = (g_alpha - dot_ga) / c_norm[t, :, None, None]
                g_ap = g_u * e_mat[t]
                g_ap_all[t] = g_ap
                g_til = np.matmul(g_ap.transpose(1, 0, 2), A_stack_T).transpose(1, 0, 2)
                g_til_all[t] = g_til
                g_alpha = T_reg @ g_til

        # BLAS dgemm accumulations for g_A_stack (3, 73, 73) and g_T_acc (3, 3)
        n_ts = (t_max - 1) * n_sess
        at_3 = np.ascontiguousarray(alpha_tilde[1:].reshape(n_ts, 3, n_b).transpose(1, 2, 0))
        gap_3 = np.ascontiguousarray(g_ap_all[1:].reshape(n_ts, 3, n_b).transpose(1, 0, 2))
        g_A_stack = np.matmul(at_3, gap_3)  # (3, 73, 73)

        al_3 = np.ascontiguousarray(alpha[:-1].transpose(2, 0, 1, 3)).reshape(3, n_ts * n_b)
        gt_3 = np.ascontiguousarray(g_til_all[1:].transpose(2, 0, 1, 3)).reshape(3, n_ts * n_b)
        g_T_acc = al_3 @ gt_3.T  # (3, 3)

        g_ell_act = g_ell.transpose(1, 0, 2, 3)[act_st]  # (N_act, 3, 73)
        del l_shift, e_mat, alpha, alpha_tilde, g_ap_all, g_til_all, at_3, gap_3, al_3, gt_3, g_ell
        g_z0 = g_ell_act[:, 0, :] - sm0 * np.sum(g_ell_act[:, 0, :], axis=1, keepdims=True)
        g_z1 = g_ell_act[:, 1, :] - sm1 * np.sum(g_ell_act[:, 1, :], axis=1, keepdims=True)
        g_z2 = g_ell_act[:, 2, :] - sm2 * np.sum(g_ell_act[:, 2, :], axis=1, keepdims=True)
        g_ell_fs = g_z0 + gam_rbm * g_z1 + gam_pau * g_z2

        total_grad = np.zeros_like(p)
        total_grad[18] = float(np.sum(g_z1 * ell_fs_act)) * 0.35 * sig_rbm * (1.0 - sig_rbm)
        total_grad[19] = float(np.sum(g_z2 * ell_fs_act)) * 0.65 * sig_pau * (1.0 - sig_pau)

        g_psi1 = np.sum(g_ell_act[:, 1, :], axis=1)
        g_psi2 = np.sum(g_ell_act[:, 2, :], axis=1)
        total_grad[20] = float(np.sum(g_psi1))
        total_grad[21:26] = g_psi1 @ dz_act[:, :5]
        total_grad[26] = float(np.sum(g_psi2))
        total_grad[27] = float(np.sum(g_psi2 * dz_act[:, 4]))
        total_grad[28] = float(np.sum(g_psi2 * dz_act[:, 5]))
        total_grad[29] = float(np.sum(g_psi2 * (-mot_act)))

        g_spt, g_k1, g_k2 = D._symmetric_edge_conv5_grad(g_ell_fs, s_pad_act, k1, k2)
        total_grad[:3] = np.einsum("tb,tbc->c", g_spt, phi_fs_act)
        total_grad[3] = g_k1
        total_grad[4] = g_k2
        g_frm_tot = np.zeros(2, dtype=np.float64)
        g_phi_exc_tot = float(p[0]) * g_spt
        for s0 in range(0, n_act, chunk):
            s1 = min(n_act, s0 + chunk)
            _, fc_c = R.forward_frame_doppler_ch0(
                batch["C_pos_act"][s0:s1], batch["C_neg_act"][s0:s1],
                batch["r_hf_frame_act"][s0:s1], lam_hf, tau_hf, lin_op,
            )
            g_frm_tot += R.backward_frame_doppler_ch0(g_phi_exc_tot[s0:s1], fc_c, lin_op)
        total_grad[5:7] = g_frm_tot

        g_A0_acc, g_A1_acc, g_A2_acc = g_A_stack[0], g_A_stack[1], g_A_stack[2]
        total_grad[7] = float(np.sum(g_A0_acc * dA0_s))
        total_grad[8] = float(np.sum(g_A1_acc * dA1_s))
        total_grad[9] = float(np.sum(g_A2_acc * dA2_s))
        total_grad[10] = float(np.sum(g_A0_acc * dA0_j) + np.sum(g_A1_acc * dA1_j) + np.sum(g_A2_acc * dA2_j))
        total_grad[11] = float(np.sum(g_A0_acc * dA0_p) + np.sum(g_A1_acc * dA1_p) + np.sum(g_A2_acc * dA2_p))
        for k in range(6):
            total_grad[12 + k] = float(np.sum(g_T_acc * dT_reg[k]))

        l_reg, g_reg = self._regularization_and_grad(p)
        return float(total_loss + l_reg), (total_grad + g_reg)

    def predict_session(
        self,
        sb: dict[str, Any],
        lin_op: R.LinearSynthesisSpectrumOperator,
    ) -> dict[str, np.ndarray]:
        p = self.params
        A0, _ = D.build_mixture_transition_and_grad(self.grid_bpm, p[7], p[10], p[11])
        A1, _ = D.build_mixture_transition_and_grad(self.grid_bpm, p[8], p[10], p[11])
        A2, _ = D.build_mixture_transition_and_grad(self.grid_bpm, p[9], p[10], p[11])
        T_reg, _ = build_regime_transition_and_grad(p[12:18])
        ell_joint, _ = self._build_joint_emissions(sb, p, lin_op)
        preds, _ = forward_switching_hmm_and_bptt(ell_joint, T_reg, (A0, A1, A2), self.grid_bpm)
        return preds

    def interpretable_params(self) -> dict[str, Any]:
        p = self.params
        T_reg, _ = build_regime_transition_and_grad(p[12:18])
        return {
            "n_params": int(p.size),
            "w1_p1_clean": float(p[0]),
            "w5_anchor": float(p[1]),
            "w6_p1_raw": float(p[2]),
            "lambda_hf": float(p[5]),
            "tau_hf": float(p[6]),
            "sigma_slow_clean_bpm": float(np.exp(p[7])),
            "sigma_slow_rbm_bpm": float(np.exp(p[8])),
            "sigma_slow_pause_bpm": float(np.exp(p[9])),
            "sigma_jump_bpm": float(np.exp(p[10])),
            "pi_jump": float(expit(p[11])),
            "gamma_rbm": float(0.35 * expit(p[18])),
            "gamma_pause": float(0.65 * expit(p[19])),
            "b1_rbm": float(p[20]),
            "w1_dz_rbm": [float(x) for x in p[21:26]],
            "b2_pause": float(p[26]),
            "c2_rp": float(p[27]),
            "c2_drop": float(p[28]),
            "c2_mot": float(p[29]),
            "T_reg_diag": [float(T_reg[i, i]) for i in range(3)],
            "T_reg_matrix": T_reg.tolist(),
        }


# ---------------------------------------------------------------------------
# 5. Mondrian (Regime-Conditioned) Hierarchical Conformal Engine
# ---------------------------------------------------------------------------

def evaluate_mondrian_rbm_conformal(
    cohort: str,
    models_dict: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    ref_valid_map: dict[str, tuple[np.ndarray, np.ndarray]],
    causal_rbm_regime_map: dict[str, np.ndarray] | None = None,
    alpha: float = 0.20,
    min_sd_floor_bpm: float = 1.0,
    fold_regime_maps: dict[int, dict[str, np.ndarray]] | None = None,
    clip_bounds_bpm: tuple[float, float] = (18.0, 90.0),
) -> dict[str, Any]:
    """Evaluate 80% `C5` unsplit & `C5_prod` product-valid Mondrian conformal prediction.

    Partitions valid windows causally into `Clean` (`regime==False`) vs. `Active-RBM`
    (`regime==True`) and calibrates separate patient-exchangeable normalized quantiles
    `q_hat_clean` and `q_hat_rbm` on each LOPO fold (`Vovk et al., 2005`; `Dunn et al., 2023`),
    comparing conditional coverage & width (both unclipped and physically clipped to
    `[18.0, 90.0]` bpm, window-pooled and patient-macro) against unstratified `C5` / `C5_prod`.

    Supports either a static zero-parameter per-session `causal_rbm_regime_map` OR an optional
    `fold_regime_maps` dict keyed by held-out `patient_id` so each fold uses strictly
    held-out-patient-free regime labels.
    """
    if causal_rbm_regime_map is None and fold_regime_maps is None:
        raise ValueError("Either causal_rbm_regime_map or fold_regime_maps must be provided.")

    sessions = [m for m in IO.get_cohort_sessions(cohort, include_zero_valid=False) if np.any(ref_valid_map[m][1])]
    folds = [f for f in IO.iter_lopo_folds(cohort) if any(m in sessions for m in f.test_sessions)]
    target_cov = 1.0 - float(alpha)
    q_in_prod = float(np.sqrt(target_cov))
    alpha_out_prod = float(1.0 - q_in_prod)
    lo_clip, hi_clip = float(clip_bounds_bpm[0]), float(clip_bounds_bpm[1])

    def _fold_rbm_valid(pid: int) -> dict[str, np.ndarray]:
        src = (
            fold_regime_maps[pid]
            if (fold_regime_maps is not None and pid in fold_regime_maps)
            else causal_rbm_regime_map
        )
        if src is None:
            raise ValueError(f"Missing regime map for held-out patient_id={pid}")
        return {m: np.asarray(src[m][ref_valid_map[m][1]], dtype=bool) for m in sessions}

    fold_rbm_cache: dict[int, dict[str, np.ndarray]] = {
        int(f.patient_id): _fold_rbm_valid(int(f.patient_id)) for f in folds
    }

    results_by_model: dict[str, Any] = {}
    for m_name, (preds_sess, sd_sess) in models_dict.items():
        yhat_v: dict[str, np.ndarray] = {}
        ref_v: dict[str, np.ndarray] = {}
        abs_err: dict[str, np.ndarray] = {}
        sd_sc: dict[str, np.ndarray] = {}
        norm_err: dict[str, np.ndarray] = {}
        for m in sessions:
            rf, vv = ref_valid_map[m]
            yh = np.asarray(preds_sess[m][vv], dtype=np.float64)
            rv = np.asarray(rf[vv], dtype=np.float64)
            ae = np.abs(yh - rv)
            sd = np.maximum(np.asarray(sd_sess[m][vv], dtype=np.float64), float(min_sd_floor_bpm))
            yhat_v[m] = yh
            ref_v[m] = rv
            abs_err[m] = ae
            sd_sc[m] = sd
            norm_err[m] = ae / sd

        def _run_variant(use_prod: bool) -> dict[str, Any]:
            q_lvl = q_in_prod if use_prod else target_cov
            a_out = alpha_out_prod if use_prod else float(alpha)

            pool_all_hits, pool_cl_hits, pool_rb_hits = [], [], []
            pool_all_hc, pool_cl_hc, pool_rb_hc = [], [], []
            pool_all_w, pool_cl_w, pool_rb_w = [], [], []
            pool_all_wc, pool_cl_wc, pool_rb_wc = [], [], []

            mond_all_hits, mond_cl_hits, mond_rb_hits = [], [], []
            mond_all_hc, mond_cl_hc, mond_rb_hc = [], [], []
            mond_all_w, mond_cl_w, mond_rb_w = [], [], []
            mond_all_wc, mond_cl_wc, mond_rb_wc = [], [], []

            pat_cov_pool, pat_cov_pool_c, pat_cov_pool_rbm = [], [], []
            pat_cov_mond, pat_cov_mond_c, pat_cov_mond_rbm = [], [], []
            pat_w_pool, pat_wc_pool = [], []
            pat_w_pool_cl, pat_wc_pool_cl, pat_w_pool_rbm, pat_wc_pool_rbm = [], [], [], []
            pat_w_mond, pat_wc_mond = [], []
            pat_w_mond_cl, pat_wc_mond_cl, pat_w_mond_rbm, pat_wc_mond_rbm = [], [], [], []
            fold_rows = []

            for fold in folds:
                pid = int(fold.patient_id)
                rbm_v = fold_rbm_cache[pid]
                tr_ms = [m for m in fold.train_sessions if m in sessions]
                te_ms = [m for m in fold.test_sessions if m in sessions]
                tr_pats = sorted({IO.patient_id_of(m) for m in tr_ms})

                te_yh = np.concatenate([yhat_v[m] for m in te_ms])
                te_rf = np.concatenate([ref_v[m] for m in te_ms])
                te_ae = np.concatenate([abs_err[m] for m in te_ms])
                te_sd = np.concatenate([sd_sc[m] for m in te_ms])
                te_rb = np.concatenate([rbm_v[m] for m in te_ms])
                te_cl = ~te_rb

                # Unstratified C5 / C5_prod baseline
                pat_qs_all = np.array([
                    float(np.quantile(np.concatenate([norm_err[m] for m in tr_ms if IO.patient_id_of(m) == p]), q_lvl))
                    for p in tr_pats
                ], dtype=np.float64)
                q_all, idx_all, vac_all = UQ.empirical_order_statistic(pat_qs_all, a_out)
                rad_all = q_all * te_sd
                h_all = te_ae <= rad_all
                w_all = 2.0 * rad_all
                lo_all = np.clip(te_yh - rad_all, lo_clip, hi_clip)
                hi_all = np.clip(te_yh + rad_all, lo_clip, hi_clip)
                wc_all = np.maximum(0.0, hi_all - lo_all)
                hc_all = (te_rf >= lo_all - 1e-12) & (te_rf <= hi_all + 1e-12)

                pool_all_hits.append(h_all); pool_all_hc.append(hc_all)
                pool_all_w.append(w_all); pool_all_wc.append(wc_all)
                pat_cov_pool.append(float(np.mean(h_all)))
                pat_cov_pool_c.append(float(np.mean(hc_all)))
                pat_w_pool.append(float(np.mean(w_all)))
                pat_wc_pool.append(float(np.mean(wc_all)))
                if np.any(te_cl):
                    pool_cl_hits.append(h_all[te_cl]); pool_cl_hc.append(hc_all[te_cl])
                    pool_cl_w.append(w_all[te_cl]); pool_cl_wc.append(wc_all[te_cl])
                    pat_w_pool_cl.append(float(np.mean(w_all[te_cl])))
                    pat_wc_pool_cl.append(float(np.mean(wc_all[te_cl])))
                if np.any(te_rb):
                    pool_rb_hits.append(h_all[te_rb]); pool_rb_hc.append(hc_all[te_rb])
                    pool_rb_w.append(w_all[te_rb]); pool_rb_wc.append(wc_all[te_rb])
                    pat_cov_pool_rbm.append(float(np.mean(h_all[te_rb])))
                    pat_w_pool_rbm.append(float(np.mean(w_all[te_rb])))
                    pat_wc_pool_rbm.append(float(np.mean(wc_all[te_rb])))

                # Mondrian stratified C5 / C5_prod (separate quantiles for Clean & Active-RBM)
                pat_qs_cl, pat_qs_rb = [], []
                for p in tr_pats:
                    p_ms = [m for m in tr_ms if IO.patient_id_of(m) == p]
                    ne_p = np.concatenate([norm_err[m] for m in p_ms])
                    rb_p = np.concatenate([rbm_v[m] for m in p_ms])
                    if np.sum(~rb_p) >= 3:
                        pat_qs_cl.append(float(np.quantile(ne_p[~rb_p], q_lvl)))
                    if np.sum(rb_p) >= 3:
                        pat_qs_rb.append(float(np.quantile(ne_p[rb_p], q_lvl)))

                q_cl, idx_cl, vac_cl = UQ.empirical_order_statistic(np.asarray(pat_qs_cl, dtype=np.float64), a_out)
                q_rb, idx_rb, vac_rb = UQ.empirical_order_statistic(np.asarray(pat_qs_rb, dtype=np.float64), a_out)
                if vac_rb:
                    q_rb = q_all
                if vac_cl:
                    q_cl = q_all

                q_vec = np.where(te_rb, q_rb, q_cl)
                rad_m = q_vec * te_sd
                h_m = te_ae <= rad_m
                w_m = 2.0 * rad_m
                lo_m = np.clip(te_yh - rad_m, lo_clip, hi_clip)
                hi_m = np.clip(te_yh + rad_m, lo_clip, hi_clip)
                wc_m = np.maximum(0.0, hi_m - lo_m)
                hc_m = (te_rf >= lo_m - 1e-12) & (te_rf <= hi_m + 1e-12)

                mond_all_hits.append(h_m); mond_all_hc.append(hc_m)
                mond_all_w.append(w_m); mond_all_wc.append(wc_m)
                pat_cov_mond.append(float(np.mean(h_m)))
                pat_cov_mond_c.append(float(np.mean(hc_m)))
                pat_w_mond.append(float(np.mean(w_m)))
                pat_wc_mond.append(float(np.mean(wc_m)))
                if np.any(te_cl):
                    mond_cl_hits.append(h_m[te_cl]); mond_cl_hc.append(hc_m[te_cl])
                    mond_cl_w.append(w_m[te_cl]); mond_cl_wc.append(wc_m[te_cl])
                    pat_w_mond_cl.append(float(np.mean(w_m[te_cl])))
                    pat_wc_mond_cl.append(float(np.mean(wc_m[te_cl])))
                if np.any(te_rb):
                    mond_rb_hits.append(h_m[te_rb]); mond_rb_hc.append(hc_m[te_rb])
                    mond_rb_w.append(w_m[te_rb]); mond_rb_wc.append(wc_m[te_rb])
                    pat_cov_mond_rbm.append(float(np.mean(h_m[te_rb])))
                    pat_w_mond_rbm.append(float(np.mean(w_m[te_rb])))
                    pat_wc_mond_rbm.append(float(np.mean(wc_m[te_rb])))

                fold_rows.append({
                    "patient_id": pid,
                    "k_cal_clean": int(len(pat_qs_cl)),
                    "k_cal_rbm": int(len(pat_qs_rb)),
                    "vacuous_clean": bool(vac_cl),
                    "vacuous_rbm": bool(vac_rb),
                    "q_all": None if vac_all else float(q_all),
                    "q_clean": None if vac_cl else float(q_cl),
                    "q_rbm": None if vac_rb else float(q_rb),
                    "mean_width_all_bpm": None if vac_all else float(np.mean(w_all)),
                    "mean_width_all_clipped_bpm": None if vac_all else float(np.mean(wc_all)),
                    "mean_width_mond_bpm": None if (vac_all and vac_cl and vac_rb) else float(np.mean(w_m)),
                    "mean_width_mond_clipped_bpm": None if (vac_all and vac_cl and vac_rb) else float(np.mean(wc_m)),
                })

            def _stat(
                hits: list[np.ndarray],
                hits_clip: list[np.ndarray],
                widths: list[np.ndarray],
                widths_clip: list[np.ndarray],
            ) -> dict[str, float]:
                if not hits:
                    return {
                        "n": 0,
                        "coverage_pooled": float("nan"),
                        "coverage_clipped_pooled": float("nan"),
                        "mean_width_bpm": float("nan"),
                        "mean_width_clipped_bpm": float("nan"),
                    }
                hc = np.concatenate(hits)
                hcc = np.concatenate(hits_clip)
                wc = np.concatenate(widths)
                wcc = np.concatenate(widths_clip)
                return {
                    "n": int(hc.size),
                    "coverage_pooled": float(np.mean(hc)),
                    "coverage_clipped_pooled": float(np.mean(hcc)),
                    "mean_width_bpm": float(np.mean(wc)),
                    "mean_width_clipped_bpm": float(np.mean(wcc)),
                }

            u_ov = _stat(pool_all_hits, pool_all_hc, pool_all_w, pool_all_wc)
            u_rb = _stat(pool_rb_hits, pool_rb_hc, pool_rb_w, pool_rb_wc)
            u_cl = _stat(pool_cl_hits, pool_cl_hc, pool_cl_w, pool_cl_wc)
            m_ov = _stat(mond_all_hits, mond_all_hc, mond_all_w, mond_all_wc)
            m_rb = _stat(mond_rb_hits, mond_rb_hc, mond_rb_w, mond_rb_wc)
            m_cl = _stat(mond_cl_hits, mond_cl_hc, mond_cl_w, mond_cl_wc)
            return {
                "target_coverage": target_cov,
                "inner_quantile": q_lvl,
                "outer_alpha": a_out,
                "clip_bounds_bpm": [lo_clip, hi_clip],
                "unstratified": {
                    "overall": u_ov,
                    "clean_stratum": u_cl,
                    "active_rbm_stratum": u_rb,
                    "patient_mean_cov": float(np.mean(pat_cov_pool)),
                    "patient_mean_cov_clipped": float(np.mean(pat_cov_pool_c)),
                    "patient_mean_rbm_cov": float(np.mean(pat_cov_pool_rbm)) if pat_cov_pool_rbm else float("nan"),
                    "patient_mean_width_bpm": float(np.mean(pat_w_pool)),
                    "patient_mean_width_clipped_bpm": float(np.mean(pat_wc_pool)),
                    "patient_mean_clean_width_bpm": float(np.mean(pat_w_pool_cl)) if pat_w_pool_cl else float("nan"),
                    "patient_mean_clean_width_clipped_bpm": float(np.mean(pat_wc_pool_cl)) if pat_wc_pool_cl else float("nan"),
                    "patient_mean_rbm_width_bpm": float(np.mean(pat_w_pool_rbm)) if pat_w_pool_rbm else float("nan"),
                    "patient_mean_rbm_width_clipped_bpm": float(np.mean(pat_wc_pool_rbm)) if pat_wc_pool_rbm else float("nan"),
                    "cond_cov_gap_clean_minus_rbm": float(u_cl["coverage_pooled"] - u_rb["coverage_pooled"]),
                },
                "mondrian": {
                    "overall": m_ov,
                    "clean_stratum": m_cl,
                    "active_rbm_stratum": m_rb,
                    "patient_mean_cov": float(np.mean(pat_cov_mond)),
                    "patient_mean_cov_clipped": float(np.mean(pat_cov_mond_c)),
                    "patient_mean_rbm_cov": float(np.mean(pat_cov_mond_rbm)) if pat_cov_mond_rbm else float("nan"),
                    "patient_mean_width_bpm": float(np.mean(pat_w_mond)),
                    "patient_mean_width_clipped_bpm": float(np.mean(pat_wc_mond)),
                    "patient_mean_clean_width_bpm": float(np.mean(pat_w_mond_cl)) if pat_w_mond_cl else float("nan"),
                    "patient_mean_clean_width_clipped_bpm": float(np.mean(pat_wc_mond_cl)) if pat_wc_mond_cl else float("nan"),
                    "patient_mean_rbm_width_bpm": float(np.mean(pat_w_mond_rbm)) if pat_w_mond_rbm else float("nan"),
                    "patient_mean_rbm_width_clipped_bpm": float(np.mean(pat_wc_mond_rbm)) if pat_wc_mond_rbm else float("nan"),
                    "cond_cov_gap_clean_minus_rbm": float(m_cl["coverage_pooled"] - m_rb["coverage_pooled"]),
                    "all_folds_nonvacuous_clean": bool(all(not r["vacuous_clean"] for r in fold_rows)),
                    "all_folds_nonvacuous_rbm": bool(all(not r["vacuous_rbm"] for r in fold_rows)),
                },
                "folds": fold_rows,
            }

        results_by_model[m_name] = {
            "C5_unsplit_80pct": _run_variant(use_prod=False),
            "C5_prod_80pct": _run_variant(use_prod=True),
        }

    return {
        "cohort": cohort,
        "alpha": float(alpha),
        "target_coverage": target_cov,
        "clip_bounds_bpm": [lo_clip, hi_clip],
        "uses_fold_regime_maps": bool(fold_regime_maps is not None),
        "n_sessions": len(sessions),
        "n_patients": len(folds),
        "models": results_by_model,
    }
