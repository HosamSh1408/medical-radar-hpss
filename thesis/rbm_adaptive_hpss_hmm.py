"""Stage 5 (`EXP-5`): Differentiable Multi-Scale Soft-Mask HPSS (`Diff-MS-HPSS`),
Exact Linear Synthesis-Filter-Spectrum Operator, Percussive-Gated State-Space Coasting
(`RBM-Aware FilterSafe`), and Three-State Clinical Triage (Clean / RBM / Quiet Pause).

All mathematical operators, forward passes, and analytical adjoint Jacobians are implemented
deterministically in pure NumPy/SciPy (zero external deep-learning dependencies) while
preserving 100% read-only integrity of `paper_workspace/`, `beltrao_data/`, `external_data/`,
and Stages 0-4 artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import optimize
from scipy.ndimage import median_filter
from scipy.special import expit

from paper_workspace.src import config as C
from paper_workspace.src.demod import csd
from paper_workspace.src.estimation import dft_estimate, nls_estimate, psd_fft
from paper_workspace.src.filtering import autocorr_coarse, bandpass
from paper_workspace.src.rbm_nmf import istft_complex, stft_complex
from thesis import diff_hmm_and_foils as D
from thesis import viterbi_tracker as VT
from thesis import wp3_wp4_uncertainty_conformal as UQ

SCALES_MS_HPSS: tuple[tuple[int, int], ...] = (
    (5, 15),   # s=1: short-burst scale (5 s time, ~0.94 Hz freq)
    (7, 21),   # s=2: nominal locked H0 scale (7 s time, ~1.31 Hz freq)
    (13, 31),  # s=3: sustained-squirm scale (13 s time, ~1.94 Hz freq; 6.5 s median breakdown)
)

# Exact closed-form initialization matching nominal (7, 21), gamma=2 FitzGerald Wiener HPSS:
# psi = (gamma_1, gamma_2, gamma_3, beta_M, kappa_frm)
PSI0_LOCKED_HPSS: np.ndarray = np.array([0.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float64)

LP_NORM_POWER: float = 24.0
SAL_EPS0: float = 1e-3


def _exact_sigmoid_array(z: np.ndarray) -> np.ndarray:
    """Overflow-safe IEEE-754 logistic sigmoid using C-vectorized `scipy.special.expit`."""
    return expit(np.asarray(z, dtype=np.float64))


@lru_cache(maxsize=8)
def passband_stft_indices(
    nfft: int = int(C.STFT_NFFT),
    fs: float = float(C.FS_RADAR),
    band_low_hz: float = 0.25,
    band_high_hz: float = 3.00,
) -> np.ndarray:
    """Return mirror-symmetric two-sided passband STFT bin indices (`F_band = 88` at 256/16 Hz).

    Selects `0.25 <= |f_k| < 3.00 Hz` (`k in {4..47} U {209..252}`, `44 + 44 = 88` bins),
    covering `[15.0, 176.25] bpm` while remaining strictly closed under `O(2)` complex
    conjugation / I-Q swap (`k <-> (-k) mod N_FFT`).
    """
    freqs = np.fft.fftfreq(int(nfft), d=1.0 / float(fs))
    pos = np.flatnonzero((freqs >= float(band_low_hz) - 1e-12) & (freqs < float(band_high_hz) - 1e-12))
    neg = (int(nfft) - pos) % int(nfft)
    neg_sorted = np.sort(neg)
    if pos.size != neg_sorted.size or not np.all(np.isin(neg_sorted, np.flatnonzero(freqs < 0.0))):
        raise RuntimeError("Passband STFT bin indices failed mirror-symmetry validation.")
    return np.concatenate([pos, neg_sorted]).astype(np.intp)


def _causal_or_bounded_time_median(mag_s: np.ndarray, l_harm: int, lookahead: int) -> np.ndarray:
    """Apply horizontal time-axis median filter with bounded future lookahead `la <= lookahead`."""
    lh = int(l_harm)
    la = min(max(0, int(lookahead)), (lh - 1) // 2)
    pad_left = lh - 1 - la
    # Note: for lh=7, la=3 -> pad_left=3, la=3 with mode='edge' matches
    # scipy.ndimage.median_filter(mag_s, size=(1, 7), mode='nearest') to < 1e-15.
    padded = np.pad(mag_s, ((0, 0), (pad_left, la)), mode="edge")
    win_view = np.lib.stride_tricks.sliding_window_view(padded, window_shape=lh, axis=1)
    return np.median(win_view, axis=2)


def extract_multiscale_hpss_bank(
    d_raw: np.ndarray,
    x_csd: np.ndarray | None = None,
    lookahead: int = 3,
    scales: tuple[tuple[int, int], ...] = SCALES_MS_HPSS,
) -> dict[str, Any]:
    """Extract multi-scale HPSS log-margins, frame/window percussive ratios & passband STFT.

    Parameters
    ----------
    d_raw:
        Bandpass-filtered complex 30-s radar window (`480` samples at `16 Hz`).
    x_csd:
        Optional pre-bandpass complex `CSD` 30-s window (`480` samples) used to compute the
        `O(2) x R_{>0}`-invariant high-frequency `[3.0, 7.5] Hz` Doppler splatter ratio `r_hf`.
        If omitted, `d_raw` is used (giving a near-zero `r_hf`).
    lookahead:
        Maximum STFT future frame lookahead (`3` matches locked `H0` 3.0-s lookahead;
        `0` enforces strictly frame-causal one-sided medians across all 3 scales).
    """
    arr = np.asarray(d_raw, dtype=np.complex128).ravel()
    X, mag, _ = stft_complex(arr)
    band_idx = passband_stft_indices()
    X_band = np.ascontiguousarray(X[band_idx, :], dtype=np.complex128)  # (88, 28)
    mag_band = np.abs(X_band)

    mag_s = np.fft.fftshift(np.maximum(mag, 0.0), axes=0)
    n_scales = len(scales)
    f_band, t_f = X_band.shape

    H_scales = np.empty((n_scales, f_band, t_f), dtype=np.float64)
    P_scales = np.empty((n_scales, f_band, t_f), dtype=np.float64)

    for s_idx, (lh, lp) in enumerate(scales):
        sh_full = np.fft.ifftshift(_causal_or_bounded_time_median(mag_s, lh, lookahead), axes=0)
        sp_full = np.fft.ifftshift(median_filter(mag_s, size=(int(lp), 1), mode="nearest"), axes=0)
        H_scales[s_idx] = sh_full[band_idx, :]
        P_scales[s_idx] = sp_full[band_idx, :]

    # Nominal scale (s=1 in 0-based indexing -> (7, 21)) homogeneous-degree-1 stabilizer
    h2 = H_scales[1]
    p2 = P_scales[1]
    mu_frm = np.maximum(np.mean(h2 + p2, axis=0, keepdims=True), 1e-30)  # (1, T_f)
    eps1 = 1e-12 * mu_frm
    eps2 = 1e-24 * (mu_frm ** 2)

    U_scales = np.log((H_scales + eps1[None, :, :]) / (P_scales + eps1[None, :, :]))  # (3, 88, 28)

    ep_frm = np.sum(p2 ** 2, axis=0)
    eh_frm = np.sum(h2 ** 2, axis=0)
    r_p_frame = ep_frm / (eh_frm + ep_frm + eps2[0])  # (28,)
    r_p_win = float(np.sum(ep_frm) / (np.sum(eh_frm + ep_frm) + float(np.sum(eps2))))

    # Pre-mask homogeneous-degree-1 H0 envelope equalizer (fixed wrt psi, preserves exact C-linearity!)
    m0 = _exact_sigmoid_array(2.0 * U_scales[1])
    raw_filt0 = m0 * mag_band
    if int(lookahead) > 0:
        fmax0 = np.max(raw_filt0, axis=0, keepdims=True) + eps1
        med0 = float(np.median(fmax0))
        g_env0 = np.clip(med0 / fmax0, 0.5, 2.0) if med0 > 1e-30 else np.ones_like(fmax0)
    else:
        fmax_1d = np.max(raw_filt0, axis=0)
        g_env0 = np.ones((1, t_f), dtype=np.float64)
        for m in range(t_f):
            hist = fmax_1d[: m + 1]
            gm = float(np.max(hist))
            if gm <= 1e-30:
                continue
            re_m = 1e-12 * gm
            med_m = float(np.median(hist + re_m))
            if med_m > re_m:
                g_env0[0, m] = float(np.clip(med_m / (float(fmax_1d[m]) + re_m), 0.5, 2.0))

    X_band_eq = np.ascontiguousarray(g_env0 * X_band, dtype=np.complex128)

    # High-frequency [3.0, 7.5] Hz out-of-band Doppler cross-modulation fraction (O(2) x R+ invariant)
    src_csd = arr if x_csd is None else np.asarray(x_csd, dtype=np.complex128).ravel()
    spec_csd = np.abs(np.fft.fft(src_csd, n=512)) ** 2
    freqs_512 = np.abs(np.fft.fftfreq(512, d=1.0 / float(C.FS_RADAR)))
    e_hf = float(np.sum(spec_csd[(freqs_512 > 3.0) & (freqs_512 <= 7.5)]))
    e_tot = float(np.sum(spec_csd[(freqs_512 >= 0.25) & (freqs_512 <= 7.5)]))
    r_hf_win = float(e_hf / (e_tot + 1e-30)) if e_tot > 1e-28 else 0.0

    return {
        "X_band": X_band,
        "X_band_eq": X_band_eq,
        "H_scales": H_scales,
        "P_scales": P_scales,
        "U_scales": U_scales,
        "r_p_frame": r_p_frame,
        "r_p_win": float(np.clip(r_p_win, 0.0, 1.0)),
        "r_hf_win": float(np.clip(r_hf_win, 0.0, 1.0)),
        "eps1": eps1,
        "g_env0": g_env0,
    }


def compute_diff_ms_hpss_mask(
    U_scales: np.ndarray,
    r_p_frame: np.ndarray,
    psi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 5-parameter Multi-Scale Differentiable HPSS soft mask `M_psi = sigma(z_psi)`.

    Supports both single-window `U_scales` of shape `(3, F_band, T_f)` (`r_p_frame: (T_f,)`)
    and batched `U_scales` of shape `(N_w, 3, F_band, T_f)` (`r_p_frame: (N_w, T_f)`).
    """
    p = np.asarray(psi, dtype=np.float64).ravel()
    if p.size != 5:
        raise ValueError(f"psi must have 5 parameters (gamma_1, gamma_2, gamma_3, beta_M, kappa_frm); got {p.size}")
    u = np.asarray(U_scales, dtype=np.float64)
    rp = np.asarray(r_p_frame, dtype=np.float64)

    if u.ndim == 3:
        z = (
            p[0] * u[0]
            + p[1] * u[1]
            + p[2] * u[2]
            - p[3]
            - p[4] * rp[None, :]
        )
    elif u.ndim == 4:
        z = (
            p[0] * u[:, 0]
            + p[1] * u[:, 1]
            + p[2] * u[:, 2]
            - p[3]
            - p[4] * rp[:, None, :]
        )
    else:
        raise ValueError(f"Unsupported U_scales shape: {u.shape}")

    return _exact_sigmoid_array(z), z


@dataclass(frozen=True)
class LinearSynthesisSpectrumOperator:
    """Exact precomputed C-linear operator for `istft_complex -> bandpass -> psd_fft`."""

    sig_len: int
    nfft_psd: int
    fs_hz: float
    band_idx: np.ndarray          # (F_band,) STFT passband indices
    n_frames: int                 # T_f = 28
    S_td: np.ndarray              # (480, F_band * T_f) complex128: Xhat_band.ravel() -> d_clean
    fft_bins: np.ndarray          # (K_freq,) positive PSD bin indices covering [0.20, 3.05] Hz
    freqs_sub_hz: np.ndarray      # (K_freq,) Hz
    F_pos: np.ndarray             # (K_freq, 480) complex128
    F_neg: np.ndarray             # (K_freq, 480) complex128
    L_pos: np.ndarray             # (K_freq, F_band * T_f) complex128 == F_pos @ S_td
    L_neg: np.ndarray             # (K_freq, F_band * T_f) complex128 == F_neg @ S_td
    grid_bpm: np.ndarray          # (N_B,) candidate grid
    grid_fft_bins: np.ndarray     # (K_grid,) unique FFT bins needed by grid_bpm / 60 Hz
    F_grid_pos: np.ndarray        # (K_grid, 480) complex128
    F_grid_neg: np.ndarray        # (K_grid, 480) complex128
    L_grid_pos: np.ndarray        # (K_grid, F_band * T_f) complex128
    L_grid_neg: np.ndarray        # (K_grid, F_band * T_f) complex128
    L_grid_pos_T: np.ndarray      # (F_band * T_f, K_grid) complex128 C-contiguous
    L_grid_neg_T: np.ndarray      # (F_band * T_f, K_grid) complex128 C-contiguous
    L_grid_pos_conj: np.ndarray   # (K_grid, F_band * T_f) complex128 C-contiguous
    L_grid_neg_conj: np.ndarray   # (K_grid, F_band * T_f) complex128 C-contiguous
    W_interp_1f: np.ndarray       # (N_B, K_grid) exact linear interpolation weights


@lru_cache(maxsize=4)
def _build_linear_operator_cached(
    sig_len: int,
    nfft_psd: int,
    fs_hz: float,
    grid_tuple: tuple[float, ...],
) -> LinearSynthesisSpectrumOperator:
    band_idx = passband_stft_indices(int(C.STFT_NFFT), fs_hz)
    f_band = int(band_idx.size)
    win = int(C.STFT_WIN)
    hop = int(C.STFT_HOP)
    nfft_stft = int(C.STFT_NFFT)
    n_frames = (int(sig_len) - win) // hop + 1  # 28 for sig_len=480

    # 1. Exact IDFT basis on `band_idx` for a single 48-sample frame: (48, F_band)
    k_grid = band_idx[None, :].astype(np.float64)
    n_seg = np.arange(win, dtype=np.float64)[:, None]
    W_idft_band = np.exp(2j * np.pi * n_seg * k_grid / float(nfft_stft)) / float(nfft_stft)

    # Overlap-add normalization divisor matching `rbm_nmf.istft_complex`
    cnt = np.zeros(int(sig_len), dtype=np.float64)
    for m in range(n_frames):
        s = m * hop
        e = min(s + win, int(sig_len))
        cnt[s:e] += 1.0
    cnt[cnt == 0.0] = 1.0

    # Assemble ISTFT matrix M_istft: (480, F_band * T_f) where `Xhat_band` is C-order `(F_band, T_f)`
    M_istft = np.zeros((int(sig_len), f_band * n_frames), dtype=np.complex128)
    for bi_pos in range(f_band):
        seg_col = W_idft_band[:, bi_pos]
        for m in range(n_frames):
            col_idx = bi_pos * n_frames + m
            s = m * hop
            e = min(s + win, int(sig_len))
            M_istft[s:e, col_idx] = seg_col[: e - s] / cnt[s:e]

    # 2. Exact 64-tap Kaiser `filtfilt` matrix B_bp: (480, 480) real symmetric/linear operator
    eye_t = np.eye(int(sig_len), dtype=np.float64)
    B_bp = np.column_stack([bandpass(eye_t[:, j]).real for j in range(int(sig_len))])
    S_td = np.ascontiguousarray(B_bp @ M_istft, dtype=np.complex128)  # (480, 2464)

    # 3. Folded PSD DFT matrices `F_pos`, `F_neg` on passband bins [0.20, 3.05] Hz
    half = int(nfft_psd) // 2
    all_freqs = np.arange(half + 1, dtype=np.float64) * float(fs_hz) / float(nfft_psd)
    fft_bins = np.flatnonzero((all_freqs >= 0.20 - 1e-12) & (all_freqs <= 3.05 + 1e-12))
    fft_bins = fft_bins[(fft_bins >= 1) & (fft_bins < half)].astype(np.intp)
    freqs_sub = all_freqs[fft_bins]

    n_time = np.arange(int(sig_len), dtype=np.float64)[None, :]
    F_pos = np.exp(-2j * np.pi * fft_bins[:, None].astype(np.float64) * n_time / float(nfft_psd))
    neg_bins = int(nfft_psd) - fft_bins
    F_neg = np.exp(-2j * np.pi * neg_bins[:, None].astype(np.float64) * n_time / float(nfft_psd))

    L_pos = np.ascontiguousarray(F_pos @ S_td, dtype=np.complex128)
    L_neg = np.ascontiguousarray(F_neg @ S_td, dtype=np.complex128)

    # 4. Exact linear interpolation matrix onto `grid_bpm / 60.0` matching `np.interp`
    grid = np.asarray(grid_tuple, dtype=np.float64)
    grid_hz = grid / 60.0
    df_psd = float(fs_hz) / float(nfft_psd)
    u_pos = grid_hz / df_psd
    k0 = np.floor(u_pos).astype(np.intp)
    k1 = np.minimum(k0 + 1, half)
    alpha = u_pos - k0.astype(np.float64)

    grid_fft_bins = np.unique(np.concatenate([k0, k1])).astype(np.intp)
    if np.any(grid_fft_bins <= 0) or np.any(grid_fft_bins >= half):
        raise ValueError("Candidate grid frequencies must lie strictly inside (0, fs/2).")

    bin_to_col = {int(b): idx for idx, b in enumerate(grid_fft_bins)}
    W_interp_1f = np.zeros((grid.size, grid_fft_bins.size), dtype=np.float64)
    for q_idx in range(grid.size):
        W_interp_1f[q_idx, bin_to_col[int(k0[q_idx])]] += 1.0 - float(alpha[q_idx])
        W_interp_1f[q_idx, bin_to_col[int(k1[q_idx])]] += float(alpha[q_idx])

    F_grid_pos = np.ascontiguousarray(
        np.exp(-2j * np.pi * grid_fft_bins[:, None].astype(np.float64) * n_time / float(nfft_psd)),
        dtype=np.complex128,
    )
    F_grid_neg = np.ascontiguousarray(
        np.exp(-2j * np.pi * (int(nfft_psd) - grid_fft_bins)[:, None].astype(np.float64) * n_time / float(nfft_psd)),
        dtype=np.complex128,
    )
    L_grid_pos = np.ascontiguousarray(F_grid_pos @ S_td, dtype=np.complex128)
    L_grid_neg = np.ascontiguousarray(F_grid_neg @ S_td, dtype=np.complex128)

    return LinearSynthesisSpectrumOperator(
        sig_len=int(sig_len),
        nfft_psd=int(nfft_psd),
        fs_hz=float(fs_hz),
        band_idx=band_idx,
        n_frames=n_frames,
        S_td=S_td,
        fft_bins=fft_bins,
        freqs_sub_hz=freqs_sub,
        F_pos=np.ascontiguousarray(F_pos, dtype=np.complex128),
        F_neg=np.ascontiguousarray(F_neg, dtype=np.complex128),
        L_pos=L_pos,
        L_neg=L_neg,
        grid_bpm=grid,
        grid_fft_bins=grid_fft_bins,
        F_grid_pos=F_grid_pos,
        F_grid_neg=F_grid_neg,
        L_grid_pos=L_grid_pos,
        L_grid_neg=L_grid_neg,
        L_grid_pos_T=np.ascontiguousarray(L_grid_pos.T, dtype=np.complex128),
        L_grid_neg_T=np.ascontiguousarray(L_grid_neg.T, dtype=np.complex128),
        L_grid_pos_conj=np.ascontiguousarray(np.conj(L_grid_pos), dtype=np.complex128),
        L_grid_neg_conj=np.ascontiguousarray(np.conj(L_grid_neg), dtype=np.complex128),
        W_interp_1f=np.ascontiguousarray(W_interp_1f, dtype=np.float64),
    )


def build_linear_istft_kaiser_fft_operator(
    grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
    sig_len: int = int(C.WIN_SAMPLES),
    nfft_psd: int = int(C.NLS_NFFT),
    fs_hz: float = float(C.FS_RADAR),
) -> LinearSynthesisSpectrumOperator:
    """Build (or fetch cached) exact C-linear operator matching `istft_complex -> bandpass -> psd_fft`."""
    g_arr = np.asarray(grid_bpm, dtype=np.float64).ravel()
    return _build_linear_operator_cached(int(sig_len), int(nfft_psd), float(fs_hz), tuple(float(x) for x in g_arr))


def forward_diff_ms_hpss_salience_ch0(
    X_band_flat: np.ndarray,
    U_scales: np.ndarray,
    r_p_frame: np.ndarray,
    psi: np.ndarray,
    lin_op: LinearSynthesisSpectrumOperator,
    lp_power: float = LP_NORM_POWER,
    eps0: float = SAL_EPS0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute smooth `O(2) x R_{>0}`-invariant fundamental log-salience `Phi_{t,1}(q; psi)` & BPTT cache.

    Parameters
    ----------
    X_band_flat:
        `(N_w, F_band * T_f)` complex128 passband STFT coefficients (`X_band_eq.reshape(N_w, -1)`).
    U_scales:
        `(N_w, 3, F_band, T_f)` multi-scale log harmonic-to-percussive margins.
    r_p_frame:
        `(N_w, T_f)` per-frame percussive energy ratios.
    psi:
        `(5,)` vector `(gamma_1, gamma_2, gamma_3, beta_M, kappa_frm)`.
    """
    M_mask, _ = compute_diff_ms_hpss_mask(U_scales, r_p_frame, psi)  # (N_w, F_band, T_f)
    n_w = int(M_mask.shape[0])
    m_flat = M_mask.reshape(n_w, -1)
    x_c128 = np.asarray(X_band_flat, dtype=np.complex128)
    y_flat = m_flat * x_c128  # (N_w, 2464) complex128

    # Fast exact factored BLAS projection using precomputed contiguous L_grid_pos_T/neg_T: (N_w, 2464) -> (N_w, K_grid)
    z_pos = y_flat @ lin_op.L_grid_pos_T                # (N_w, K_grid)
    z_neg = y_flat @ lin_op.L_grid_neg_T                # (N_w, K_grid)
    p_grid = (np.abs(z_pos) ** 2) + (np.abs(z_neg) ** 2) # (N_w, K_grid)

    v1 = np.maximum(p_grid @ lin_op.W_interp_1f.T, 0.0)  # (N_w, N_B)

    # Overflow-safe exact homogeneous-degree-1 l_p norm normalizer
    p_exp = float(lp_power)
    s_max = np.max(v1, axis=1, keepdims=True)
    active_v = s_max[:, 0] > 1e-30
    s_safe = np.where(s_max > 1e-30, s_max, 1.0)
    u_scaled = np.where(active_v[:, None], v1 / s_safe, 0.0)
    sum_up = np.sum(u_scaled ** p_exp, axis=1, keepdims=True)
    nu = np.where(active_v[:, None], s_safe * (np.maximum(sum_up, 1e-300) ** (1.0 / p_exp)), 1.0)
    p1_norm = np.where(active_v[:, None], v1 / nu, 0.0)

    phi_ch0 = np.log(p1_norm + float(eps0))
    cache = {
        "M_mask": M_mask,
        "X_band_flat": x_c128,
        "U_scales": U_scales,
        "r_p_frame": r_p_frame,
        "z_pos": z_pos,
        "z_neg": z_neg,
        "p1_norm": p1_norm,
        "nu": nu,
        "active_v": active_v,
        "lp_power": p_exp,
        "eps0": float(eps0),
    }
    return phi_ch0, cache


def backward_diff_ms_hpss_salience_ch0(
    g_phi_ch0: np.ndarray,
    cache: dict[str, Any],
    lin_op: LinearSynthesisSpectrumOperator,
) -> np.ndarray:
    """Exact reverse-mode Wirtinger + l_p adjoint mapping `dL/dPhi_{t,1}` -> `dL/dpsi` `(5,)`."""
    p1_norm = cache["p1_norm"]
    nu = cache["nu"]
    active_v = cache["active_v"]
    p_exp = float(cache["lp_power"])
    eps0 = float(cache["eps0"])

    g_p1 = np.where(active_v[:, None], g_phi_ch0 / (p1_norm + eps0), 0.0)
    dot_gp = np.sum(g_p1 * p1_norm, axis=1, keepdims=True)
    g_v1 = np.where(
        active_v[:, None],
        (g_p1 - dot_gp * (p1_norm ** (p_exp - 1.0))) / nu,
        0.0,
    )  # (N_w, N_B)

    g_pgrid = g_v1 @ lin_op.W_interp_1f  # (N_w, K_grid)

    gz_pos = (2.0 * g_pgrid) * cache["z_pos"]
    gz_neg = (2.0 * g_pgrid) * cache["z_neg"]
    g_y = (gz_pos @ lin_op.L_grid_pos_conj) + (gz_neg @ lin_op.L_grid_neg_conj)  # (N_w, 2464)

    g_m_flat = np.real(g_y * np.conj(cache["X_band_flat"]))
    M_mask = cache["M_mask"]
    g_m = g_m_flat.reshape(M_mask.shape)
    g_z = g_m * M_mask * (1.0 - M_mask)  # (N_w, F_band, T_f)

    u = cache["U_scales"]
    rp = cache["r_p_frame"]
    grad_psi = np.array(
        [
            float(np.sum(g_z * u[:, 0])),
            float(np.sum(g_z * u[:, 1])),
            float(np.sum(g_z * u[:, 2])),
            -float(np.sum(g_z)),
            -float(np.sum(g_z * rp[:, None, :])),
        ],
        dtype=np.float64,
    )
    return grad_psi


def reconstruct_diff_ms_hpss_waveform(
    d_raw: np.ndarray,
    psi: np.ndarray,
    lookahead: int = 3,
    lin_op: LinearSynthesisSpectrumOperator | None = None,
) -> dict[str, Any]:
    """Reconstruct bandpassed complex signal `d_clean` and memoryless NLS estimate under `Diff-MS-HPSS`."""
    op = lin_op if lin_op is not None else build_linear_istft_kaiser_fft_operator()
    bank = extract_multiscale_hpss_bank(d_raw, lookahead=lookahead)
    M_mask, _ = compute_diff_ms_hpss_mask(bank["U_scales"], bank["r_p_frame"], psi)
    y_flat = (M_mask * bank["X_band_eq"]).ravel()
    d_clean = op.S_td @ y_flat
    fc_hz = autocorr_coarse(d_clean)
    est_bpm, _, _ = nls_estimate(d_clean, fc_hz)
    return {
        "d_clean": d_clean,
        "f_coarse_hz": fc_hz,
        "est_nls_bpm": float(est_bpm),
        "M_mask": M_mask,
        "r_p_win": float(bank["r_p_win"]),
        "r_p_frame": bank["r_p_frame"],
    }


def subwindow_velocity_gate_nls(
    bI_win: np.ndarray,
    bQ_win: np.ndarray,
    sub_sec: float = 1.0,
    thresh_mult: float = 3.0,
    fs: float = float(C.FS_RADAR),
) -> tuple[float, np.ndarray]:
    """`M1_SubWin_VelGate_NLS` (0p): `O(2) x R_{>0}`-invariant high-`|dz/dt|` sub-window excision + NLS."""
    x = csd(bI_win, bQ_win)
    n = x.size
    sub_len = max(4, int(round(float(sub_sec) * float(fs))))
    n_sub = n // sub_len
    vel = np.abs(np.diff(x, prepend=x[0]))
    if n_sub >= 3:
        sub_rms = np.array(
            [float(np.sqrt(np.mean(vel[k * sub_len : (k + 1) * sub_len] ** 2))) for k in range(n_sub)],
            dtype=np.float64,
        )
        med_v = float(np.median(sub_rms))
        if med_v > 1e-30:
            x_gated = x.copy()
            for k in range(n_sub):
                if sub_rms[k] > float(thresh_mult) * med_v:
                    s, e = k * sub_len, (k + 1) * sub_len
                    # Smoothly attenuate high-velocity motion burst sub-window
                    att = float(med_v / max(sub_rms[k], 1e-30)) ** 2
                    x_gated[s:e] *= att
            x = x_gated
    d_clean = bandpass(x)
    fc = autocorr_coarse(d_clean)
    est_bpm, _, _ = nls_estimate(d_clean, fc)
    return float(est_bpm), d_clean


# ---------------------------------------------------------------------------
# Memoryless Differentiable Multi-Scale HPSS Trainer (`M4_Diff_MS_HPSS_NLS`, 5p)
# ---------------------------------------------------------------------------

class DifferentiableMultiScaleHPSSReadout:
    """5-parameter `Diff-MS-HPSS` front-end trained via smooth anchored spectral MMSE readout (`M4`)."""

    def __init__(
        self,
        grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
        reg_l2: float = 5e-3,
    ) -> None:
        self.grid_bpm = np.asarray(grid_bpm, dtype=np.float64).ravel()
        self.reg_l2 = float(reg_l2)
        self.psi = PSI0_LOCKED_HPSS.copy()
        self.bounds: list[tuple[float, float]] = [
            (0.0, 4.0),   # gamma_1: short-burst (5, 15) weight
            (0.2, 5.0),   # gamma_2: nominal (7, 21) weight
            (0.0, 5.0),   # gamma_3: sustained-squirm (13, 31) weight
            (-2.0, 2.0),  # beta_M: separation margin offset
            (0.0, 6.0),   # kappa_frm: per-frame percussive suppression gate
        ]
        self.n_params = 5
        self.train_history_: dict[str, Any] = {}

    def loss_and_grad(
        self,
        psi: np.ndarray,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator,
    ) -> tuple[float, np.ndarray]:
        """Session-equalized smooth RMSE + L2 prior toward `PSI0` for memoryless `Diff-MS-HPSS`."""
        p = np.asarray(psi, dtype=np.float64).ravel()
        n_sess = len(sessions_bank)
        total_loss = 0.0
        total_grad = np.zeros(5, dtype=np.float64)

        # Canonical FilterSafe-matched memoryless readout weights (w1=2.0, w5=4.0, w6=-0.5)
        w1, w5, w6 = 2.0, 4.0, -0.5

        for sb in sessions_bank:
            vm = sb["valid_mask"]
            if not np.any(vm):
                continue
            phi0, cache0 = forward_diff_ms_hpss_salience_ch0(
                sb["X_band_eq_flat"][vm],
                sb["U_scales"][vm],
                sb["r_p_frame"][vm],
                p,
                lin_op,
            )
            logits = w1 * phi0 + w5 * sb["phi_h0_fs"][vm, :, 1] + w6 * sb["phi_h0_fs"][vm, :, 2]
            l_shift = logits - np.max(logits, axis=1, keepdims=True)
            ez = np.exp(l_shift)
            prob = ez / np.sum(ez, axis=1, keepdims=True)
            yhat = prob @ self.grid_bpm

            err = yhat - sb["ref_seq"][vm]
            n_val = float(err.size)
            mse_s = float(np.sum(err * err) / n_val)
            s_rmse = float(np.sqrt(mse_s + 1e-4))
            total_loss += s_rmse / float(n_sess)

            g_yhat = err / (float(n_sess) * s_rmse * n_val)
            g_prob = g_yhat[:, None] * self.grid_bpm[None, :]
            g_logits = prob * (g_prob - np.sum(g_prob * prob, axis=1, keepdims=True))
            g_phi0 = w1 * g_logits
            total_grad += backward_diff_ms_hpss_salience_ch0(g_phi0, cache0, lin_op)

        diff = p - PSI0_LOCKED_HPSS
        l_reg = float(self.reg_l2 * np.sum(diff ** 2))
        g_reg = 2.0 * self.reg_l2 * diff
        return float(total_loss + l_reg), (total_grad + g_reg)

    def fit(
        self,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator,
        maxiter: int = 45,
    ) -> "DifferentiableMultiScaleHPSSReadout":
        res = optimize.minimize(
            fun=lambda p: self.loss_and_grad(p, sessions_bank, lin_op),
            x0=self.psi.copy(),
            method="L-BFGS-B",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-8, "gtol": 1e-5},
        )
        self.psi = np.asarray(res.x, dtype=np.float64)
        self.train_history_ = {
            "success": bool(res.success),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
        }
        return self

    def predict_session_nls(
        self,
        sb: dict[str, Any],
        lin_op: LinearSynthesisSpectrumOperator,
    ) -> np.ndarray:
        """Evaluate exact `bandpass(istft(M_psi * X_band_eq)) -> autocorr_coarse -> nls_estimate`."""
        M_mask, _ = compute_diff_ms_hpss_mask(sb["U_scales"], sb["r_p_frame"], self.psi)
        n_w = int(M_mask.shape[0])
        y_flat = M_mask.reshape(n_w, -1) * sb["X_band_eq_flat"]
        d_clean_all = y_flat @ lin_op.S_td.T  # (N_w, 480)
        est = np.empty(n_w, dtype=np.float64)
        for w in range(n_w):
            dw = d_clean_all[w]
            fc = autocorr_coarse(dw)
            est[w] = float(nls_estimate(dw, fc)[0])
        return est


# ---------------------------------------------------------------------------
# Percussive-Gated State-Space Coasting (`M5` 9p & `M6` Joint 14p)
# ---------------------------------------------------------------------------

def percussive_reliability_gate_and_grad(
    r_p_seq: np.ndarray,
    eta_rbm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `g_t(eta) = (1 - r_P(t))^eta` in `[0, 1]` and exact derivative `dg_t/deta`."""
    base = np.clip(1.0 - np.asarray(r_p_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    eta = float(eta_rbm)
    if eta == 0.0:
        g = np.ones_like(base, dtype=np.float64)
        # Right-derivative at eta = 0+: lim_{eta -> 0+} d/deta b^eta = log(b) for b > 0
        dg = np.where(base > 0.0, np.log(np.maximum(base, 1e-300)), -700.0)
        return g, dg
    pos = base > 0.0
    log_b = np.where(pos, np.log(np.maximum(base, 1e-300)), 0.0)
    g = np.where(pos, np.exp(eta * log_b), 0.0)
    dg = np.where(pos, g * log_b, 0.0)
    return g, dg


class PercussiveGatedDiffHMM:
    """RBM-Aware FilterSafe HMM with percussive-gated emission coasting (`9p` fixed or `14p` joint).

    Modes:
      - `joint_ms_hpss=False` (`M5_Fixed_HPSS_Coasting_FS9`, `9` params):
        `params = [w1, w5, w6, k1, k2, log_ss, log_sj, logit_pi, eta_rbm]`.
        At `eta_rbm = 0.0`, reduces identically (`0.0` error) to `FilterSafe-8` (`R2e`).
      - `joint_ms_hpss=True` (`M6_Joint_DiffMSHPSS_Coasting_FS14`, `14` params):
        `params = [w1, w5, w6, k1, k2, log_ss, log_sj, logit_pi, eta_rbm, gamma_1, gamma_2, gamma_3, beta_M, kappa_frm]`.
        Jointly backpropagates smooth-RMSE gradients through the causal Markov forward recursion,
        percussive coasting gate `(1 - r_P(t))^eta`, 5-tap frequency stencil, `l_p`-normalized
        folded PSD, and linear `iSTFT + Kaiser + FFT` operator into the multi-scale soft mask!
    """

    def __init__(
        self,
        joint_ms_hpss: bool = False,
        decoder: str = "causal_forward",
        grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
        reg_l2: float = 5e-3,
    ) -> None:
        if decoder not in ("causal_forward", "offline_fb"):
            raise ValueError(f"Unsupported decoder: {decoder!r}")
        self.joint_ms_hpss = bool(joint_ms_hpss)
        self.decoder = decoder
        self.grid_bpm = np.asarray(grid_bpm, dtype=np.float64).ravel()
        self.reg_l2 = float(reg_l2)
        self.params, self.bounds = self._init_params_and_bounds()
        self.n_params = int(self.params.size)
        self.train_history_: dict[str, Any] = {}

    def _init_params_and_bounds(self) -> tuple[np.ndarray, list[tuple[float, float]]]:
        base_fs8 = D.DifferentiableSymmetricHMM(
            mode="linear_filtersafe", decoder=self.decoder, grid_bpm=self.grid_bpm, reg_l2=self.reg_l2
        )
        th_init = base_fs8.theta.copy()
        bnds = list(base_fs8.bounds)

        eta_init = np.array([1.5], dtype=np.float64)
        eta_bnds = [(0.0, 8.0)]

        if not self.joint_ms_hpss:
            return np.concatenate([th_init, eta_init]), (bnds + eta_bnds)

        psi_init = PSI0_LOCKED_HPSS.copy()
        psi_bnds = [
            (0.0, 4.0),   # gamma_1
            (0.2, 5.0),   # gamma_2
            (0.0, 5.0),   # gamma_3
            (-2.0, 2.0),  # beta_M
            (0.0, 6.0),   # kappa_frm
        ]
        return np.concatenate([th_init, eta_init, psi_init]), (bnds + eta_bnds + psi_bnds)

    def split_params(self, params: np.ndarray | None = None) -> tuple[np.ndarray, float, np.ndarray | None]:
        p = self.params if params is None else np.asarray(params, dtype=np.float64).ravel()
        th_fs8 = p[:8]
        eta_rbm = float(p[8])
        psi = p[9:14] if self.joint_ms_hpss else None
        return th_fs8, eta_rbm, psi

    def _regularization_and_grad(self, params: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.asarray(params, dtype=np.float64).ravel()
        if self.reg_l2 <= 0.0:
            return 0.0, np.zeros_like(p)
        prior = np.zeros_like(p)
        prior[0] = 2.0  # matches FilterSafe-8 untempered w1 prior
        mask = np.ones_like(p)
        mask[5:8] = 0.0  # do not L2-penalize transition log-scales (matches FilterSafe-8)
        if self.joint_ms_hpss:
            prior[9:14] = PSI0_LOCKED_HPSS
        # Gentle regularization on eta_rbm (0.2 * reg_l2) so coasting only activates if beneficial
        weights = mask * self.reg_l2
        weights[8] = 0.2 * self.reg_l2
        diff = p - prior
        loss_reg = float(np.sum(weights * (diff ** 2)))
        g_reg = 2.0 * weights * diff
        return loss_reg, g_reg

    def _build_session_phi_fs(
        self,
        sb: dict[str, Any],
        psi: np.ndarray | None,
        lin_op: LinearSynthesisSpectrumOperator | None,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        """Return `(T, N_B, 3)` FilterSafe channels `(ch0, ch4, ch5)` and optional Diff-MS-HPSS cache."""
        if not self.joint_ms_hpss:
            return sb["phi_h0_fs"], None
        assert psi is not None and lin_op is not None
        phi0, cache0 = forward_diff_ms_hpss_salience_ch0(
            sb["X_band_eq_flat"], sb["U_scales"], sb["r_p_frame"], psi, lin_op
        )
        phi_fs = np.empty_like(sb["phi_h0_fs"])
        phi_fs[:, :, 0] = phi0
        phi_fs[:, :, 1] = sb["phi_h0_fs"][:, :, 1]
        phi_fs[:, :, 2] = sb["phi_h0_fs"][:, :, 2]
        return phi_fs, cache0

    def loss_and_grad(
        self,
        params: np.ndarray,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute session-equalized smooth RMSE + L2 regularization & exact end-to-end BPTT gradient."""
        p = np.asarray(params, dtype=np.float64).ravel()
        th_fs8, eta_rbm, psi = self.split_params(p)
        w_fs = th_fs8[:3]
        k1, k2 = float(th_fs8[3]), float(th_fs8[4])
        lss, lsj, lpi = float(th_fs8[5]), float(th_fs8[6]), float(th_fs8[7])

        t_mat, (dt_ss, dt_sj, dt_pi) = D.build_mixture_transition_and_grad(
            self.grid_bpm, lss, lsj, lpi
        )

        n_sess = len(sessions_bank)
        total_loss = 0.0
        total_grad = np.zeros_like(p)
        g_t_acc = np.zeros_like(t_mat)

        for sb in sessions_bank:
            phi_fs, ms_cache = self._build_session_phi_fs(sb, psi, lin_op)
            s_pt = phi_fs @ w_fs  # (T, N_B)
            ell_fs8, s_pad = D._symmetric_edge_conv5(s_pt, k1, k2)

            g_gate, dg_deta = percussive_reliability_gate_and_grad(sb["r_p_win_seq"], eta_rbm)
            ell_rbm = g_gate[:, None] * ell_fs8

            preds, f_cache = D.forward_hmm_predictions_and_bptt(
                ell_rbm, t_mat, self.grid_bpm, decoder=self.decoder
            )
            yhat = preds["est_mmse"]
            vm = sb["valid_mask"]
            n_val = max(1, int(np.sum(vm)))
            err = np.where(vm, yhat - sb["ref_seq"], 0.0)
            mse_s = float(np.sum(err * err) / float(n_val))
            s_rmse = float(np.sqrt(mse_s + 1e-4))
            total_loss += s_rmse / float(n_sess)

            g_yhat = err / (float(n_sess) * s_rmse * float(n_val))
            g_ell_rbm, g_t = D.bptt_hmm_adjoint(
                g_yhat, t_mat, self.grid_bpm, f_cache, decoder=self.decoder
            )
            g_t_acc += g_t

            # Adjoint through percussive reliability gate g_t(eta_rbm)
            total_grad[8] += float(np.sum(dg_deta * np.sum(g_ell_rbm * ell_fs8, axis=1)))
            g_ell_fs8 = g_gate[:, None] * g_ell_rbm

            # Adjoint through 5-tap symmetric edge conv & FilterSafe linear weights
            g_spt, g_k1, g_k2 = D._symmetric_edge_conv5_grad(g_ell_fs8, s_pad, k1, k2)
            total_grad[:3] += np.einsum("tb,tbc->c", g_spt, phi_fs)
            total_grad[3] += g_k1
            total_grad[4] += g_k2

            # Adjoint back into Diff-MS-HPSS spectrogram soft-mask parameters psi
            if self.joint_ms_hpss:
                assert ms_cache is not None and lin_op is not None
                g_phi_ch0 = float(w_fs[0]) * g_spt
                total_grad[9:14] += backward_diff_ms_hpss_salience_ch0(g_phi_ch0, ms_cache, lin_op)

        total_grad[5] += float(np.sum(g_t_acc * dt_ss))
        total_grad[6] += float(np.sum(g_t_acc * dt_sj))
        total_grad[7] += float(np.sum(g_t_acc * dt_pi))

        l_reg, g_reg = self._regularization_and_grad(p)
        return float(total_loss + l_reg), (total_grad + g_reg)

    def fit(
        self,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator | None = None,
        maxiter: int = 65,
    ) -> "PercussiveGatedDiffHMM":
        res = optimize.minimize(
            fun=lambda p: self.loss_and_grad(p, sessions_bank, lin_op),
            x0=self.params.copy(),
            method="L-BFGS-B",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-8, "gtol": 1e-5},
        )
        self.params = np.asarray(res.x, dtype=np.float64)
        self.train_history_ = {
            "success": bool(res.success),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
        }
        return self

    def predict_session(
        self,
        sb: dict[str, Any],
        lin_op: LinearSynthesisSpectrumOperator | None = None,
        grid_bpm: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        grid = self.grid_bpm if grid_bpm is None else np.asarray(grid_bpm, dtype=np.float64).ravel()
        th_fs8, eta_rbm, psi = self.split_params()
        w_fs = th_fs8[:3]
        k1, k2 = float(th_fs8[3]), float(th_fs8[4])
        lss, lsj, lpi = float(th_fs8[5]), float(th_fs8[6]), float(th_fs8[7])

        t_mat, _ = D.build_mixture_transition_and_grad(grid, lss, lsj, lpi)
        phi_fs, _ = self._build_session_phi_fs(sb, psi, lin_op)
        ell_fs8, _ = D._symmetric_edge_conv5(phi_fs @ w_fs, k1, k2)
        g_gate, _ = percussive_reliability_gate_and_grad(sb["r_p_win_seq"], eta_rbm)
        ell_rbm = g_gate[:, None] * ell_fs8
        preds, f_cache = D.forward_hmm_predictions_and_bptt(
            ell_rbm, t_mat, grid, decoder=self.decoder
        )
        preds["g_rbm_gate"] = g_gate
        preds["alpha"] = f_cache["alpha"]
        preds["a_prev"] = f_cache["a_prev"]
        preds["phi_ch0"] = phi_fs[:, :, 0]
        return preds

    def interpretable_params(self) -> dict[str, float]:
        th_fs8, eta_rbm, psi = self.split_params()
        out = {
            "w1_p1_clean": float(th_fs8[0]),
            "w5_anchor": float(th_fs8[1]),
            "w6_p1_raw": float(th_fs8[2]),
            "k1": float(th_fs8[3]),
            "k2": float(th_fs8[4]),
            "sigma_slow_bpm": float(np.exp(th_fs8[5])),
            "sigma_jump_bpm": float(np.exp(th_fs8[6])),
            "pi_jump": float(_exact_sigmoid_array(np.array([th_fs8[7]]))[0]),
            "eta_rbm": float(eta_rbm),
        }
        if psi is not None:
            out.update(
                {
                    "gamma_1_short_5x15": float(psi[0]),
                    "gamma_2_nom_7x21": float(psi[1]),
                    "gamma_3_long_13x31": float(psi[2]),
                    "beta_M_margin": float(psi[3]),
                    "kappa_frm_gate": float(psi[4]),
                }
            )
        return out


# ---------------------------------------------------------------------------
# Three-State Clinical Triage (Clean Breathing / Active RBM / Quiet Pause)
# ---------------------------------------------------------------------------

def compute_rbm_aware_triage_scores(
    r_p_seq: np.ndarray,
    r_hf_seq: np.ndarray,
    u2_seq: np.ndarray,
    b_ood_seq: np.ndarray,
    tau_perc_hf: float = 0.025,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, `O(2) x R_{>0}`-invariant 3-state RBM vs. Quiet-Pause triage scores.

    Physical Mechanism:
      - Active RBM Burst: raises BOTH passband percussive fraction `r_P(t)` AND high-frequency
        `[3.0, 7.5] Hz` Jacobi-Anger Doppler splatter `r_hf(t)` (or causal spectral OOD barrier
        `b_ood(t)`), producing a high motion-suppression score `u_rbm_triage` (`State 1: Active_RBM`).
      - Quiet Apnea Pause (`> 5 s`): harmonic amplitude subsides quiescently *without* high-frequency
        Doppler motion splatter (`r_hf(t)` stays low, `b_ood(t) == 0`, and Markov posterior SD `u_2(t)`
        remains tight on the transition prior), keeping `u_rbm_triage` low (`RR_pause <= 1.15`) while
        allowing quiescent pause visibility (`State 2: Quiet_Pause_Suspected`).
      - Clean Breathing: coherent harmonic ridge (`State 0: Clean_Breathing`).
    """
    rp = np.clip(np.asarray(r_p_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    rhf = np.clip(np.asarray(r_hf_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    u2 = np.clip(np.asarray(u2_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    b_ood = np.clip(np.asarray(b_ood_seq, dtype=np.float64).ravel(), 0.0, 1.0)

    # Motion Doppler-percussive product barrier (0 on quiet breathing & quiet apnea pauses; ->1 on RBM)
    b_motion = np.clip((rp * rhf - float(tau_perc_hf)) / 0.05, 0.0, 1.0)

    # RBM-aware selective abstention / alarm-suppression score (pause-safe generalization of U2/U6b)
    conf_clean_or_pause = (
        np.maximum(1.0 - u2, 0.0)
        * np.maximum(1.0 - b_ood, 0.0)
        * np.maximum(1.0 - b_motion, 0.0)
    ) ** (1.0 / 3.0)
    u_rbm_triage = np.clip(1.0 - conf_clean_or_pause, 0.0, 1.0)

    # Quiescent pause-visibility index: elevated harmonic deficit / percussive flatness WITHOUT motion splatter
    s_quiescent_pause = np.clip((rp - 0.36) / 0.15, 0.0, 1.0) * (1.0 - b_motion) * (1.0 - b_ood)

    # Discrete 3-state causal operating point:
    #   0 = Clean_Breathing, 1 = Active_RBM_Coasting, 2 = Quiet_Pause_Visible
    state_id = np.zeros(rp.size, dtype=np.int32)
    is_rbm_state = (b_motion > 0.15) | (b_ood > 0.10) | (u2 > 0.42)
    is_pause_state = (~is_rbm_state) & (s_quiescent_pause > 0.25)
    state_id[is_rbm_state] = 1
    state_id[is_pause_state] = 2

    return {
        "u_rbm_triage": u_rbm_triage,
        "b_motion_doppler": b_motion,
        "s_quiescent_pause": s_quiescent_pause,
        "state_id": state_id,
    }


def compute_decoupled_pause_safe_triage(
    r_p_seq: np.ndarray,
    r_hf_seq: np.ndarray,
    u6b_r2e_seq: np.ndarray,
    b_ood_seq: np.ndarray,
    tau_perc_hf: float = 0.025,
) -> dict[str, np.ndarray]:
    """Decoupled causal 3-state clinical triage pairing pause-neutral `U6b_R2e` with Doppler motion barrier.

    Decouples the alarm/triage gate from coasted `M5`/`M6` posterior inflation (whose unthresholded
    `(1 - r_P)^eta` attenuation widens posterior SD on quiet apnea pauses where `r_P` rises without HF
    Doppler splatter). Preserves `RR_pause <= 1.15` while detecting high-frequency Doppler RBM splatter.
    """
    rp = np.clip(np.asarray(r_p_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    rhf = np.clip(np.asarray(r_hf_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    u6b = np.clip(np.asarray(u6b_r2e_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    b_ood = np.clip(np.asarray(b_ood_seq, dtype=np.float64).ravel(), 0.0, 1.0)

    b_motion = np.clip((rp * rhf - float(tau_perc_hf)) / 0.05, 0.0, 1.0)
    u_rbm_triage = np.clip(
        1.0 - np.sqrt(np.maximum(1.0 - u6b, 0.0) * np.maximum(1.0 - b_motion, 0.0)),
        0.0,
        1.0,
    )
    s_quiescent_pause = np.clip((rp - 0.36) / 0.15, 0.0, 1.0) * (1.0 - b_motion) * (1.0 - b_ood)

    state_id = np.zeros(rp.size, dtype=np.int32)
    is_rbm_state = (b_motion > 0.15) | (b_ood > 0.10)
    is_pause_state = (~is_rbm_state) & (s_quiescent_pause > 0.25)
    state_id[is_rbm_state] = 1
    state_id[is_pause_state] = 2

    return {
        "u_rbm_triage": u_rbm_triage,
        "b_motion_doppler": b_motion,
        "s_quiescent_pause": s_quiescent_pause,
        "state_id": state_id,
    }


def evaluate_three_state_rbm_apnea_triage(
    sessions: list[str],
    triage_by_sess: dict[str, dict[str, np.ndarray]],
    valid_map: dict[str, np.ndarray],
    pause_map: dict[str, np.ndarray],
    sat_rbm_map: dict[str, np.ndarray],
    heavy_rbm_map: dict[str, np.ndarray],
    safety_ratio_limit: float = 1.15,
) -> dict[str, Any]:
    """Evaluate 3-state RBM vs. Quiet-Pause triage across valid, pause (`>5 s`), and ungated RBM windows."""
    u_triage_map = {m: triage_by_sess[m]["u_rbm_triage"] for m in sessions}

    # 1. Exact Stage 3 pause-safety check at 90%, 80%, 70% retained coverage on valid windows
    u_all_list, p_all_list, h_all_list = [], [], []
    sess_rej_80, sess_p_flags = [], []
    for m in sessions:
        vv = np.asarray(valid_map[m], dtype=bool)
        if not np.any(vv):
            continue
        um = np.asarray(u_triage_map[m][vv], dtype=np.float64)
        pm = np.asarray(pause_map[m][vv], dtype=bool)
        hm = np.asarray(heavy_rbm_map[m][vv], dtype=bool)
        u_all_list.append(um)
        p_all_list.append(pm)
        h_all_list.append(hm)

        ord_m = np.argsort(um, kind="mergesort")
        k80 = max(1, min(um.size, int(round(0.80 * float(um.size)))))
        rej_m = np.ones(um.size, dtype=bool)
        rej_m[ord_m[:k80]] = False
        sess_rej_80.append(rej_m)
        sess_p_flags.append(pm)

    u_val = np.concatenate(u_all_list)
    p_val = np.concatenate(p_all_list)
    h_val = np.concatenate(h_all_list)

    n_tot = u_val.size
    ord_pool = np.argsort(u_val, kind="mergesort")
    cov_stats: dict[str, Any] = {}
    for c_str, c_val in (("0.90", 0.90), ("0.80", 0.80), ("0.70", 0.70)):
        k_keep = max(1, min(n_tot, int(round(c_val * float(n_tot)))))
        rej = np.ones(n_tot, dtype=bool)
        rej[ord_pool[:k_keep]] = False
        rp_pct = float(100.0 * np.mean(rej[p_val])) if np.any(p_val) else 0.0
        rr_pct = float(100.0 * np.mean(rej[~p_val])) if np.any(~p_val) else 0.0
        rh_pct = float(100.0 * np.mean(rej[h_val])) if np.any(h_val) else 0.0
        rc_pct = float(100.0 * np.mean(rej[~h_val])) if np.any(~h_val) else 0.0
        cov_stats[c_str] = {
            "rej_pause_pct": rp_pct,
            "rej_regular_pct": rr_pct,
            "pause_rejection_risk_ratio": float(rp_pct / max(rr_pct, 1e-9)),
            "rej_heavy_rbm_pct": rh_pct,
            "rej_min_move_pct": rc_pct,
            "heavy_rbm_enrichment_ratio": float(rh_pct / max(rc_pct, 1e-9)),
        }

    rej_s_cat = np.concatenate(sess_rej_80)
    p_s_cat = np.concatenate(sess_p_flags)
    rp_s80 = float(100.0 * np.mean(rej_s_cat[p_s_cat])) if np.any(p_s_cat) else 0.0
    rr_s80 = float(100.0 * np.mean(rej_s_cat[~p_s_cat])) if np.any(~p_s_cat) else 0.0
    ratio_sess_80 = float(rp_s80 / max(rr_s80, 1e-9))
    ratio_pool_80 = float(cov_stats["0.80"]["pause_rejection_risk_ratio"])

    # 2. Ungated saturated-RBM vs. Clean/Pause discrimination & 3-state breakdown
    u_sat_list, u_clean_reg_list, u_pause_list = [], [], []
    st_clean, st_pause, st_heavy, st_sat = [], [], [], []
    for m in sessions:
        vv = np.asarray(valid_map[m], dtype=bool)
        pm = np.asarray(pause_map[m], dtype=bool)
        hm = np.asarray(heavy_rbm_map[m], dtype=bool)
        sm = np.asarray(sat_rbm_map[m], dtype=bool)
        ut = triage_by_sess[m]["u_rbm_triage"]
        st = triage_by_sess[m]["state_id"]

        reg_clean = vv & (~pm) & (~hm)
        pause_quiet = vv & pm & (~hm)
        heavy_v = vv & hm

        if np.any(reg_clean):
            u_clean_reg_list.append(ut[reg_clean])
            st_clean.append(st[reg_clean])
        if np.any(vv & pm):
            u_pause_list.append(ut[vv & pm])
        if np.any(pause_quiet):
            st_pause.append(st[pause_quiet])
        if np.any(heavy_v):
            st_heavy.append(st[heavy_v])
        if np.any(sm):
            u_sat_list.append(ut[sm])
            st_sat.append(st[sm])

    u_sat = np.concatenate(u_sat_list) if u_sat_list else np.empty(0, dtype=np.float64)
    u_creg = np.concatenate(u_clean_reg_list) if u_clean_reg_list else np.empty(0, dtype=np.float64)
    u_p_all = np.concatenate(u_pause_list) if u_pause_list else np.empty(0, dtype=np.float64)

    auroc_sat_vs_clean = UQ.exact_auroc_and_fpr95(u_creg, u_sat)
    auroc_sat_vs_pause = UQ.exact_auroc_and_fpr95(u_p_all, u_sat)

    def _state_dist(arr_list: list[np.ndarray]) -> dict[str, float | int]:
        if not arr_list:
            return {"n": 0, "clean_pct": 0.0, "active_rbm_coasting_pct": 0.0, "quiet_pause_visible_pct": 0.0}
        cat = np.concatenate(arr_list)
        return {
            "n": int(cat.size),
            "clean_pct": float(100.0 * np.mean(cat == 0)),
            "active_rbm_coasting_pct": float(100.0 * np.mean(cat == 1)),
            "quiet_pause_visible_pct": float(100.0 * np.mean(cat == 2)),
        }

    return {
        "n_valid_windows": int(n_tot),
        "n_pause_gt5s_windows": int(np.sum(p_val)),
        "n_ungated_saturated_rbm_windows": int(u_sat.size),
        "pooled_coverage_rejection": cov_stats,
        "pause_rejection_ratio_80pct_pooled": ratio_pool_80,
        "pause_rejection_ratio_80pct_within_sess": ratio_sess_80,
        "apnea_pause_safe_at_80pct_pooled": bool(ratio_pool_80 <= float(safety_ratio_limit)),
        "apnea_pause_safe_at_80pct_within_sess": bool(ratio_sess_80 <= float(safety_ratio_limit)),
        "saturated_rbm_vs_clean_breathing": auroc_sat_vs_clean,
        "saturated_rbm_vs_quiet_pause_gt5s": auroc_sat_vs_pause,
        "three_state_distribution_by_stratum": {
            "clean_min_move_valid": _state_dist(st_clean),
            "quiet_pause_gt5s_valid": _state_dist(st_pause),
            "heavy_rbm_valid": _state_dist(st_heavy),
            "ungated_impedance_saturated_rbm": _state_dist(st_sat),
        },
    }


# ===========================================================================
# Stage 5v2 Extensions: Clinical-Grade Intra-Window Excision, Dual-Horizon
# Agile Recovery, Dead-Zone Out-of-Band Doppler Coasting & Huber Phase-Vel
# ===========================================================================

DELTA_AG_UNIFIED: float = 0.015
DZ_S_DOP: float = 0.010
DZ_TAU_P: float = 0.440
DZ_S_P: float = 0.050
DZ_BETA: float = 20.0
FRM_BETA: float = 40.0
FRM_W_MIN: float = 0.05
AGILE_BETA: float = 40.0
AGILE_FRAME_SPLIT: int = 16  # m in 16..27 spans trailing ~12 s of the 30-s window


def _lp_salience_from_zpos_zneg(
    z_pos: np.ndarray,
    z_neg: np.ndarray,
    W_interp_1f: np.ndarray,
    lp_power: float = LP_NORM_POWER,
    eps0: float = SAL_EPS0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact `(N_w, K_grid)` complex spectra -> `l_p`-normalized log-salience `(N_w, N_B)` & cache."""
    p_grid = (np.abs(z_pos) ** 2) + (np.abs(z_neg) ** 2)
    v1 = np.maximum(p_grid @ W_interp_1f.T, 0.0)
    p_exp = float(lp_power)
    s_max = np.max(v1, axis=1, keepdims=True)
    active_v = s_max[:, 0] > 1e-30
    s_safe = np.where(s_max > 1e-30, s_max, 1.0)
    u_scaled = np.where(active_v[:, None], v1 / s_safe, 0.0)
    sum_up = np.sum(u_scaled ** p_exp, axis=1, keepdims=True)
    nu = np.where(active_v[:, None], s_safe * (np.maximum(sum_up, 1e-300) ** (1.0 / p_exp)), 1.0)
    p1_norm = np.where(active_v[:, None], v1 / nu, 0.0)
    phi_ch0 = np.log(p1_norm + float(eps0))
    return phi_ch0, {
        "z_pos": z_pos,
        "z_neg": z_neg,
        "p1_norm": p1_norm,
        "nu": nu,
        "active_v": active_v,
        "lp_power": p_exp,
        "eps0": float(eps0),
    }


def _lp_salience_adjoint_zpos_zneg(
    g_phi_ch0: np.ndarray,
    cache: dict[str, Any],
    W_interp_1f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wirtinger + `l_p` adjoint mapping `dL/dPhi_{t,0}` -> `(gz_pos, gz_neg)`."""
    p1_norm = cache["p1_norm"]
    nu = cache["nu"]
    active_v = cache["active_v"]
    p_exp = float(cache["lp_power"])
    eps0 = float(cache["eps0"])

    g_p1 = np.where(active_v[:, None], g_phi_ch0 / (p1_norm + eps0), 0.0)
    dot_gp = np.sum(g_p1 * p1_norm, axis=1, keepdims=True)
    g_v1 = np.where(
        active_v[:, None],
        (g_p1 - dot_gp * (p1_norm ** (p_exp - 1.0))) / nu,
        0.0,
    )
    g_pgrid = g_v1 @ W_interp_1f
    gz_pos = (2.0 * g_pgrid) * cache["z_pos"]
    gz_neg = (2.0 * g_pgrid) * cache["z_neg"]
    return gz_pos, gz_neg


@lru_cache(maxsize=4)
def _lin_op_frame_views(
    sig_len: int, nfft_psd: int, fs_hz: float, grid_tuple: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    lin_op = _build_linear_operator_cached(sig_len, nfft_psd, fs_hz, grid_tuple)
    k_grid = lin_op.L_grid_pos.shape[0]
    f_band = int(lin_op.band_idx.size)
    t_f = int(lin_op.n_frames)
    lp3 = np.ascontiguousarray(lin_op.L_grid_pos.reshape(k_grid, f_band, t_f))
    ln3 = np.ascontiguousarray(lin_op.L_grid_neg.reshape(k_grid, f_band, t_f))
    return lp3, ln3


def extract_stage5v2_window_features(
    d_raw: np.ndarray,
    x_csd: np.ndarray | None,
    lin_op: LinearSynthesisSpectrumOperator,
    X_band_eq: np.ndarray | None = None,
    U_scales: np.ndarray | None = None,
    lookahead: int = 3,
) -> dict[str, Any]:
    """Extract per-frame `[3.0, 7.5] Hz` Doppler splatter, frame-basis spectra & trailing-12s salience."""
    arr = np.asarray(d_raw, dtype=np.complex128).ravel()
    src_csd = arr if x_csd is None else np.asarray(x_csd, dtype=np.complex128).ravel()
    X_csd, _, _ = stft_complex(src_csd)
    freqs = np.abs(np.fft.fftfreq(int(C.STFT_NFFT), d=1.0 / float(C.FS_RADAR)))
    p_csd = np.abs(X_csd) ** 2
    e_hf_f = np.sum(p_csd[(freqs > 3.0) & (freqs <= 7.5), :], axis=0)
    e_tot_f = np.sum(p_csd[(freqs >= 0.25) & (freqs <= 7.5), :], axis=0)
    r_hf_frame = np.where(e_tot_f > 1e-28, e_hf_f / (e_tot_f + 1e-30), 0.0)
    r_hf_frame = np.clip(r_hf_frame, 0.0, 1.0).astype(np.float64)
    r_hf_lead = float(np.mean(r_hf_frame[:AGILE_FRAME_SPLIT]))
    r_hf_trail = float(np.mean(r_hf_frame[AGILE_FRAME_SPLIT:]))

    if X_band_eq is None or U_scales is None:
        bk = extract_multiscale_hpss_bank(arr, x_csd=src_csd, lookahead=lookahead)
        x_eq = bk["X_band_eq"]
        u_sc = bk["U_scales"]
    else:
        bk = None
        x_eq = np.asarray(X_band_eq, dtype=np.complex128)
        u_sc = np.asarray(U_scales, dtype=np.float64)

    m0 = _exact_sigmoid_array(2.0 * u_sc[1])
    Y_h0 = np.ascontiguousarray(m0 * x_eq, dtype=np.complex128)  # (88, 28)

    grid_tup = tuple(float(x) for x in lin_op.grid_bpm)
    lp3, ln3 = _lin_op_frame_views(lin_op.sig_len, lin_op.nfft_psd, lin_op.fs_hz, grid_tup)
    C_pos = np.ascontiguousarray(np.einsum("gfm,fm->gm", lp3, Y_h0), dtype=np.complex128)
    C_neg = np.ascontiguousarray(np.einsum("gfm,fm->gm", ln3, Y_h0), dtype=np.complex128)

    # Trailing ~12 s agile salience (frames 16..27) via exact factored operator
    zp_12 = np.sum(C_pos[:, AGILE_FRAME_SPLIT:], axis=1, keepdims=True).T  # (1, K_grid)
    zn_12 = np.sum(C_neg[:, AGILE_FRAME_SPLIT:], axis=1, keepdims=True).T  # (1, K_grid)
    phi_ag12, _ = _lp_salience_from_zpos_zneg(zp_12, zn_12, lin_op.W_interp_1f)

    out: dict[str, Any] = {
        "r_hf_frame": r_hf_frame,
        "r_hf_lead": r_hf_lead,
        "r_hf_trail": r_hf_trail,
        "C_pos": C_pos,
        "C_neg": C_neg,
        "phi_agile12_ch0": phi_ag12[0].astype(np.float64),
    }
    if bk is not None:
        out["bank"] = bk
    return out


def compute_session_frame_basis_batch(
    X_band_eq_flat: np.ndarray,
    U_scales: np.ndarray,
    lin_op: LinearSynthesisSpectrumOperator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized session computation of `(C_pos, C_neg, phi_agile12_ch0)` from cached STFT tensors."""
    n_w = int(X_band_eq_flat.shape[0])
    f_band = int(lin_op.band_idx.size)
    t_f = int(lin_op.n_frames)
    m0 = _exact_sigmoid_array(2.0 * np.asarray(U_scales[:, 1], dtype=np.float64))  # (N_w, 88, 28)
    Y_h0 = m0 * np.asarray(X_band_eq_flat, dtype=np.complex128).reshape(n_w, f_band, t_f)

    grid_tup = tuple(float(x) for x in lin_op.grid_bpm)
    lp3, ln3 = _lin_op_frame_views(lin_op.sig_len, lin_op.nfft_psd, lin_op.fs_hz, grid_tup)
    # Reshape (K_grid, F_band, T_f) -> use per-frame BLAS matmul for each m in 0..27
    k_grid = int(lp3.shape[0])
    C_pos = np.empty((n_w, k_grid, t_f), dtype=np.complex128)
    C_neg = np.empty((n_w, k_grid, t_f), dtype=np.complex128)
    for m in range(t_f):
        ym = np.ascontiguousarray(Y_h0[:, :, m])  # (N_w, F_band)
        C_pos[:, :, m] = ym @ lp3[:, :, m].T
        C_neg[:, :, m] = ym @ ln3[:, :, m].T

    zp_12 = np.sum(C_pos[:, :, AGILE_FRAME_SPLIT:], axis=2)
    zn_12 = np.sum(C_neg[:, :, AGILE_FRAME_SPLIT:], axis=2)
    phi_ag12, _ = _lp_salience_from_zpos_zneg(zp_12, zn_12, lin_op.W_interp_1f)
    return C_pos, C_neg, phi_ag12


def robust_phase_vel_huber_nls(bi_w: np.ndarray, bq_w: np.ndarray) -> tuple[float, np.ndarray]:
    """Classical `O(2) x R_{>0}`-invariant Huber phase-velocity RBM suppressor + harmonic NLS (`M1c`).

    Computes instantaneous phase-difference speed ``|Im(z[n] * conj(z[n-1]))| / |z[n]||z[n-1]|``
    on the complex CSD signal, applies MAD-calibrated Cauchy/Huber temporal attenuation over fast
    motion excursions, re-bandpasses in `[0.30, 3.00] Hz`, and decodes with `autocorr_coarse + nls`.
    """
    xc = csd(np.asarray(bi_w, dtype=np.float64), np.asarray(bq_w, dtype=np.float64))
    dr = bandpass(xc)
    n = xc.size
    if n < 8:
        fc = autocorr_coarse(dr)
        return float(nls_estimate(dr, fc)[0]), np.ones(n, dtype=np.float64)

    p_diff = xc[1:] * np.conj(xc[:-1])
    mag_prod = np.abs(xc[1:]) * np.abs(xc[:-1])
    omega_mid = np.where(mag_prod > 1e-24, np.abs(np.imag(p_diff)) / (mag_prod + 1e-30), 0.0)
    omega = np.empty(n, dtype=np.float64)
    omega[0] = omega_mid[0]
    omega[1:] = omega_mid

    # Causal-symmetric 5-sample median smoothing of instantaneous phase velocity
    k5 = np.ones(5, dtype=np.float64) / 5.0
    omega_sm = np.convolve(np.pad(omega, (2, 2), mode="edge"), k5, mode="valid")
    med = float(np.median(omega_sm))
    mad = float(1.4826 * np.median(np.abs(omega_sm - med)))
    scale = max(mad, 0.05 * max(med, 1e-6), 1e-6)
    excess = np.maximum(0.0, (omega_sm - med) / scale - 2.5)
    w_raw = 1.0 / (1.0 + excess ** 2)

    # Smooth attenuation envelope across 16 samples (~1 s) to suppress burst shoulders
    k16 = np.ones(16, dtype=np.float64) / 16.0
    w_env = np.convolve(np.pad(w_raw, (8, 7), mode="edge"), k16, mode="valid")
    w_env = np.clip(w_env, 0.02, 1.0)
    d_clean = bandpass(w_env * dr)
    fc = autocorr_coarse(d_clean)
    return float(nls_estimate(d_clean, fc)[0]), w_env


def forward_frame_doppler_ch0(
    C_pos: np.ndarray,
    C_neg: np.ndarray,
    r_hf_frame: np.ndarray,
    lambda_hf: float,
    tau_hf: float,
    lin_op: LinearSynthesisSpectrumOperator,
    beta: float = FRM_BETA,
    w_min: float = FRM_W_MIN,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Differentiable intra-window Frame-Doppler soft excision forward pass -> `(N_w, N_B)`."""
    cp = np.asarray(C_pos, dtype=np.complex128)
    cn = np.asarray(C_neg, dtype=np.complex128)
    rhf = np.asarray(r_hf_frame, dtype=np.float64)
    lam = float(lambda_hf)
    tau = float(tau_hf)
    b = float(beta)
    wm = float(w_min)

    u = b * (rhf - tau)
    sp = np.logaddexp(0.0, u) / b
    sig = expit(u)
    e_w = np.exp(-np.clip(lam * sp, 0.0, 60.0))
    w_frm = wm + (1.0 - wm) * e_w  # (N_w, 28)

    z_pos = (cp @ w_frm[:, :, None])[:, :, 0]
    z_neg = (cn @ w_frm[:, :, None])[:, :, 0]
    phi0, lp_cache = _lp_salience_from_zpos_zneg(z_pos, z_neg, lin_op.W_interp_1f)
    cache = {
        "C_pos": cp,
        "C_neg": cn,
        "w_frm": w_frm,
        "e_w": e_w,
        "sp": sp,
        "sig": sig,
        "lambda_hf": lam,
        "tau_hf": tau,
        "w_min": wm,
        "lp_cache": lp_cache,
    }
    return phi0, cache


def backward_frame_doppler_ch0(
    g_phi_ch0: np.ndarray,
    cache: dict[str, Any],
    lin_op: LinearSynthesisSpectrumOperator,
) -> np.ndarray:
    """Exact reverse-mode Wirtinger adjoint wrt `(lambda_hf, tau_hf)`."""
    gz_pos, gz_neg = _lp_salience_adjoint_zpos_zneg(
        g_phi_ch0, cache["lp_cache"], lin_op.W_interp_1f
    )
    # z_pos[n,g] = sum_m C_pos[n,g,m] * w_frm[n,m] -> dP/dw = sum_g Re(gz * conj(C))
    g_w = np.real(
        (gz_pos[:, None, :] @ np.conj(cache["C_pos"]))[:, 0, :]
        + (gz_neg[:, None, :] @ np.conj(cache["C_neg"]))[:, 0, :]
    )
    one_m_wm = 1.0 - float(cache["w_min"])
    e_w = cache["e_w"]
    d_lam = float(np.sum(g_w * (-one_m_wm * e_w * cache["sp"])))
    d_tau = float(np.sum(g_w * (one_m_wm * e_w * float(cache["lambda_hf"]) * cache["sig"])))
    return np.array([d_lam, d_tau], dtype=np.float64)


class FrameDopplerHPSSReadout:
    """2-parameter intra-window Frame-Doppler soft-excision front end (`M1b`)."""

    def __init__(
        self,
        grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
        reg_l2: float = 5e-3,
    ) -> None:
        self.grid_bpm = np.asarray(grid_bpm, dtype=np.float64).ravel()
        self.reg_l2 = float(reg_l2)
        self.theta = np.array([15.0, 0.030], dtype=np.float64)  # (lambda_hf, tau_hf)
        self.bounds: list[tuple[float, float]] = [(0.0, 80.0), (0.005, 0.200)]
        self.n_params = 2
        self.train_history_: dict[str, Any] = {}

    def loss_and_grad(
        self,
        theta: np.ndarray,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator,
    ) -> tuple[float, np.ndarray]:
        p = np.asarray(theta, dtype=np.float64).ravel()
        lam, tau = float(p[0]), float(p[1])
        n_sess = len(sessions_bank)
        total_loss = 0.0
        total_grad = np.zeros(2, dtype=np.float64)
        w1, w5, w6 = 2.0, 4.0, -0.5

        for sb in sessions_bank:
            vm = sb["valid_mask"]
            if not np.any(vm):
                continue
            phi0, cache0 = forward_frame_doppler_ch0(
                sb["C_pos"][vm], sb["C_neg"][vm], sb["r_hf_frame"][vm], lam, tau, lin_op
            )
            logits = w1 * phi0 + w5 * sb["phi_h0_fs"][vm, :, 1] + w6 * sb["phi_h0_fs"][vm, :, 2]
            l_shift = logits - np.max(logits, axis=1, keepdims=True)
            ez = np.exp(l_shift)
            prob = ez / np.sum(ez, axis=1, keepdims=True)
            yhat = prob @ self.grid_bpm

            err = yhat - sb["ref_seq"][vm]
            n_val = float(err.size)
            mse_s = float(np.sum(err * err) / n_val)
            s_rmse = float(np.sqrt(mse_s + 1e-4))
            total_loss += s_rmse / float(n_sess)

            g_yhat = err / (float(n_sess) * s_rmse * n_val)
            g_prob = g_yhat[:, None] * self.grid_bpm[None, :]
            g_logits = prob * (g_prob - np.sum(g_prob * prob, axis=1, keepdims=True))
            total_grad += backward_frame_doppler_ch0(w1 * g_logits, cache0, lin_op)

        # Scaled weak L2 prior keeping tau_hf near 0.03 and lambda_hf regularized
        l_reg = float(self.reg_l2 * (0.001 * (lam ** 2) + ((tau - 0.030) ** 2)))
        g_reg = np.array([2.0 * self.reg_l2 * 0.001 * lam, 2.0 * self.reg_l2 * (tau - 0.030)])
        return float(total_loss + l_reg), (total_grad + g_reg)

    def fit(
        self,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator,
        maxiter: int = 45,
    ) -> "FrameDopplerHPSSReadout":
        res = optimize.minimize(
            fun=lambda th: self.loss_and_grad(th, sessions_bank, lin_op),
            x0=self.theta.copy(),
            method="L-BFGS-B",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-8, "gtol": 1e-5},
        )
        self.theta = np.asarray(res.x, dtype=np.float64)
        self.train_history_ = {
            "success": bool(res.success),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
        }
        return self

    def predict_session_nls(
        self,
        sb: dict[str, Any],
        lin_op: LinearSynthesisSpectrumOperator,
    ) -> np.ndarray:
        """Exact `bandpass(istft(w_frm * M_H0 * X_band_eq)) -> autocorr_coarse -> nls_estimate`."""
        lam, tau = float(self.theta[0]), float(self.theta[1])
        u = FRM_BETA * (np.asarray(sb["r_hf_frame"], dtype=np.float64) - tau)
        sp = np.logaddexp(0.0, u) / FRM_BETA
        w_frm = FRM_W_MIN + (1.0 - FRM_W_MIN) * np.exp(-np.clip(lam * sp, 0.0, 60.0))
        n_w = int(w_frm.shape[0])
        f_band = int(lin_op.band_idx.size)
        t_f = int(lin_op.n_frames)
        m0 = _exact_sigmoid_array(2.0 * np.asarray(sb["U_scales"][:, 1], dtype=np.float64))
        x_eq = np.asarray(sb["X_band_eq_flat"], dtype=np.complex128).reshape(n_w, f_band, t_f)
        y_flat = (m0 * w_frm[:, None, :] * x_eq).reshape(n_w, -1)
        d_clean_all = y_flat @ lin_op.S_td.T
        est = np.empty(n_w, dtype=np.float64)
        for w in range(n_w):
            dw = d_clean_all[w]
            fc = autocorr_coarse(dw)
            est[w] = float(nls_estimate(dw, fc)[0])
        return est


def deadzone_doppler_gate_and_grad(
    r_p_seq: np.ndarray,
    r_hf_seq: np.ndarray,
    eta_dop: float,
    tau_dop: float,
    eta_p: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smooth Dead-Zone Out-of-Band Doppler Gate `g_t^DZ in (0, 1]` and exact partial derivatives.

    Suppresses emission likelihoods ONLY above the dead-zone threshold on `r_P * r_hf` (active RBM
    with Doppler splatter) or high percussive floor `r_P > 0.44`, remaining ~1.000 on clean
    breathing, stationary phantoms, and quiet apnea pauses (`r_hf ~ 0`).
    """
    rp = np.clip(np.asarray(r_p_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    rhf = np.clip(np.asarray(r_hf_seq, dtype=np.float64).ravel(), 0.0, 1.0)
    m_seq = rp * rhf

    ed = float(eta_dop)
    td = float(tau_dop)
    ep = float(eta_p)

    u_dop = DZ_BETA * (m_seq - td) / DZ_S_DOP
    z_dop = np.logaddexp(0.0, u_dop) / DZ_BETA
    sig_dop = expit(u_dop)

    u_p = DZ_BETA * (rp - DZ_TAU_P) / DZ_S_P
    z_p = np.logaddexp(0.0, u_p) / DZ_BETA

    exponent = -(ed * z_dop + ep * z_p)
    g = np.exp(np.clip(exponent, -60.0, 0.0))
    active = exponent > -60.0
    dg_deta_dop = np.where(active, -g * z_dop, 0.0)
    dg_dtau_dop = np.where(active, g * (ed * sig_dop / DZ_S_DOP), 0.0)
    dg_deta_p = np.where(active, -g * z_p, 0.0)
    return g, dg_deta_dop, dg_dtau_dop, dg_deta_p


def agile_blend_and_grad(
    phi_long: np.ndarray,
    phi_agile: np.ndarray,
    r_hf_lead: np.ndarray,
    r_hf_trail: np.ndarray,
    rho_ag: float,
    delta_ag: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal Dual-Horizon blend between 30-s nominal salience and trailing 12-s agile salience."""
    diff_rhf = np.asarray(r_hf_lead, dtype=np.float64) - np.asarray(r_hf_trail, dtype=np.float64)
    u = AGILE_BETA * (diff_rhf - float(delta_ag))
    s = expit(u)
    alpha = float(rho_ag) * s  # (T,)
    phi_mix = (1.0 - alpha[:, None]) * phi_long + alpha[:, None] * phi_agile
    d_alpha_drho = s
    d_alpha_ddelta = -float(rho_ag) * AGILE_BETA * s * (1.0 - s)
    return phi_mix, alpha, d_alpha_drho, d_alpha_ddelta


class Stage5v2RBMHMM:
    """Unified differentiable causal HMM supporting Stage 5v2 architectures (`M7`, `M8`, `M9`).

    Modes:
      - ``"agile_dual_horizon"`` (`M7_DualHorizon_Agile_FS8`, 10p):
        FilterSafe-8 (8p) + `(rho_ag, delta_ag)` blending 30-s and trailing-12-s saliences.
      - ``"deadzone_doppler_coast"`` (`M8_DeadZone_DopplerCoast_FS11`, 11p):
        FilterSafe-8 (8p) + `(eta_dop, tau_dop, eta_p)` dead-zone out-of-band Doppler coasting.
      - ``"unified_two_stage"`` (`M9_Unified_FrameDoppler_Agile_DZCoast14`, 14p):
        FilterSafe-8 (8p) + Dead-Zone DopplerCoast (3p) + Frame-Doppler Soft Excision (2p)
        + Dual-Horizon Agile-12s weight (1p, fixed ``DELTA_AG_UNIFIED=0.015``).
    """

    VALID_MODES = ("agile_dual_horizon", "deadzone_doppler_coast", "unified_two_stage")

    def __init__(
        self,
        mode: str = "unified_two_stage",
        decoder: str = "causal_forward",
        grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
        reg_l2: float = 5e-3,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {self.VALID_MODES}")
        if decoder not in ("causal_forward", "offline_fb"):
            raise ValueError(f"Unsupported decoder: {decoder!r}")
        self.mode = str(mode)
        self.decoder = str(decoder)
        self.grid_bpm = np.asarray(grid_bpm, dtype=np.float64).ravel()
        self.reg_l2 = float(reg_l2)
        self.params, self.bounds = self._init_params_and_bounds()
        self.n_params = int(self.params.size)
        self.train_history_: dict[str, Any] = {}

    def _init_params_and_bounds(self) -> tuple[np.ndarray, list[tuple[float, float]]]:
        base_fs8 = D.DifferentiableSymmetricHMM(
            mode="linear_filtersafe", decoder=self.decoder, grid_bpm=self.grid_bpm, reg_l2=self.reg_l2
        )
        th = base_fs8.theta.copy()
        bnds = list(base_fs8.bounds)
        if self.mode == "agile_dual_horizon":
            ext = np.array([0.5, 0.015], dtype=np.float64)
            ext_b = [(0.0, 1.0), (0.005, 0.150)]
            return np.concatenate([th, ext]), bnds + ext_b
        if self.mode == "deadzone_doppler_coast":
            ext = np.array([4.0, 0.025, 2.0], dtype=np.float64)
            ext_b = [(0.0, 20.0), (0.008, 0.060), (0.0, 12.0)]
            return np.concatenate([th, ext]), bnds + ext_b
        # unified_two_stage: (eta_dop, tau_dop, eta_p, lambda_hf, tau_hf, rho_ag)
        ext = np.array([4.0, 0.025, 2.0, 12.0, 0.030, 0.5], dtype=np.float64)
        ext_b = [
            (0.0, 20.0),
            (0.008, 0.060),
            (0.0, 12.0),
            (0.0, 80.0),
            (0.005, 0.200),
            (0.0, 1.0),
        ]
        return np.concatenate([th, ext]), bnds + ext_b

    def _regularization_and_grad(self, params: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.asarray(params, dtype=np.float64).ravel()
        if self.reg_l2 <= 0.0:
            return 0.0, np.zeros_like(p)
        prior = np.zeros_like(p)
        prior[0] = 2.0
        w = np.ones_like(p) * self.reg_l2
        w[5:8] = 0.0
        if self.mode == "agile_dual_horizon":
            prior[8], w[8] = 0.0, 0.1 * self.reg_l2
            prior[9], w[9] = 0.025, 0.1 * self.reg_l2
        elif self.mode == "deadzone_doppler_coast":
            prior[8], w[8] = 0.0, 0.05 * self.reg_l2
            prior[9], w[9] = 0.025, 0.5 * self.reg_l2
            prior[10], w[10] = 0.0, 0.2 * self.reg_l2
        else:
            prior[8], w[8] = 0.0, 0.05 * self.reg_l2
            prior[9], w[9] = 0.025, 0.5 * self.reg_l2
            prior[10], w[10] = 0.0, 0.2 * self.reg_l2
            prior[11], w[11] = 0.0, 0.001 * self.reg_l2
            prior[12], w[12] = 0.030, 0.5 * self.reg_l2
            prior[13], w[13] = 0.0, 0.1 * self.reg_l2
        diff = p - prior
        return float(np.sum(w * (diff ** 2))), 2.0 * w * diff

    def _session_forward_components(
        self,
        sb: dict[str, Any],
        p: np.ndarray,
        lin_op: LinearSynthesisSpectrumOperator | None,
    ) -> dict[str, Any]:
        phi_base = sb["phi_h0_fs"]
        phi_fs = np.empty_like(phi_base)
        phi_fs[:, :, 1] = phi_base[:, :, 1]
        phi_fs[:, :, 2] = phi_base[:, :, 2]

        frm_cache = None
        ag_aux = None
        if self.mode == "agile_dual_horizon":
            rho_ag, delta_ag = float(p[8]), float(p[9])
            phi_mix, alpha_ag, da_drho, da_ddelta = agile_blend_and_grad(
                phi_base[:, :, 0],
                sb["phi_agile12_ch0"],
                sb["r_hf_lead"],
                sb["r_hf_trail"],
                rho_ag,
                delta_ag,
            )
            phi_fs[:, :, 0] = phi_mix
            g_gate = np.ones(phi_fs.shape[0], dtype=np.float64)
            gate_derivs = None
            ag_aux = (alpha_ag, da_drho, da_ddelta, phi_base[:, :, 0], sb["phi_agile12_ch0"])
        elif self.mode == "deadzone_doppler_coast":
            phi_fs[:, :, 0] = phi_base[:, :, 0]
            g_gate, dg_ed, dg_td, dg_ep = deadzone_doppler_gate_and_grad(
                sb["r_p_win_seq"], sb["r_hf_win_seq"], float(p[8]), float(p[9]), float(p[10])
            )
            gate_derivs = (dg_ed, dg_td, dg_ep)
            alpha_ag = np.zeros(phi_fs.shape[0], dtype=np.float64)
        else:
            assert lin_op is not None
            lam, tau, rho_ag = float(p[11]), float(p[12]), float(p[13])
            phi_exc, frm_cache = forward_frame_doppler_ch0(
                sb["C_pos"], sb["C_neg"], sb["r_hf_frame"], lam, tau, lin_op
            )
            phi_mix, alpha_ag, da_drho, da_ddelta = agile_blend_and_grad(
                phi_exc,
                sb["phi_agile12_ch0"],
                sb["r_hf_lead"],
                sb["r_hf_trail"],
                rho_ag,
                DELTA_AG_UNIFIED,
            )
            phi_fs[:, :, 0] = phi_mix
            g_gate, dg_ed, dg_td, dg_ep = deadzone_doppler_gate_and_grad(
                sb["r_p_win_seq"], sb["r_hf_win_seq"], float(p[8]), float(p[9]), float(p[10])
            )
            gate_derivs = (dg_ed, dg_td, dg_ep)
            ag_aux = (alpha_ag, da_drho, da_ddelta, phi_exc, sb["phi_agile12_ch0"])

        return {
            "phi_fs": phi_fs,
            "g_gate": g_gate,
            "gate_derivs": gate_derivs,
            "frm_cache": frm_cache,
            "ag_aux": ag_aux,
            "alpha_ag": alpha_ag,
        }

    def loss_and_grad(
        self,
        params: np.ndarray,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator | None = None,
    ) -> tuple[float, np.ndarray]:
        p = np.asarray(params, dtype=np.float64).ravel()
        w_fs = p[:3]
        k1, k2 = float(p[3]), float(p[4])
        lss, lsj, lpi = float(p[5]), float(p[6]), float(p[7])

        t_mat, (dt_ss, dt_sj, dt_pi) = D.build_mixture_transition_and_grad(
            self.grid_bpm, lss, lsj, lpi
        )
        n_sess = len(sessions_bank)
        total_loss = 0.0
        total_grad = np.zeros_like(p)
        g_t_acc = np.zeros_like(t_mat)

        for sb in sessions_bank:
            comp = self._session_forward_components(sb, p, lin_op)
            phi_fs = comp["phi_fs"]
            g_gate = comp["g_gate"]

            s_pt = phi_fs @ w_fs
            ell_fs8, s_pad = D._symmetric_edge_conv5(s_pt, k1, k2)
            ell_rbm = g_gate[:, None] * ell_fs8

            preds, f_cache = D.forward_hmm_predictions_and_bptt(
                ell_rbm, t_mat, self.grid_bpm, decoder=self.decoder
            )
            yhat = preds["est_mmse"]
            vm = sb["valid_mask"]
            n_val = max(1, int(np.sum(vm)))
            err = np.where(vm, yhat - sb["ref_seq"], 0.0)
            mse_s = float(np.sum(err * err) / float(n_val))
            s_rmse = float(np.sqrt(mse_s + 1e-4))
            total_loss += s_rmse / float(n_sess)

            g_yhat = err / (float(n_sess) * s_rmse * float(n_val))
            g_ell_rbm, g_t = D.bptt_hmm_adjoint(
                g_yhat, t_mat, self.grid_bpm, f_cache, decoder=self.decoder
            )
            g_t_acc += g_t

            if comp["gate_derivs"] is not None:
                dg_ed, dg_td, dg_ep = comp["gate_derivs"]
                dot_g = np.sum(g_ell_rbm * ell_fs8, axis=1)
                total_grad[8] += float(np.sum(dg_ed * dot_g))
                total_grad[9] += float(np.sum(dg_td * dot_g))
                total_grad[10] += float(np.sum(dg_ep * dot_g))

            g_ell_fs8 = g_gate[:, None] * g_ell_rbm
            g_spt, g_k1, g_k2 = D._symmetric_edge_conv5_grad(g_ell_fs8, s_pad, k1, k2)
            total_grad[:3] += np.einsum("tb,tbc->c", g_spt, phi_fs)
            total_grad[3] += g_k1
            total_grad[4] += g_k2

            g_phi_mix = float(w_fs[0]) * g_spt
            if self.mode == "agile_dual_horizon":
                alpha_ag, da_drho, da_ddelta, phi_long, phi_ag = comp["ag_aux"]
                diff_phi = phi_ag - phi_long
                d_alpha_tot = np.sum(g_phi_mix * diff_phi, axis=1)
                total_grad[8] += float(np.sum(d_alpha_tot * da_drho))
                total_grad[9] += float(np.sum(d_alpha_tot * da_ddelta))
            elif self.mode == "unified_two_stage":
                assert lin_op is not None and comp["frm_cache"] is not None
                alpha_ag, da_drho, _, phi_exc, phi_ag = comp["ag_aux"]
                diff_phi = phi_ag - phi_exc
                total_grad[13] += float(np.sum(np.sum(g_phi_mix * diff_phi, axis=1) * da_drho))
                g_phi_exc = (1.0 - alpha_ag[:, None]) * g_phi_mix
                total_grad[11:13] += backward_frame_doppler_ch0(g_phi_exc, comp["frm_cache"], lin_op)

        total_grad[5] += float(np.sum(g_t_acc * dt_ss))
        total_grad[6] += float(np.sum(g_t_acc * dt_sj))
        total_grad[7] += float(np.sum(g_t_acc * dt_pi))

        l_reg, g_reg = self._regularization_and_grad(p)
        return float(total_loss + l_reg), (total_grad + g_reg)

    def fit(
        self,
        sessions_bank: list[dict[str, Any]],
        lin_op: LinearSynthesisSpectrumOperator | None = None,
        maxiter: int = 65,
    ) -> "Stage5v2RBMHMM":
        res = optimize.minimize(
            fun=lambda p: self.loss_and_grad(p, sessions_bank, lin_op),
            x0=self.params.copy(),
            method="L-BFGS-B",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-8, "gtol": 1e-5},
        )
        self.params = np.asarray(res.x, dtype=np.float64)
        self.train_history_ = {
            "success": bool(res.success),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
        }
        return self

    def predict_session(
        self,
        sb: dict[str, Any],
        lin_op: LinearSynthesisSpectrumOperator | None = None,
        grid_bpm: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        grid = self.grid_bpm if grid_bpm is None else np.asarray(grid_bpm, dtype=np.float64).ravel()
        p = self.params
        w_fs = p[:3]
        k1, k2 = float(p[3]), float(p[4])
        lss, lsj, lpi = float(p[5]), float(p[6]), float(p[7])

        t_mat, _ = D.build_mixture_transition_and_grad(grid, lss, lsj, lpi)
        comp = self._session_forward_components(sb, p, lin_op)
        phi_fs = comp["phi_fs"]
        g_gate = comp["g_gate"]

        ell_fs8, _ = D._symmetric_edge_conv5(phi_fs @ w_fs, k1, k2)
        ell_rbm = g_gate[:, None] * ell_fs8
        preds, f_cache = D.forward_hmm_predictions_and_bptt(
            ell_rbm, t_mat, grid, decoder=self.decoder
        )
        alpha = f_cache["alpha"]
        preds["g_rbm_gate"] = g_gate
        preds["alpha_agile"] = comp["alpha_ag"]
        preds["alpha"] = alpha
        preds["u2_post_sd"] = np.clip(preds["post_sd_bpm"] / UQ.UNIFORM_GRID_SD_1BPM, 0.0, 1.0)
        preds["u1_post_ent"] = np.clip(preds["post_entropy"] / max(np.log(float(grid.size)), 1e-12), 0.0, 1.0)
        preds["phi_ch0"] = phi_fs[:, :, 0]
        return preds

    def interpretable_params(self) -> dict[str, float]:
        p = self.params
        out = {
            "w1_p1_clean": float(p[0]),
            "w5_anchor": float(p[1]),
            "w6_p1_raw": float(p[2]),
            "k1": float(p[3]),
            "k2": float(p[4]),
            "sigma_slow_bpm": float(np.exp(p[5])),
            "sigma_jump_bpm": float(np.exp(p[6])),
            "pi_jump": float(_exact_sigmoid_array(np.array([p[7]]))[0]),
        }
        if self.mode == "agile_dual_horizon":
            out["rho_ag"] = float(p[8])
            out["delta_ag"] = float(p[9])
        elif self.mode == "deadzone_doppler_coast":
            out["eta_dop"] = float(p[8])
            out["tau_dop"] = float(p[9])
            out["eta_p"] = float(p[10])
        else:
            out["eta_dop"] = float(p[8])
            out["tau_dop"] = float(p[9])
            out["eta_p"] = float(p[10])
            out["lambda_hf"] = float(p[11])
            out["tau_hf"] = float(p[12])
            out["rho_ag"] = float(p[13])
        return out
