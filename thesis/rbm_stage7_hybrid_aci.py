"""Stage 7 (`EXP-7`): Hybrid 3-Class AI-Physics RBM & Regime-Adaptive Conformal Prediction.

Pure-NumPy/SciPy/scikit-learn implementation importing shared read-only operators from
Stages 0-6v2 without modifying any existing file:

  1. `CausalThreeClassTCN` + `score_pause_risk_controlled` + `calibrate_pause_risk_control`:
     Strictly causal 3-layer dilated residual 1D-TCN outputting 3-class probabilities
     `[P(Clean), P(Active-RBM), P(Quiet-Pause)]` with exact analytical BPTT (`<= 1e-6` FD),
     exact `0.0` causality, and nested training-fold-only post-hoc pause risk control
     (including patient-level finite-K Conformal Risk Control UCB).
  2. `HybridTCNSwitchingHMM` (`M12c`):
     32-parameter 219-state (`3 x 73`) differentiable Switching State-Space HMM fusing
     clean-phantom-gated 3-class TCN regime log-odds into `psi_1` (Active-RBM) and `psi_2`
     (Quiet-Pause) via physics dead-zone gate `g_t = 1 - exp(-k_g * sum(dz))`, guaranteeing
     exact `g_t == 0.0` (zero clean-phantom tax) on stationary phantoms while providing
     both gated (`M12c_HybridTCN_Gated`) and ungated (`M12c_HybridTCN_Ungated`) ablations
     with exact analytical BPTT (`loss_and_grad` & BLAS `batch_loss_and_grad`).
  3. `evaluate_stabilized_mondrian_conformal` & `evaluate_mondrian_aci`:
     Inner-LOOCV stabilized nonconformity scores (`additive_stabilized` `|e|/(sd_0 + beta*sd)`,
     `winsorized_sd` `|e|/clip(sd, 1.0, sd_cap)`) vs. `raw_sd` under `C5_unsplit` and
     `C5_prod`, plus strictly causal online Regime-Split Adaptive Conformal Inference
     (`Mondrian ACI`, Gibbs & Candes 2021) with independent `alpha_{clean,t}` and
     `alpha_{rbm,t}` tracking.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import optimize
from scipy.special import expit

from thesis import diff_hmm_and_foils as D
from thesis import io_utils as IO
from thesis import rbm_adaptive_hpss_hmm as R
from thesis import rbm_ai_models as AI
from thesis import viterbi_tracker as VT
from thesis import wp3_wp4_uncertainty_conformal as UQ


# ---------------------------------------------------------------------------
# 1. Exp #2: 3-Class Causal TCN (`CausalThreeClassTCN`) & Pause Risk Control
# ---------------------------------------------------------------------------

def _softmax_rows(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable row-wise softmax and log-softmax for `(T, K)` arrays."""
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z_shift)
    sz = np.sum(ez, axis=1, keepdims=True)
    return ez / sz, z_shift - np.log(sz)


def probs_to_tcn_logodds(probs_3: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert `(T, 3)` `[p_clean, p_rbm, p_pause]` into `(T, 2)` log-odds vs Clean."""
    p = np.asarray(probs_3, dtype=np.float64)
    e = float(eps)
    lo_rbm = np.log((p[:, 1] + e) / (p[:, 0] + e))
    lo_pause = np.log((p[:, 2] + e) / (p[:, 0] + e))
    return np.column_stack([lo_rbm, lo_pause])


class CausalThreeClassTCN:
    """Strictly causal 3-layer dilated residual 1D-TCN outputting 3-class `[Clean, RBM, Pause]`.

    Uses smooth `tanh` residual blocks so analytical backprop matches central finite differences
    to `<= 1e-6` across all parameters, with exact `0.0` future-window leakage.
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
        self.n_classes = 3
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
        self.params["Wo"] = rng.normal(0.0, 1.0 / np.sqrt(c), size=(c, self.n_classes))
        self.params["bo"] = np.zeros(self.n_classes, dtype=np.float64)

        self.param_keys = tuple(self.params.keys())
        self.n_params = int(sum(v.size for v in self.params.values()))
        self.mean_ = np.zeros(self.in_dim, dtype=np.float64)
        self.scale_ = np.ones(self.in_dim, dtype=np.float64)
        self.best_val_score_: float = float("nan")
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

    def _forward_logits(self, x_std: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        n_t = x_std.shape[0]
        z0 = x_std @ self.params["W0"] + self.params["b0"]
        h0 = np.tanh(z0)
        h = h0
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
        logits = h @ self.params["Wo"] + self.params["bo"]  # (T, 3)
        return logits, {"x_std": x_std, "h0": h0, "blocks": blocks, "h_final": h}

    def _backward_logits(
        self,
        g_logits: np.ndarray,
        fcache: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        grads: dict[str, np.ndarray] = {}
        grads["Wo"] = fcache["h_final"].T @ g_logits
        grads["bo"] = np.sum(g_logits, axis=0)
        g_h = g_logits @ self.params["Wo"].T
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
        sessions_std: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        weight_decay: float = 2e-3,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Weighted 3-class cross-entropy loss + L2 weight decay with exact analytical gradients."""
        total_w = float(sum(float(np.sum(item[2])) for item in sessions_std))
        total_w = max(total_w, 1e-12)
        total_loss = 0.0
        acc_grads = {k: np.zeros_like(v) for k, v in self.params.items()}

        for x_std, y_cls, sw in sessions_std:
            logits, fcache = self._forward_logits(x_std)
            probs, lsm = _softmax_rows(logits)
            yc = np.asarray(y_cls, dtype=np.intp).ravel()
            sw_f = np.asarray(sw, dtype=np.float64).ravel()
            idx_t = np.arange(yc.size)

            ce = -lsm[idx_t, yc]
            total_loss += float(np.sum(sw_f * ce)) / total_w

            g_logits = probs.copy()
            g_logits[idx_t, yc] -= 1.0
            g_logits *= (sw_f / total_w)[:, None]

            g_s = self._backward_logits(g_logits, fcache)
            for k in self.param_keys:
                acc_grads[k] += g_s[k]

        if float(weight_decay) > 0.0:
            wd = float(weight_decay)
            for k in self.param_keys:
                if k.startswith("W"):
                    w = self.params[k]
                    total_loss += 0.5 * wd * float(np.sum(w * w))
                    acc_grads[k] += wd * w
        return float(total_loss), acc_grads

    def fit_sessions(
        self,
        train_sessions: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        val_sessions: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
        lr: float = 4e-3,
        weight_decay: float = 2e-3,
        max_epochs: int = 120,
        patience: int = 22,
    ) -> "CausalThreeClassTCN":
        """Fit 3-class causal TCN on `(x_raw, y_cls, sample_weight)` with strict fold standardization."""
        active_x = np.concatenate(
            [item[0][item[2] > 0.0] for item in train_sessions if np.any(item[2] > 0.0)],
            axis=0,
        )
        self.mean_ = np.mean(active_x, axis=0)
        sd = np.std(active_x, axis=0)
        self.scale_ = np.where(sd > 1e-6, sd, 1.0)

        def _std_list(
            s_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
            return [((x - self.mean_) / self.scale_, yc, sw) for x, yc, sw in s_list]

        tr_std = _std_list(train_sessions)
        val_std = _std_list(val_sessions) if val_sessions else None

        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        best_val = float("inf")
        best_epoch = 0
        best_params = {k: v.copy() for k, v in self.params.items()}
        no_imp = 0

        for ep in range(1, int(max_epochs) + 1):
            loss, grads = self.loss_and_grad(tr_std, weight_decay=weight_decay)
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
                v_loss, _ = self.loss_and_grad(val_std, weight_decay=0.0)
                score = v_loss
            else:
                score = loss
            if score < best_val - 1e-5:
                best_val = score
                best_epoch = ep
                best_params = {k: v.copy() for k, v in self.params.items()}
                no_imp = 0
            else:
                no_imp += 1
                if val_std and no_imp >= int(patience):
                    break

        self.params = best_params
        self.best_val_score_ = float(best_val)
        self.best_epoch_ = int(best_epoch)
        return self

    fit = fit_sessions

    def predict_logits_session(self, x_raw: np.ndarray) -> np.ndarray:
        x_std = (np.asarray(x_raw, dtype=np.float64) - self.mean_) / self.scale_
        logits, _ = self._forward_logits(x_std)
        return logits

    def predict_proba_session(self, x_raw: np.ndarray) -> np.ndarray:
        probs, _ = _softmax_rows(self.predict_logits_session(x_raw))
        return probs


def score_pause_risk_controlled(
    probs_3: np.ndarray,
    a_rel_log: np.ndarray,
    beta: float = 0.0,
    gamma: float = 0.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Strictly causal smooth pause-risk-controlled RBM triage score in `(0, 1)`.

    `s(t) = sigmoid(log_odds_rbm(t) - beta * log_odds_pause(t) - gamma * relu(-a_rel_log(t) - 0.12))`
    where `log_odds_rbm = log((p_rbm + eps) / (p_clean + eps))` and
    `log_odds_pause = log((p_pause + eps) / (p_clean + eps))`.
    """
    p = np.asarray(probs_3, dtype=np.float64)
    arel = np.asarray(a_rel_log, dtype=np.float64).ravel()
    e = float(eps)
    lo_rbm = np.log((p[:, 1] + e) / (p[:, 0] + e))
    lo_pause = np.log((p[:, 2] + e) / (p[:, 0] + e))
    d_drop = np.maximum(0.0, -arel - 0.12)
    return expit(lo_rbm - float(beta) * lo_pause - float(gamma) * d_drop)


def align_score_via_train_ecdf(
    scores: np.ndarray,
    train_ref_scores: np.ndarray,
) -> np.ndarray:
    """Strictly causal, strictly monotone rank-percentile alignment via training-fold ECDF.

    Maps each window score `s[t]` onto `(0, 1)` using ONLY `train_ref_scores` (e.g., training-fold
    OOF valid-window scores), aligning fold-varying `(beta_k, gamma_k)` outputs onto a common
    retention-quantile scale across outer LOPO folds while preserving strict tail ordering beyond
    `[min(train_ref), max(train_ref)]`. Pointwise in `t` -> exact `0.0` sequence causality.
    """
    s = np.asarray(scores, dtype=np.float64)
    tr = np.asarray(train_ref_scores, dtype=np.float64).ravel()
    tr = np.sort(tr[np.isfinite(tr)])
    if tr.size == 0:
        return np.clip(s, 0.0, 1.0)
    if tr.size == 1:
        return expit((s - float(tr[0])) / 0.1)

    n = float(tr.size)
    u_vals, idx_first, counts = np.unique(tr, return_index=True, return_counts=True)
    u_cdf = (idx_first.astype(np.float64) + 0.5 * counts.astype(np.float64) + 0.5) / (n + 1.0)
    scale_tail = max(float(np.std(tr)), 1e-3)

    out = np.interp(s, u_vals, u_cdf)
    lo_mask = s < u_vals[0]
    hi_mask = s > u_vals[-1]
    if np.any(lo_mask):
        out[lo_mask] = u_cdf[0] * 2.0 * expit((s[lo_mask] - u_vals[0]) / scale_tail)
    if np.any(hi_mask):
        out[hi_mask] = u_cdf[-1] + (1.0 - u_cdf[-1]) * (2.0 * expit((s[hi_mask] - u_vals[-1]) / scale_tail) - 1.0)
    return out


def _eval_pause_rr_and_auroc(
    scores_by_sess: dict[str, np.ndarray],
    valid_by_sess: dict[str, np.ndarray],
    pause_by_sess: dict[str, np.ndarray],
    rbm_by_sess: dict[str, np.ndarray],
    quiet_by_sess: dict[str, np.ndarray] | None = None,
    coverage_level: float = 0.80,
    patient_ucb_alpha: float = 0.20,
) -> dict[str, float]:
    sessions = sorted(scores_by_sess.keys())
    cov = float(coverage_level)

    # Pooled RR@coverage
    u_all = np.concatenate([scores_by_sess[m][valid_by_sess[m]] for m in sessions])
    p_all = np.concatenate([pause_by_sess[m][valid_by_sess[m]] for m in sessions]).astype(bool)
    ord_u = np.argsort(u_all, kind="mergesort")
    rej = np.ones(u_all.size, dtype=bool)
    rej[ord_u[: int(round(cov * u_all.size))]] = False
    denom_pool = float(np.mean(rej[~p_all])) if np.any(~p_all) else 1e-12
    rr_pool = float(np.mean(rej[p_all]) / max(denom_pool, 1e-12)) if np.any(p_all) else 1.0

    # Within-session RR@coverage
    s_rej, s_p = [], []
    pat_rej: dict[int, list[np.ndarray]] = {}
    pat_p: dict[int, list[np.ndarray]] = {}
    for m in sessions:
        vv = np.asarray(valid_by_sess[m], dtype=bool)
        if not np.any(vv):
            continue
        um = np.asarray(scores_by_sess[m][vv], dtype=np.float64)
        pm = np.asarray(pause_by_sess[m][vv], dtype=bool)
        om = np.argsort(um, kind="mergesort")
        rm = np.ones(um.size, dtype=bool)
        rm[om[: int(round(cov * um.size))]] = False
        s_rej.append(rm)
        s_p.append(pm)
        pid = IO.patient_id_of(m)
        pat_rej.setdefault(pid, []).append(rm)
        pat_p.setdefault(pid, []).append(pm)

    rc = np.concatenate(s_rej)
    pc = np.concatenate(s_p)
    denom_sess = float(np.mean(rc[~pc])) if np.any(~pc) else 1e-12
    rr_sess = float(np.mean(rc[pc]) / max(denom_sess, 1e-12)) if np.any(pc) else 1.0

    # Patient-level RR@coverage distribution & finite-K order-statistic UCB
    pat_rrs = []
    for pid in sorted(pat_rej.keys()):
        pr_m = np.concatenate(pat_rej[pid])
        pp_m = np.concatenate(pat_p[pid])
        if int(np.sum(pp_m)) >= 3 and int(np.sum(~pp_m)) >= 3:
            dn = float(np.mean(pr_m[~pp_m]))
            if dn > 1e-12:
                pat_rrs.append(float(np.mean(pr_m[pp_m]) / dn))
    if pat_rrs:
        q_ucb, _, vac = UQ.empirical_order_statistic(np.asarray(pat_rrs, dtype=np.float64), patient_ucb_alpha)
        rr_pat_ucb = float(np.max(pat_rrs)) if vac else float(q_ucb)
        rr_pat_mean = float(np.mean(pat_rrs))
    else:
        rr_pat_ucb = rr_sess
        rr_pat_mean = rr_sess

    # Calibration AUROC (Active-RBM vs Quiet if provided, else Active-RBM vs non-RBM)
    sc_cat = np.concatenate([scores_by_sess[m] for m in sessions])
    pos_m = np.concatenate([np.asarray(rbm_by_sess[m], dtype=bool) for m in sessions])
    if quiet_by_sess is not None:
        neg_m = np.concatenate([np.asarray(quiet_by_sess[m], dtype=bool) for m in sessions])
    else:
        neg_m = ~pos_m
    if np.any(pos_m) and np.any(neg_m):
        auroc = float(UQ.exact_auroc_and_fpr95(sc_cat[neg_m], sc_cat[pos_m])["auroc"])
    else:
        auroc = 0.5

    return {
        "auroc": auroc,
        "rr80_pool": rr_pool,
        "rr80_sess": rr_sess,
        "rr80_pat_mean": rr_pat_mean,
        "rr80_pat_ucb": rr_pat_ucb,
    }


def calibrate_pause_risk_control(
    cal_probs_by_sess: dict[str, np.ndarray],
    cal_arel_by_sess: dict[str, np.ndarray],
    cal_valid_by_sess: dict[str, np.ndarray],
    cal_pause_by_sess: dict[str, np.ndarray],
    cal_rbm_by_sess: dict[str, np.ndarray],
    target_rr: float = 1.08,
    beta_grid: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0, 12.0),
    gamma_grid: tuple[float, ...] = (0.0, 0.5, 1.5, 3.0),
    cal_quiet_by_sess: dict[str, np.ndarray] | None = None,
    use_patient_ucb: bool = False,
    patient_ucb_alpha: float = 0.20,
    coverage_level: float = 0.80,
) -> dict[str, Any]:
    """Select `(beta, gamma)` strictly on training-fold calibration sessions for pause safety.

    Selects the highest-AUROC `(beta, gamma)` satisfying `RR@80%_pool <= target_rr` and
    `RR@80%_sess <= target_rr` (and when `use_patient_ucb=True`, also checking finite-K
    patient-level Conformal Risk Control upper bound `rr80_pat_ucb <= max(target_rr, 1.15)`
    with deterministic safe fallback if no grid point satisfies all constraints).
    """
    sessions = sorted(cal_probs_by_sess.keys())
    rows: list[dict[str, float]] = []
    for beta in beta_grid:
        for gamma in gamma_grid:
            sc_map = {
                m: score_pause_risk_controlled(cal_probs_by_sess[m], cal_arel_by_sess[m], beta, gamma)
                for m in sessions
            }
            met = _eval_pause_rr_and_auroc(
                sc_map,
                cal_valid_by_sess,
                cal_pause_by_sess,
                cal_rbm_by_sess,
                quiet_by_sess=cal_quiet_by_sess,
                coverage_level=coverage_level,
                patient_ucb_alpha=patient_ucb_alpha,
            )
            rows.append({"beta": float(beta), "gamma": float(gamma), **met})

    t_rr = float(target_rr)
    if use_patient_ucb:
        feas_strict = [
            r for r in rows
            if r["rr80_pool"] <= t_rr and r["rr80_sess"] <= t_rr and r["rr80_pat_ucb"] <= max(t_rr + 0.13, 1.15)
        ]
    else:
        feas_strict = []

    feas_base = [r for r in rows if r["rr80_pool"] <= t_rr and r["rr80_sess"] <= t_rr]

    if feas_strict:
        chosen = max(feas_strict, key=lambda r: (r["auroc"], -r["beta"], -r["gamma"]))
        feasible = True
    elif feas_base:
        chosen = max(feas_base, key=lambda r: (r["auroc"], -r["beta"], -r["gamma"]))
        feasible = True
    else:
        chosen = min(rows, key=lambda r: (max(r["rr80_pool"], r["rr80_sess"]), -r["auroc"]))
        feasible = False

    return {
        "beta": float(chosen["beta"]),
        "gamma": float(chosen["gamma"]),
        "target_rr": t_rr,
        "use_patient_ucb": bool(use_patient_ucb),
        "feasible": bool(feasible),
        "cal_auroc": float(chosen["auroc"]),
        "cal_rr80_pool": float(chosen["rr80_pool"]),
        "cal_rr80_sess": float(chosen["rr80_sess"]),
        "cal_rr80_pat_mean": float(chosen["rr80_pat_mean"]),
        "cal_rr80_pat_ucb": float(chosen["rr80_pat_ucb"]),
        "grid_eval": rows,
    }


# ---------------------------------------------------------------------------
# 2. Exp #3: Hybrid Neural-Emission Switching HMM (`HybridTCNSwitchingHMM`, M12c)
# ---------------------------------------------------------------------------

def compute_physics_deadzone_gate(dz_feat: np.ndarray, gate_k: float = 2.0, gated: bool = True) -> np.ndarray:
    """Compute clean-phantom-zero physics dead-zone gate `g_t = 1 - exp(-k_g * sum(dz_t))`."""
    n_t = int(dz_feat.shape[0])
    if not gated:
        return np.ones(n_t, dtype=np.float64)
    dz_sum = np.sum(np.asarray(dz_feat, dtype=np.float64), axis=1)
    return 1.0 - np.exp(-float(gate_k) * dz_sum)


def _extract_tcn_logodds(sb: dict[str, Any], n_t: int) -> np.ndarray:
    if "tcn_logodds" in sb and sb["tcn_logodds"] is not None:
        arr = np.asarray(sb["tcn_logodds"], dtype=np.float64)
        if arr.shape != (n_t, 2):
            raise ValueError(f"tcn_logodds expected shape ({n_t}, 2); got {arr.shape}")
        return arr
    if "tcn_probs_3" in sb and sb["tcn_probs_3"] is not None:
        return probs_to_tcn_logodds(sb["tcn_probs_3"])
    return np.zeros((n_t, 2), dtype=np.float64)


def prepare_hybrid_switching_batch(
    sessions_bank: list[dict[str, Any]],
    semi_supervised: bool = True,
) -> dict[str, Any]:
    """Pack variable-length session dicts (including `tcn_logodds`) into BLAS-batched tensors."""
    batch = AI.prepare_switching_batch(sessions_bank, semi_supervised=semi_supervised)
    lo_list = [_extract_tcn_logodds(sb, int(sb["phi_h0_fs"].shape[0])) for sb in sessions_bank]
    batch["tcn_logodds_act"] = np.concatenate(lo_list, axis=0)
    return batch


class HybridTCNSwitchingHMM(AI.SwitchingRBMHMM):
    """32-parameter 219-state (`3 x 73`) Hybrid Neural-Emission Switching State-Space HMM (`M12c`).

    Extends Stage 6v2's `SwitchingRBMHMM` (30 params) with 2 clean-phantom-gated neural log-odds
    weights `[w_tcn_rbm, w_tcn_pause]`:
      - `psi_1 = p[20] + dz[:,:5] @ p[21:26] + p[30] * (g_t * tcn_logodds[:, 0])`
      - `psi_2 = p[26] + p[27]*dz[:,4] + p[28]*dz[:,5] - p[29]*(dz[:,0]+dz[:,2]+dz[:,3])
                 + p[31] * (g_t * tcn_logodds[:, 1])`
    where `g_t = 1 - exp(-gate_k * sum(dz_t))` when `gated=True` (`g_t == 0.0` identically on
    clean breathing and all 14 stationary `gleichauf2024` phantoms) or `g_t == 1.0` when
    `gated=False` (`M12c_HybridTCN_Ungated` ablation).
    """

    def __init__(
        self,
        semi_supervised: bool = True,
        gated: bool = True,
        gate_k: float = 2.0,
        grid_bpm: np.ndarray = VT.BR_GRID_1BPM,
        reg_l2: float = 5e-3,
    ) -> None:
        self.gated = bool(gated)
        self.gate_k = float(gate_k)
        super().__init__(semi_supervised=semi_supervised, grid_bpm=grid_bpm, reg_l2=reg_l2)

    def _init_params_and_bounds(self) -> tuple[np.ndarray, list[tuple[float, float]]]:
        base_init, base_bounds = super()._init_params_and_bounds()
        init = np.concatenate([base_init, np.array([0.5, 0.5], dtype=np.float64)])
        bounds = list(base_bounds) + [(0.0, 4.0), (0.0, 4.0)]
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

        dz_feat = sb["dz_reg_feat"] if "dz_reg_feat" in sb else AI.extract_deadzone_regime_features(sb)
        n_t = ell_fs.shape[0]
        g_t = compute_physics_deadzone_gate(dz_feat, gate_k=self.gate_k, gated=self.gated)
        tcn_lo = _extract_tcn_logodds(sb, n_t)
        tcn_rbm_eff = g_t * tcn_lo[:, 0]
        tcn_pau_eff = g_t * tcn_lo[:, 1]

        psi_reg = np.zeros((n_t, 3), dtype=np.float64)
        psi_reg[:, 1] = p[20] + dz_feat[:, :5] @ p[21:26] + p[30] * tcn_rbm_eff
        mot_sum = dz_feat[:, 0] + dz_feat[:, 2] + dz_feat[:, 3]
        psi_reg[:, 2] = (
            p[26] + p[27] * dz_feat[:, 4] + p[28] * dz_feat[:, 5] - p[29] * mot_sum + p[31] * tcn_pau_eff
        )

        def _log_softmax(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            zm = z - np.max(z, axis=1, keepdims=True)
            ez = np.exp(zm)
            sz = np.sum(ez, axis=1, keepdims=True)
            return zm - np.log(sz), ez / sz

        lsm0, sm0 = _log_softmax(ell_fs)
        lsm1, sm1 = _log_softmax(gam_rbm * ell_fs)
        lsm2, sm2 = _log_softmax(gam_pau * ell_fs)

        ell_joint = np.empty((n_t, 3, self.grid_bpm.size), dtype=np.float64)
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
            "g_t": g_t,
            "tcn_rbm_eff": tcn_rbm_eff,
            "tcn_pau_eff": tcn_pau_eff,
        }
        return ell_joint, cache

    def _regularization_and_grad(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        if self.reg_l2 <= 0.0:
            return 0.0, np.zeros_like(p)
        prior, _ = self._init_params_and_bounds()
        prior[5] = 0.0
        prior[30:32] = 0.0
        w = np.full_like(p, 0.25 * self.reg_l2)
        w[5] = 0.001 * self.reg_l2
        w[7:12] = 0.05 * self.reg_l2
        w[12:18] = 0.05 * self.reg_l2
        w[20:32] = 0.05 * self.reg_l2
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

        T_reg, dT_reg = AI.build_regime_transition_and_grad(p[12:18])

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
            preds, f_cache = AI.forward_switching_hmm_and_bptt(ell_joint, T_reg, A_mats, self.grid_bpm)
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

            g_ell_joint, g_T_s, (g_A0_s, g_A1_s, g_A2_s) = AI.bptt_switching_hmm_adjoint(
                g_yhat, g_p_reg, T_reg, A_mats, self.grid_bpm, f_cache
            )
            g_T_acc += g_T_s
            g_A0_acc += g_A0_s
            g_A1_acc += g_A1_s
            g_A2_acc += g_A2_s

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
            total_grad[30] += float(np.sum(g_psi1 * e_cache["tcn_rbm_eff"]))
            total_grad[31] += float(np.sum(g_psi2 * e_cache["tcn_pau_eff"]))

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
        A_stack = np.stack([A0, A1, A2], axis=0)
        A_stack_T = np.ascontiguousarray(A_stack.transpose(0, 2, 1))
        T_reg, dT_reg = AI.build_regime_transition_and_grad(p[12:18])
        T_reg_T = np.ascontiguousarray(T_reg.T)

        n_sess = int(batch["n_sess"])
        t_max = int(batch["t_max"])
        n_b = int(self.grid_bpm.size)
        act_st = batch["act_st"]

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

        s_pt_act = phi_fs_act @ w_fs
        ell_fs_act, s_pad_act = D._symmetric_edge_conv5(s_pt_act, k1, k2)

        sig_rbm = float(expit(p[18]))
        sig_pau = float(expit(p[19]))
        gam_rbm = 0.35 * sig_rbm
        gam_pau = 0.65 * sig_pau

        dz_act = batch["dz_act"]
        g_act = compute_physics_deadzone_gate(dz_act, gate_k=self.gate_k, gated=self.gated)
        tcn_lo_act = batch["tcn_logodds_act"]
        tcn_rbm_eff = g_act * tcn_lo_act[:, 0]
        tcn_pau_eff = g_act * tcn_lo_act[:, 1]

        psi1_act = p[20] + dz_act[:, :5] @ p[21:26] + p[30] * tcn_rbm_eff
        mot_act = dz_act[:, 0] + dz_act[:, 2] + dz_act[:, 3]
        psi2_act = (
            p[26] + p[27] * dz_act[:, 4] + p[28] * dz_act[:, 5] - p[29] * mot_act + p[31] * tcn_pau_eff
        )

        def _log_softmax_b(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            zm = z - np.max(z, axis=1, keepdims=True)
            ez = np.exp(zm)
            sz = np.sum(ez, axis=1, keepdims=True)
            return zm - np.log(sz), ez / sz

        lsm0, sm0 = _log_softmax_b(ell_fs_act)
        lsm1, sm1 = _log_softmax_b(gam_rbm * ell_fs_act)
        lsm2, sm2 = _log_softmax_b(gam_pau * ell_fs_act)

        ell_joint_st = np.zeros((n_sess, t_max, 3, n_b), dtype=np.float64)
        ell_joint_act = np.empty((n_act, 3, n_b), dtype=np.float64)
        ell_joint_act[:, 0, :] = lsm0
        ell_joint_act[:, 1, :] = lsm1 + psi1_act[:, None]
        ell_joint_act[:, 2, :] = lsm2 + psi2_act[:, None]
        ell_joint_st[act_st] = ell_joint_act
        ell_joint = np.ascontiguousarray(ell_joint_st.transpose(1, 0, 2, 3))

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
            at_til = T_reg_T @ alpha[t - 1]
            alpha_tilde[t] = at_til
            ap = np.matmul(at_til.transpose(1, 0, 2), A_stack).transpose(1, 0, 2)
            ut = ap * e_mat[t]
            ct = np.sum(ut, axis=(1, 2))
            bad = (~np.isfinite(ct)) | (ct <= 0.0)
            ct_safe = np.where(bad, 1.0, ct)
            alpha[t] = np.where(bad[:, None, None], a0, ut / ct_safe[:, None, None])
            c_norm[t] = ct_safe

        p_rate = np.sum(alpha, axis=2)
        p_reg = np.sum(alpha, axis=3)
        yhat = p_rate @ self.grid_bpm

        vm = batch["valid_pad"]
        n_val = batch["n_val"]
        err = np.where(vm, yhat - batch["ref_pad"], 0.0)
        d = float(huber_delta)
        s_root = np.sqrt(1.0 + (err / d) ** 2)
        loss_per_s = np.sum(np.where(vm, (d ** 2) * (s_root - 1.0), 0.0), axis=0) / n_val
        total_loss = float(np.mean(loss_per_s))
        g_yhat = np.where(vm, err / (float(n_sess) * n_val[None, :] * s_root), 0.0)

        g_p_reg = np.zeros((t_max, n_sess, 3), dtype=np.float64)
        if self.semi_supervised and batch["w_reg_tot"] > 0.0:
            rw = batch["reg_w_pad"]
            rt = batch["reg_t_pad"]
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

        n_ts = (t_max - 1) * n_sess
        at_3 = np.ascontiguousarray(alpha_tilde[1:].reshape(n_ts, 3, n_b).transpose(1, 2, 0))
        gap_3 = np.ascontiguousarray(g_ap_all[1:].reshape(n_ts, 3, n_b).transpose(1, 0, 2))
        g_A_stack = np.matmul(at_3, gap_3)

        al_3 = np.ascontiguousarray(alpha[:-1].transpose(2, 0, 1, 3)).reshape(3, n_ts * n_b)
        gt_3 = np.ascontiguousarray(g_til_all[1:].transpose(2, 0, 1, 3)).reshape(3, n_ts * n_b)
        g_T_acc = al_3 @ gt_3.T

        g_ell_act = g_ell.transpose(1, 0, 2, 3)[act_st]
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
        total_grad[30] = float(np.sum(g_psi1 * tcn_rbm_eff))
        total_grad[31] = float(np.sum(g_psi2 * tcn_pau_eff))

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

    def fit(
        self,
        sessions_bank: list[dict[str, Any]],
        lin_op: R.LinearSynthesisSpectrumOperator,
        maxiter: int = 40,
        huber_delta: float = 5.0,
        reg_ce_weight: float = 0.8,
        use_batched: bool = True,
    ) -> "HybridTCNSwitchingHMM":
        if use_batched and len(sessions_bank) > 1:
            batch = prepare_hybrid_switching_batch(sessions_bank, semi_supervised=self.semi_supervised)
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

    def interpretable_params(self) -> dict[str, Any]:
        out = super().interpretable_params()
        out["gated"] = bool(self.gated)
        out["gate_k"] = float(self.gate_k)
        out["w_tcn_rbm"] = float(self.params[30])
        out["w_tcn_pause"] = float(self.params[31])
        return out


# ---------------------------------------------------------------------------
# 3. Exp #4: Stabilized Nonconformity Scores & Online Mondrian ACI
# ---------------------------------------------------------------------------

def _interval_stats(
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


def _inner_loocv_select_scale(
    tr_pats: list[int],
    pat_data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    candidates: list[tuple[dict[str, float], Callable[[np.ndarray], np.ndarray]]],
    q_lvl: float,
    a_out: float,
    lo_clip: float,
    hi_clip: float,
) -> tuple[dict[str, float], Callable[[np.ndarray], np.ndarray]]:
    """Select scale hyperparameters strictly via inner LOOCV over calibration infants."""
    best_cand = candidates[0]
    best_width = float("inf")

    for meta, fn in candidates:
        sc_p: dict[int, np.ndarray] = {}
        ne_p: dict[int, np.ndarray] = {}
        for p in tr_pats:
            yh, rf, sd, _ = pat_data[p]
            s = np.maximum(fn(sd), 1e-6)
            sc_p[p] = s
            ne_p[p] = np.abs(yh - rf) / s

        widths_in = []
        for p_val in tr_pats:
            cal_ps = [p for p in tr_pats if p != p_val]
            p_qs_all = np.array([float(np.quantile(ne_p[p], q_lvl)) for p in cal_ps], dtype=np.float64)
            q_all, _, _ = UQ.empirical_order_statistic(p_qs_all, a_out)

            p_qs_cl, p_qs_rb = [], []
            for p in cal_ps:
                rb = pat_data[p][3]
                if np.sum(~rb) >= 3:
                    p_qs_cl.append(float(np.quantile(ne_p[p][~rb], q_lvl)))
                if np.sum(rb) >= 3:
                    p_qs_rb.append(float(np.quantile(ne_p[p][rb], q_lvl)))
            q_cl, _, v_cl = UQ.empirical_order_statistic(np.asarray(p_qs_cl, dtype=np.float64), a_out)
            q_rb, _, v_rb = UQ.empirical_order_statistic(np.asarray(p_qs_rb, dtype=np.float64), a_out)
            if v_cl:
                q_cl = q_all
            if v_rb:
                q_rb = q_all

            yh_v, _, _, rb_v = pat_data[p_val]
            rad = np.where(rb_v, q_rb, q_cl) * sc_p[p_val]
            lo_v = np.clip(yh_v - rad, lo_clip, hi_clip)
            hi_v = np.clip(yh_v + rad, lo_clip, hi_clip)
            widths_in.append(float(np.mean(np.maximum(0.0, hi_v - lo_v))))

        mean_w = float(np.mean(widths_in)) if widths_in else float("inf")
        if np.isfinite(mean_w) and mean_w < best_width - 1e-12:
            best_width = mean_w
            best_cand = (meta, fn)

    return best_cand


def evaluate_stabilized_mondrian_conformal(
    cohort: str,
    models_dict: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    ref_valid_map: dict[str, tuple[np.ndarray, np.ndarray]],
    causal_rbm_regime_map: dict[str, np.ndarray] | None = None,
    alpha: float = 0.20,
    fold_regime_maps: dict[int, dict[str, np.ndarray]] | None = None,
    clip_bounds_bpm: tuple[float, float] = (18.0, 90.0),
    add_sd0_grid: tuple[float, ...] = (1.0, 2.5, 4.0, 6.0),
    add_beta_grid: tuple[float, ...] = (0.25, 0.5, 1.0),
    winsor_cap_grid: tuple[float, ...] = (3.0, 5.0, 8.0),
) -> dict[str, Any]:
    """Compare raw SD, constant-scale C4, strictly adaptive additive (`beta > 0`), and winsorized-SD Mondrian conformal.

    Strictly leakage-free: inside each outer LOPO fold, scale parameters `(sd_0, beta)` or
    `sd_cap` are chosen solely via inner LOOCV over the `K_cal = 10` training infants.
    Separating `constant_scale_c4` (`scale == 1.0`) from `additive_adaptive` (`beta > 0`) ensures
    locally adaptive scoring never silently collapses into constant-width conformal.
    """
    if causal_rbm_regime_map is None and fold_regime_maps is None:
        raise ValueError("Either causal_rbm_regime_map or fold_regime_maps must be provided.")

    sessions = [m for m in IO.get_cohort_sessions(cohort, include_zero_valid=False) if np.any(ref_valid_map[m][1])]
    folds = [f for f in IO.iter_lopo_folds(cohort) if any(m in sessions for m in f.test_sessions)]
    target_cov = 1.0 - float(alpha)
    q_in_prod = float(np.sqrt(target_cov))
    alpha_out_prod = float(1.0 - q_in_prod)
    lo_clip, hi_clip = float(clip_bounds_bpm[0]), float(clip_bounds_bpm[1])

    fold_rbm_cache: dict[int, dict[str, np.ndarray]] = {}
    for f in folds:
        pid = int(f.patient_id)
        src = fold_regime_maps[pid] if (fold_regime_maps is not None and pid in fold_regime_maps) else causal_rbm_regime_map
        if src is None:
            raise ValueError(f"Missing regime map for fold patient_id={pid}")
        fold_rbm_cache[pid] = {m: np.asarray(src[m][ref_valid_map[m][1]], dtype=bool) for m in sessions}

    raw_cands = [({"sd_floor": 1.0}, lambda sd: np.maximum(sd, 1.0))]
    const_cands = [({"scale": 1.0, "beta": 0.0}, lambda sd: np.ones_like(sd, dtype=np.float64))]
    add_cands = [
        ({"sd_0": float(s0), "beta": float(bt)}, (lambda sd, _s0=float(s0), _bt=float(bt): _s0 + _bt * sd))
        for s0 in add_sd0_grid
        for bt in add_beta_grid
    ]
    win_cands = [
        ({"sd_floor": 1.0, "sd_cap": float(cap)}, (lambda sd, _cap=float(cap): np.clip(sd, 1.0, _cap)))
        for cap in winsor_cap_grid
    ]
    families = (
        ("raw_sd", raw_cands),
        ("constant_scale_c4", const_cands),
        ("additive_adaptive", add_cands),
        ("winsorized_sd", win_cands),
    )

    results_by_model: dict[str, Any] = {}
    for m_name, (preds_sess, sd_sess) in models_dict.items():
        yhat_v = {m: np.asarray(preds_sess[m][ref_valid_map[m][1]], dtype=np.float64) for m in sessions}
        ref_v = {m: np.asarray(ref_valid_map[m][0][ref_valid_map[m][1]], dtype=np.float64) for m in sessions}
        raw_sd_v = {m: np.maximum(np.asarray(sd_sess[m][ref_valid_map[m][1]], dtype=np.float64), 0.0) for m in sessions}

        fam_out: dict[str, Any] = {}
        for fam_name, cands in families:
            def _run_var(use_prod: bool) -> dict[str, Any]:
                q_lvl = q_in_prod if use_prod else target_cov
                a_out = alpha_out_prod if use_prod else float(alpha)

                p_h, p_hc, p_w, p_wc = [], [], [], []
                p_ch, p_chc, p_cw, p_cwc = [], [], [], []
                p_rh, p_rhc, p_rw, p_rwc = [], [], [], []
                m_h, m_hc, m_w, m_wc = [], [], [], []
                m_ch, m_chc, m_cw, m_cwc = [], [], [], []
                m_rh, m_rhc, m_rw, m_rwc = [], [], [], []

                pat_pc, pat_pcc, pat_prb, pat_pw, pat_pwc, pat_pw_cl, pat_pwc_cl, pat_pw_rb, pat_pwc_rb = (
                    [], [], [], [], [], [], [], [], []
                )
                pat_mc, pat_mcc, pat_mrb, pat_mw, pat_mwc, pat_mw_cl, pat_mwc_cl, pat_mw_rb, pat_mwc_rb = (
                    [], [], [], [], [], [], [], [], []
                )
                fold_rows = []

                for fold in folds:
                    pid = int(fold.patient_id)
                    rbm_v = fold_rbm_cache[pid]
                    tr_ms = [m for m in fold.train_sessions if m in sessions]
                    te_ms = [m for m in fold.test_sessions if m in sessions]
                    tr_pats = sorted({IO.patient_id_of(m) for m in tr_ms})

                    pat_data = {
                        p: (
                            np.concatenate([yhat_v[m] for m in tr_ms if IO.patient_id_of(m) == p]),
                            np.concatenate([ref_v[m] for m in tr_ms if IO.patient_id_of(m) == p]),
                            np.concatenate([raw_sd_v[m] for m in tr_ms if IO.patient_id_of(m) == p]),
                            np.concatenate([rbm_v[m] for m in tr_ms if IO.patient_id_of(m) == p]),
                        )
                        for p in tr_pats
                    }
                    if len(cands) > 1:
                        sel_meta, scale_fn = _inner_loocv_select_scale(
                            tr_pats, pat_data, cands, q_lvl, a_out, lo_clip, hi_clip
                        )
                    else:
                        sel_meta, scale_fn = cands[0]

                    te_yh = np.concatenate([yhat_v[m] for m in te_ms])
                    te_rf = np.concatenate([ref_v[m] for m in te_ms])
                    te_ae = np.abs(te_yh - te_rf)
                    te_sc = np.maximum(scale_fn(np.concatenate([raw_sd_v[m] for m in te_ms])), 1e-6)
                    te_rb = np.concatenate([rbm_v[m] for m in te_ms])
                    te_cl = ~te_rb

                    # Unstratified
                    pat_qs_all = np.array([
                        float(np.quantile(np.abs(pat_data[p][0] - pat_data[p][1]) / np.maximum(scale_fn(pat_data[p][2]), 1e-6), q_lvl))
                        for p in tr_pats
                    ], dtype=np.float64)
                    q_all, _, vac_all = UQ.empirical_order_statistic(pat_qs_all, a_out)
                    rad_a = q_all * te_sc
                    ha = te_ae <= rad_a
                    wa = 2.0 * rad_a
                    loa = np.clip(te_yh - rad_a, lo_clip, hi_clip)
                    hia = np.clip(te_yh + rad_a, lo_clip, hi_clip)
                    wca = np.maximum(0.0, hia - loa)
                    hca = (te_rf >= loa - 1e-12) & (te_rf <= hia + 1e-12)

                    p_h.append(ha); p_hc.append(hca); p_w.append(wa); p_wc.append(wca)
                    pat_pc.append(float(np.mean(ha))); pat_pcc.append(float(np.mean(hca)))
                    pat_pw.append(float(np.mean(wa))); pat_pwc.append(float(np.mean(wca)))
                    if np.any(te_cl):
                        p_ch.append(ha[te_cl]); p_chc.append(hca[te_cl]); p_cw.append(wa[te_cl]); p_cwc.append(wca[te_cl])
                        pat_pw_cl.append(float(np.mean(wa[te_cl]))); pat_pwc_cl.append(float(np.mean(wca[te_cl])))
                    if np.any(te_rb):
                        p_rh.append(ha[te_rb]); p_rhc.append(hca[te_rb]); p_rw.append(wa[te_rb]); p_rwc.append(wca[te_rb])
                        pat_prb.append(float(np.mean(ha[te_rb])))
                        pat_pw_rb.append(float(np.mean(wa[te_rb]))); pat_pwc_rb.append(float(np.mean(wca[te_rb])))

                    # Mondrian
                    pat_qs_cl, pat_qs_rb = [], []
                    for p in tr_pats:
                        ne_p = np.abs(pat_data[p][0] - pat_data[p][1]) / np.maximum(scale_fn(pat_data[p][2]), 1e-6)
                        rb_p = pat_data[p][3]
                        if np.sum(~rb_p) >= 3:
                            pat_qs_cl.append(float(np.quantile(ne_p[~rb_p], q_lvl)))
                        if np.sum(rb_p) >= 3:
                            pat_qs_rb.append(float(np.quantile(ne_p[rb_p], q_lvl)))
                    q_cl, _, vac_cl = UQ.empirical_order_statistic(np.asarray(pat_qs_cl, dtype=np.float64), a_out)
                    q_rb, _, vac_rb = UQ.empirical_order_statistic(np.asarray(pat_qs_rb, dtype=np.float64), a_out)
                    if vac_cl:
                        q_cl = q_all
                    if vac_rb:
                        q_rb = q_all

                    rad_m = np.where(te_rb, q_rb, q_cl) * te_sc
                    hm = te_ae <= rad_m
                    wm = 2.0 * rad_m
                    lom = np.clip(te_yh - rad_m, lo_clip, hi_clip)
                    him = np.clip(te_yh + rad_m, lo_clip, hi_clip)
                    wcm = np.maximum(0.0, him - lom)
                    hcm = (te_rf >= lom - 1e-12) & (te_rf <= him + 1e-12)

                    m_h.append(hm); m_hc.append(hcm); m_w.append(wm); m_wc.append(wcm)
                    pat_mc.append(float(np.mean(hm))); pat_mcc.append(float(np.mean(hcm)))
                    pat_mw.append(float(np.mean(wm))); pat_mwc.append(float(np.mean(wcm)))
                    if np.any(te_cl):
                        m_ch.append(hm[te_cl]); m_chc.append(hcm[te_cl]); m_cw.append(wm[te_cl]); m_cwc.append(wcm[te_cl])
                        pat_mw_cl.append(float(np.mean(wm[te_cl]))); pat_mwc_cl.append(float(np.mean(wcm[te_cl])))
                    if np.any(te_rb):
                        m_rh.append(hm[te_rb]); m_rhc.append(hcm[te_rb]); m_rw.append(wm[te_rb]); m_rwc.append(wcm[te_rb])
                        pat_mrb.append(float(np.mean(hm[te_rb])))
                        pat_mw_rb.append(float(np.mean(wm[te_rb]))); pat_mwc_rb.append(float(np.mean(wcm[te_rb])))

                    fold_rows.append({
                        "patient_id": pid,
                        "selected_params": dict(sel_meta),
                        "q_all": None if vac_all else float(q_all),
                        "q_clean": None if vac_cl else float(q_cl),
                        "q_rbm": None if vac_rb else float(q_rb),
                        "vacuous_clean": bool(vac_cl),
                        "vacuous_rbm": bool(vac_rb),
                        "mean_width_mond_clipped_bpm": float(np.mean(wcm)),
                    })

                u_cl = _interval_stats(p_ch, p_chc, p_cw, p_cwc)
                u_rb = _interval_stats(p_rh, p_rhc, p_rw, p_rwc)
                m_cl = _interval_stats(m_ch, m_chc, m_cw, m_cwc)
                m_rb = _interval_stats(m_rh, m_rhc, m_rw, m_rwc)
                return {
                    "target_coverage": target_cov,
                    "inner_quantile": q_lvl,
                    "outer_alpha": a_out,
                    "unstratified": {
                        "overall": _interval_stats(p_h, p_hc, p_w, p_wc),
                        "clean_stratum": u_cl,
                        "active_rbm_stratum": u_rb,
                        "patient_mean_cov": float(np.mean(pat_pc)),
                        "patient_mean_cov_clipped": float(np.mean(pat_pcc)),
                        "patient_mean_rbm_cov": float(np.mean(pat_prb)) if pat_prb else float("nan"),
                        "patient_mean_width_bpm": float(np.mean(pat_pw)),
                        "patient_mean_width_clipped_bpm": float(np.mean(pat_pwc)),
                        "patient_mean_clean_width_bpm": float(np.mean(pat_pw_cl)) if pat_pw_cl else float("nan"),
                        "patient_mean_clean_width_clipped_bpm": float(np.mean(pat_pwc_cl)) if pat_pwc_cl else float("nan"),
                        "patient_mean_rbm_width_bpm": float(np.mean(pat_pw_rb)) if pat_pw_rb else float("nan"),
                        "patient_mean_rbm_width_clipped_bpm": float(np.mean(pat_pwc_rb)) if pat_pwc_rb else float("nan"),
                        "cond_cov_gap_clean_minus_rbm": float(u_cl["coverage_pooled"] - u_rb["coverage_pooled"]),
                    },
                    "mondrian": {
                        "overall": _interval_stats(m_h, m_hc, m_w, m_wc),
                        "clean_stratum": m_cl,
                        "active_rbm_stratum": m_rb,
                        "patient_mean_cov": float(np.mean(pat_mc)),
                        "patient_mean_cov_clipped": float(np.mean(pat_mcc)),
                        "patient_mean_rbm_cov": float(np.mean(pat_mrb)) if pat_mrb else float("nan"),
                        "patient_mean_width_bpm": float(np.mean(pat_mw)),
                        "patient_mean_width_clipped_bpm": float(np.mean(pat_mwc)),
                        "patient_mean_clean_width_bpm": float(np.mean(pat_mw_cl)) if pat_mw_cl else float("nan"),
                        "patient_mean_clean_width_clipped_bpm": float(np.mean(pat_mwc_cl)) if pat_mwc_cl else float("nan"),
                        "patient_mean_rbm_width_bpm": float(np.mean(pat_mw_rb)) if pat_mw_rb else float("nan"),
                        "patient_mean_rbm_width_clipped_bpm": float(np.mean(pat_mwc_rb)) if pat_mwc_rb else float("nan"),
                        "cond_cov_gap_clean_minus_rbm": float(m_cl["coverage_pooled"] - m_rb["coverage_pooled"]),
                        "all_folds_nonvacuous_clean": bool(all(not r["vacuous_clean"] for r in fold_rows)),
                        "all_folds_nonvacuous_rbm": bool(all(not r["vacuous_rbm"] for r in fold_rows)),
                    },
                    "folds": fold_rows,
                }

            fam_out[fam_name] = {
                "C5_unsplit_80pct": _run_var(use_prod=False),
                "C5_prod_80pct": _run_var(use_prod=True),
            }
        results_by_model[m_name] = fam_out

    return {
        "cohort": cohort,
        "alpha": float(alpha),
        "target_coverage": target_cov,
        "clip_bounds_bpm": [lo_clip, hi_clip],
        "n_sessions": len(sessions),
        "n_patients": len(folds),
        "models": results_by_model,
    }


def run_causal_aci_session(
    yhat: np.ndarray,
    ref: np.ndarray,
    valid_mask: np.ndarray,
    sd: np.ndarray,
    is_rbm: np.ndarray,
    cal_scores_all: np.ndarray,
    cal_scores_clean: np.ndarray,
    cal_scores_rbm: np.ndarray,
    alpha: float = 0.20,
    gamma: float = 0.02,
    mondrian: bool = True,
    scale_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    clip_bounds_bpm: tuple[float, float] = (18.0, 90.0),
    alpha_bounds: tuple[float, float] = (0.005, 0.50),
    delay_hops: int = 1,
) -> dict[str, np.ndarray]:
    """Strictly causal online Adaptive Conformal Inference (Gibbs & Candes 2021) for one session.

    Uses ONLY training-fold calibration score CDFs and strictly past (`<= t - delay_hops`) observed
    errors (`delay_hops=1` corresponds to 2 s 1-hop shadow feedback; `delay_hops=5` = 10 s monitor
    group delay; `delay_hops=15` = 30 s non-overlapping window feedback).
    When `mondrian=True`, maintains two independent causal running levels `alpha_clean_t` and
    `alpha_rbm_t`, updated only on Clean or Active-RBM valid windows respectively.
    """
    yh = np.asarray(yhat, dtype=np.float64).ravel()
    rf = np.asarray(ref, dtype=np.float64).ravel()
    vm = np.asarray(valid_mask, dtype=bool).ravel()
    sd_arr = np.maximum(np.asarray(sd, dtype=np.float64).ravel(), 0.0)
    rb = np.asarray(is_rbm, dtype=bool).ravel()
    n_t = yh.size
    d_hops = max(1, int(delay_hops))

    sc_fn = (lambda s: np.maximum(s, 1.0)) if scale_fn is None else scale_fn
    scales = np.maximum(sc_fn(sd_arr), 1e-6)

    c_all = np.sort(np.asarray(cal_scores_all, dtype=np.float64).ravel())
    c_cl = np.sort(np.asarray(cal_scores_clean, dtype=np.float64).ravel()) if cal_scores_clean.size >= 3 else c_all
    c_rb = np.sort(np.asarray(cal_scores_rbm, dtype=np.float64).ravel()) if cal_scores_rbm.size >= 3 else c_all

    a_lo, a_hi = float(alpha_bounds[0]), float(alpha_bounds[1])
    a0 = float(alpha)
    g = float(gamma)
    lo_b, hi_b = float(clip_bounds_bpm[0]), float(clip_bounds_bpm[1])

    alpha_all = a0
    alpha_cl = a0
    alpha_rb = a0

    alpha_trace = np.empty(n_t, dtype=np.float64)
    rad = np.empty(n_t, dtype=np.float64)
    w_unclip = np.empty(n_t, dtype=np.float64)
    w_clip = np.empty(n_t, dtype=np.float64)
    hit = np.zeros(n_t, dtype=bool)
    hit_clip = np.zeros(n_t, dtype=bool)
    pin_lo = np.zeros(n_t, dtype=bool)
    pin_hi = np.zeros(n_t, dtype=bool)

    def _fast_q(sorted_arr: np.ndarray, q_level: float) -> float:
        n_s = sorted_arr.size
        if n_s == 0:
            return 0.0
        pos = float(np.clip(q_level, 0.0, 1.0)) * float(n_s - 1)
        i0 = int(np.floor(pos))
        i1 = min(n_s - 1, i0 + 1)
        frac = pos - float(i0)
        return float(sorted_arr[i0] * (1.0 - frac) + sorted_arr[i1] * frac)

    pending_by_t: dict[int, list[tuple[bool, float]]] = {}

    for t in range(n_t):
        arrived = pending_by_t.pop(t, None)
        if arrived:
            for is_rb_prev, err_prev in arrived:
                if mondrian:
                    if is_rb_prev:
                        alpha_rb = float(np.clip(alpha_rb + g * (a0 - err_prev), a_lo, a_hi))
                    else:
                        alpha_cl = float(np.clip(alpha_cl + g * (a0 - err_prev), a_lo, a_hi))
                else:
                    alpha_all = float(np.clip(alpha_all + g * (a0 - err_prev), a_lo, a_hi))

        if mondrian:
            if rb[t]:
                a_cur = alpha_rb
                q_t = _fast_q(c_rb, 1.0 - a_cur)
            else:
                a_cur = alpha_cl
                q_t = _fast_q(c_cl, 1.0 - a_cur)
        else:
            a_cur = alpha_all
            q_t = _fast_q(c_all, 1.0 - a_cur)

        alpha_trace[t] = a_cur
        pin_lo[t] = a_cur <= a_lo + 1e-12
        pin_hi[t] = a_cur >= a_hi - 1e-12
        r_t = q_t * float(scales[t])
        rad[t] = r_t
        w_unclip[t] = 2.0 * r_t
        lo_t = min(max(float(yh[t]) - r_t, lo_b), hi_b)
        hi_t = min(max(float(yh[t]) + r_t, lo_b), hi_b)
        w_clip[t] = max(0.0, hi_t - lo_t)

        if vm[t]:
            h_t = abs(float(yh[t]) - float(rf[t])) <= r_t
            hc_t = (float(rf[t]) >= lo_t - 1e-12) and (float(rf[t]) <= hi_t + 1e-12)
            hit[t] = h_t
            hit_clip[t] = hc_t
            err_t = 0.0 if h_t else 1.0
            pending_by_t.setdefault(t + d_hops, []).append((bool(rb[t]), err_t))

    return {
        "alpha_trace": alpha_trace,
        "radius_bpm": rad,
        "width_bpm": w_unclip,
        "width_clipped_bpm": w_clip,
        "hit": hit,
        "hit_clipped": hit_clip,
        "pin_lo": pin_lo,
        "pin_hi": pin_hi,
    }


def evaluate_mondrian_aci(
    cohort: str,
    models_dict: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    ref_valid_map: dict[str, tuple[np.ndarray, np.ndarray]],
    causal_rbm_regime_map: dict[str, np.ndarray] | None = None,
    alpha: float = 0.20,
    gammas: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05),
    primary_gamma: float = 0.02,
    fold_regime_maps: dict[int, dict[str, np.ndarray]] | None = None,
    clip_bounds_bpm: tuple[float, float] = (18.0, 90.0),
    score_modes: tuple[str, ...] = ("stabilized_2p5_0p5", "raw_sd"),
    delay_hops: int = 1,
) -> dict[str, Any]:
    """Evaluate strictly causal Unstratified ACI vs Regime-Split Mondrian ACI across LOPO folds.

    Every test session uses ONLY the `K_cal = 10` training-fold calibration score CDFs and
    strictly past (`<= t - delay_hops`) observed coverage indicators. Also verifies exact `0.0`
    online causality and tracks boundary-pinning rates and worst-infant coverage.
    """
    if causal_rbm_regime_map is None and fold_regime_maps is None:
        raise ValueError("Either causal_rbm_regime_map or fold_regime_maps must be provided.")

    d_hops = max(1, int(delay_hops))
    sessions = [m for m in IO.get_cohort_sessions(cohort, include_zero_valid=False) if np.any(ref_valid_map[m][1])]
    folds = [f for f in IO.iter_lopo_folds(cohort) if any(m in sessions for m in f.test_sessions)]
    lo_clip, hi_clip = float(clip_bounds_bpm[0]), float(clip_bounds_bpm[1])

    score_fn_map: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "stabilized_2p5_0p5": lambda sd: 2.5 + 0.5 * np.maximum(sd, 0.0),
        "raw_sd": lambda sd: np.maximum(sd, 1.0),
    }

    fold_rbm_full: dict[int, dict[str, np.ndarray]] = {}
    for f in folds:
        pid = int(f.patient_id)
        src = fold_regime_maps[pid] if (fold_regime_maps is not None and pid in fold_regime_maps) else causal_rbm_regime_map
        if src is None:
            raise ValueError(f"Missing regime map for fold patient_id={pid}")
        fold_rbm_full[pid] = {m: np.asarray(src[m], dtype=bool) for m in sessions}

    max_causality_diff = 0.0
    causality_checked = False
    results_by_model: dict[str, Any] = {}

    for m_name, (preds_sess, sd_sess) in models_dict.items():
        mode_res: dict[str, Any] = {}
        for smode in score_modes:
            if smode not in score_fn_map:
                raise ValueError(f"Unknown ACI score mode: {smode}")
            sc_fn = score_fn_map[smode]

            gamma_res: dict[str, Any] = {}
            for g in gammas:
                g_key = f"{float(g):g}"
                strat_out: dict[str, Any] = {}

                for tag, use_mond in (("unstratified_aci", False), ("mondrian_aci", True)):
                    h_all, hc_all, w_all, wc_all = [], [], [], []
                    h_cl, hc_cl, w_cl, wc_cl = [], [], [], []
                    h_rb, hc_rb, w_rb, wc_rb = [], [], [], []
                    pin_lo_all, pin_hi_all = [], []
                    pat_c, pat_cc, pat_c_cl, pat_c_rb = [], [], [], []
                    pat_w, pat_wc, pat_wc_cl, pat_wc_rb = [], [], [], []

                    for fold in folds:
                        pid = int(fold.patient_id)
                        rbm_map = fold_rbm_full[pid]
                        tr_ms = [m for m in fold.train_sessions if m in sessions]
                        te_ms = [m for m in fold.test_sessions if m in sessions]

                        cal_all_l, cal_cl_l, cal_rb_l = [], [], []
                        for m in tr_ms:
                            rf, vv = ref_valid_map[m]
                            yh_v = np.asarray(preds_sess[m][vv], dtype=np.float64)
                            rf_v = np.asarray(rf[vv], dtype=np.float64)
                            sd_v = np.asarray(sd_sess[m][vv], dtype=np.float64)
                            rb_v = rbm_map[m][vv]
                            ne = np.abs(yh_v - rf_v) / np.maximum(sc_fn(sd_v), 1e-6)
                            cal_all_l.append(ne)
                            if np.any(~rb_v):
                                cal_cl_l.append(ne[~rb_v])
                            if np.any(rb_v):
                                cal_rb_l.append(ne[rb_v])
                        cal_all = np.concatenate(cal_all_l)
                        cal_cl = np.concatenate(cal_cl_l) if cal_cl_l else cal_all
                        cal_rb = np.concatenate(cal_rb_l) if cal_rb_l else cal_all

                        fh, fhc, fw, fwc, frb = [], [], [], [], []
                        for m in te_ms:
                            rf, vv = ref_valid_map[m]
                            yh_m = np.asarray(preds_sess[m], dtype=np.float64)
                            sd_m = np.asarray(sd_sess[m], dtype=np.float64)
                            rb_m = rbm_map[m]
                            tr = run_causal_aci_session(
                                yh_m, rf, vv, sd_m, rb_m,
                                cal_all, cal_cl, cal_rb,
                                alpha=alpha, gamma=g, mondrian=use_mond,
                                scale_fn=sc_fn, clip_bounds_bpm=(lo_clip, hi_clip),
                                delay_hops=d_hops,
                            )

                            # One-time deterministic online causality verification on first eligible session
                            if (not causality_checked) and use_mond and abs(float(g) - float(primary_gamma)) < 1e-12 and yh_m.size >= 20:
                                t0 = yh_m.size // 2
                                yh_p = yh_m.copy(); yh_p[t0:] += 40.0
                                rf_p = np.asarray(rf, dtype=np.float64).copy(); rf_p[t0:] = 85.0
                                rb_p = rb_m.copy(); rb_p[t0:] = ~rb_p[t0:]
                                tr_p = run_causal_aci_session(
                                    yh_p, rf_p, vv, sd_m, rb_p,
                                    cal_all, cal_cl, cal_rb,
                                    alpha=alpha, gamma=g, mondrian=use_mond,
                                    scale_fn=sc_fn, clip_bounds_bpm=(lo_clip, hi_clip),
                                    delay_hops=d_hops,
                                )
                                max_causality_diff = max(
                                    max_causality_diff,
                                    float(np.max(np.abs(tr["alpha_trace"][:t0] - tr_p["alpha_trace"][:t0]))),
                                    float(np.max(np.abs(tr["width_clipped_bpm"][:t0] - tr_p["width_clipped_bpm"][:t0]))),
                                )
                                causality_checked = True

                            fh.append(tr["hit"][vv])
                            fhc.append(tr["hit_clipped"][vv])
                            fw.append(tr["width_bpm"][vv])
                            fwc.append(tr["width_clipped_bpm"][vv])
                            frb.append(rb_m[vv])
                            pin_lo_all.append(tr["pin_lo"][vv])
                            pin_hi_all.append(tr["pin_hi"][vv])

                        fh_c = np.concatenate(fh)
                        fhc_c = np.concatenate(fhc)
                        fw_c = np.concatenate(fw)
                        fwc_c = np.concatenate(fwc)
                        frb_c = np.concatenate(frb)
                        fcl_c = ~frb_c

                        h_all.append(fh_c); hc_all.append(fhc_c); w_all.append(fw_c); wc_all.append(fwc_c)
                        pat_c.append(float(np.mean(fh_c))); pat_cc.append(float(np.mean(fhc_c)))
                        pat_w.append(float(np.mean(fw_c))); pat_wc.append(float(np.mean(fwc_c)))
                        if np.any(fcl_c):
                            h_cl.append(fh_c[fcl_c]); hc_cl.append(fhc_c[fcl_c])
                            w_cl.append(fw_c[fcl_c]); wc_cl.append(fwc_c[fcl_c])
                            pat_c_cl.append(float(np.mean(fh_c[fcl_c])))
                            pat_wc_cl.append(float(np.mean(fwc_c[fcl_c])))
                        if np.any(frb_c):
                            h_rb.append(fh_c[frb_c]); hc_rb.append(fhc_c[frb_c])
                            w_rb.append(fw_c[frb_c]); wc_rb.append(fwc_c[frb_c])
                            pat_c_rb.append(float(np.mean(fh_c[frb_c])))
                            pat_wc_rb.append(float(np.mean(fwc_c[frb_c])))

                    st_cl = _interval_stats(h_cl, hc_cl, w_cl, wc_cl)
                    st_rb = _interval_stats(h_rb, hc_rb, w_rb, wc_rb)
                    gap = float(st_cl["coverage_pooled"] - st_rb["coverage_pooled"])
                    strat_out[tag] = {
                        "overall": _interval_stats(h_all, hc_all, w_all, wc_all),
                        "clean_stratum": st_cl,
                        "active_rbm_stratum": st_rb,
                        "patient_mean_cov": float(np.mean(pat_c)),
                        "patient_min_cov": float(np.min(pat_c)),
                        "patient_mean_cov_clipped": float(np.mean(pat_cc)),
                        "patient_mean_clean_cov": float(np.mean(pat_c_cl)) if pat_c_cl else float("nan"),
                        "patient_min_clean_cov": float(np.min(pat_c_cl)) if pat_c_cl else float("nan"),
                        "patient_mean_rbm_cov": float(np.mean(pat_c_rb)) if pat_c_rb else float("nan"),
                        "patient_min_rbm_cov": float(np.min(pat_c_rb)) if pat_c_rb else float("nan"),
                        "patient_mean_width_bpm": float(np.mean(pat_w)),
                        "patient_mean_width_clipped_bpm": float(np.mean(pat_wc)),
                        "patient_mean_clean_width_clipped_bpm": float(np.mean(pat_wc_cl)) if pat_wc_cl else float("nan"),
                        "patient_mean_rbm_width_clipped_bpm": float(np.mean(pat_wc_rb)) if pat_wc_rb else float("nan"),
                        "cond_cov_gap_clean_minus_rbm": gap,
                        "abs_cond_cov_gap": float(abs(gap)),
                        "pin_lo_pct": float(100.0 * np.mean(np.concatenate(pin_lo_all))) if pin_lo_all else 0.0,
                        "pin_hi_pct": float(100.0 * np.mean(np.concatenate(pin_hi_all))) if pin_hi_all else 0.0,
                    }
                gamma_res[g_key] = strat_out
            mode_res[smode] = gamma_res
        results_by_model[m_name] = mode_res

    return {
        "cohort": cohort,
        "alpha": float(alpha),
        "target_coverage": 1.0 - float(alpha),
        "delay_hops": d_hops,
        "delay_s": float(2 * d_hops),
        "gammas": [float(g) for g in gammas],
        "primary_gamma": float(primary_gamma),
        "score_modes": list(score_modes),
        "clip_bounds_bpm": [lo_clip, hi_clip],
        "n_sessions": len(sessions),
        "n_patients": len(folds),
        "causality_max_diff": float(max_causality_diff),
        "models": results_by_model,
    }
