# Oral Defense (*Kolloquium*) & Whiteboard Derivation Mastery Guide

**Candidate:** Hosam Shibly  
**Program:** M.Sc. Artificial Intelligence — Module 13600 (30 ECTS; 75% Written Thesis / 25% Oral Defense)  
**Institution:** Brandenburg University of Technology Cottbus-Senftenberg (BTU, Faculty 1)

This guide prepares you to derive every core equation of the thesis from memory at the whiteboard and answer deep technical questions from the examination committee without hesitation.

---

## 1. CW Quadrature Radar, Jacobi–Anger Harmonics & the `20 bpm` Skirt Paradox (Chapter 2 & Chapter 6)

### Whiteboard Derivation (2 Minutes)
1. **Round-trip carrier phase:** A monostatic continuous-wave (CW) radar at $f_c = 24\text{ GHz}$ ($\lambda = c/f_c = 12.5\text{ mm}$) reflects off an infant's chest at range $R_0 + d(t)$:
   $$\phi(t) = \phi_0 + \frac{4\pi}{\lambda}d(t), \qquad \frac{4\pi}{\lambda} \approx 1.005\text{ rad/mm}.$$
2. **Complex Signal Demodulation (`CSD`, `F0`):** Mean-centering $I$ and $Q$ over each $30\text{ s}$ window removes static DC clutter $(I_0, Q_0)$ without unstable $\operatorname{atan2}$ phase unwrapping near the origin:
   $$x(t) = \bigl(b_I(t) - \bar{b}_I\bigr) + j\bigl(b_Q(t) - \bar{b}_Q\bigr).$$
   Under any constant gain $a > 0$, carrier phase rotation $\vartheta$, and DC shift $c_0 \in \mathbb{C}$, $z'(t) = a e^{j\vartheta} z(t) + c_0 \implies x'(t) = a e^{j\vartheta} x(t)$. When downstream features normalize total window energy, $a$ and $e^{j\vartheta}$ cancel completely ($SO(2)\times\mathbb{R}_{>0}$ invariance).
3. **Jacobi–Anger harmonic generation:** For $d(t) = A_r \sin(2\pi f_b t)$ with modulation index $\beta = \frac{4\pi A_r}{\lambda}$:
   $$e^{j\beta\sin(2\pi f_b t)} = \sum_{n=-\infty}^{\infty} J_n(\beta)\,e^{j 2\pi n f_b t}.$$
   Even for pure sinusoidal chest motion (zero body movement), phase modulation creates harmonics at $2 f_b, 3 f_b, \dots$ with amplitudes $|J_n(\beta)|$.
4. **Why Stage 2 synthetic `20 bpm` fails (`MAE = 20.0 bpm`) while Stage 4 phantom `20BPM_deep` succeeds (`RMSE = 0.095 bpm`):**
   - Our locked `bandpass()` applies zero-phase `filtfilt` with a 64-tap Kaiser FIR ($[0.30, 3.00]\text{ Hz}$, $\beta_K = 6.5$) **twice**: once before HPSS ($d_{\mathrm{raw}}$) and once after HPSS ($d_{\mathrm{clean}}$).
   - Each `filtfilt` squares $|H_{\mathrm{FIR}}(f)|$, so the effective magnitude transfer function is **fourth-power**:
     $$|H_{\mathrm{eff}}(f)| = |H_{\mathrm{FIR}}(f)|^4.$$
   - At $f_b = 20\text{ bpm}$ ($0.333\text{ Hz}$) vs. $2 f_b = 40\text{ bpm}$ ($0.667\text{ Hz}$), $|H_{\mathrm{eff}}(20)| = 0.1002$ and $|H_{\mathrm{eff}}(40)| = 0.8829$ — a relative amplitude factor of $0.1135$ (**$-18.90\text{ dB}$ amplitude / $-37.80\text{ dB}$ power**).
   - For a 1D point reflector, $|H_{\mathrm{eff}}(40) J_2(\beta)| \ge |H_{\mathrm{eff}}(20) J_1(\beta)|$ occurs as soon as $A_r \ge 0.45\text{ mm}$. Our Stage 2 synthetic sweep used a 1D point reflector with $A_r = 1.20\text{ mm}$, so $40\text{ bpm}$ dominated and `R0`/`R2e` locked onto $40\text{ bpm}$.
   - In contrast, on `gleichauf2024` (`20BPM_deep`, laser apex peak-to-peak $1.506\text{ mm}$, $A_{\mathrm{apex}} \approx 0.75\text{ mm}$), the wide-beam $24.2\text{ GHz}$ iSYS-4001 radar integrates coherently over the **3D curved silicone dome plus static mounting frame**, yielding a much smaller spatially averaged modulation index ($|X_{\mathrm{unfilt}}(40)/X_{\mathrm{unfilt}}(20)| = 0.0848 \implies A_{r,\mathrm{eff}} \approx 0.33\text{ mm} < 0.45\text{ mm}$). After $|H_{\mathrm{FIR}}|^4$, the harmonic-to-fundamental power ratio jumps $57\times$ ($0.0072 \to 0.4121$) but stays $< 1$, so `R2e` tracks $20\text{ bpm}$ at $0.095\text{ bpm}$ RMSE!

---

## 2. Forensic Audit, Cohort Imbalance & TOST Equivalence (Chapter 3 & Chapter 4)

### Key Facts to Command
- **Three synchronization regimes (`pool30_sync`, $S=28, K=11, |\mathcal{W}|=6,640$):**
  1. *Cached `v1` NMF lag:* branch-specific leakage (`8.085 bpm` HPSS).
  2. *Shared branch-neutral `raw-NLS` lag ($\hat{\tau}_s$):* primary fair comparison (`7.817 bpm` HPSS).
  3. *Metadata header clock only ($\tau_{\mathrm{meta}}$):* all `28/28` sessions have wall-clock offsets of $+61$ to $+864\text{ s}$ relative to physiological alignment because the laptop and bedside VitaGuard wall clocks were not NTP-synchronized (`Session 12.1` drops to `0` valid windows; HPSS rises to `10.428 bpm`, and all Stage 2 models collapse to $r_{\mathrm{within}} \in [0.094, 0.133]$).
- **26-fold infant window imbalance:** Infant 2 (`Session 2.3`) has `42` valid windows (`0.63%`) vs. Infant 7 with `1,088` windows (`16.4%`). That is why pooled $\mathrm{RMSE}_{\mathrm{pool}}$ is misleading and equal-session $\mathrm{RMSE}_{\mathrm{sess}}$ + infant-clustered Wilcoxon/bootstrap inference are mandatory.
- **Why TOST ($\pm 0.50\text{ bpm}$) $\neq$ standard $p > 0.05$:** Failing to reject $H_0: \mu_1 = \mu_2$ with $K=11$ infants could just mean low power. Two One-Sided Tests (TOST) sets the null hypothesis to *inequivalence* ($|\Delta| \ge 0.50\text{ bpm}$) and requires the $90\%$ CI to lie strictly inside $(-0.50, +0.50)\text{ bpm}$. Zero-STFT-lookahead `H5` had point $\Delta = +0.449\text{ bpm}$ vs. `H0`, inside $0.50$, yet its CI crossed $+0.50$ ($p_{\mathrm{TOST}} = 0.519$), so Gate `G2` rightly rejected equivalence!

---

## 3. `FilterSafe-8` (`R2e`), Exact Adjoint BPTT, KKT Pinning & Shortcut Shrinkage (Chapter 4)

### Whiteboard Derivation: Forward Filter & Exact Adjoint BPTT (3 Minutes)
1. **Passband-safe shift-equivariant emission (`FilterSafe-8`):**
   Over the discrete rate grid $q_k \in \{18, 19, \dots, 90\}\text{ bpm}$ ($K_q = 73$ states), `R2e` uses only the 3 passband-safe channels ($P_{\mathrm{clean}}(f)$, autocorrelation anchor $\phi_{\mathrm{anc}}$, and $P_{\mathrm{raw}}(f)$, clamping harmonic channels $2f, 3f, f/2$ to zero so weights never cross the $3.0\text{ Hz}$ / $0.3\text{ Hz}$ filter edges), smoothed by a symmetric 5-tap frequency kernel $[c_2, c_1, 1, c_1, c_2]$ ($c_m = \kappa_m \ge 0$):
   $$\ell_t(q_k) = (\mathbf{k}_{\mathrm{sym}} * \boldsymbol{\eta}_t)(q_k), \qquad \eta_t(q_k) = w_1 \Phi_{t,1}(q_k) + w_5 \Phi_{t,5}(q_k) + w_6 \Phi_{t,6}(q_k).$$
   No state-specific bias $b_k$ exists $\implies$ shifting $\mathbf{\Phi}_t$ by $+\Delta$ shifts $\ell_t$ by $+\Delta$.
2. **2-Gaussian Toeplitz transition prior:**
   $$A_{jk} \propto (1-\pi_{\mathrm{jump}})\exp\!\left(-\frac{(q_k - q_j)^2}{2\sigma_{\mathrm{slow}}^2}\right) + \pi_{\mathrm{jump}}\exp\!\left(-\frac{(q_k - q_j)^2}{2\sigma_{\mathrm{jump}}^2}\right).$$
3. **Causal forward recursion & MMSE readout:**
   With $e_t(k) = \exp(\ell_t(k) - \max_m \ell_t(m))$:
   $$\tilde{\boldsymbol{\alpha}}_t = \mathbf{e}_t \odot (\mathbf{A}^\top \boldsymbol{\alpha}_{t-1}), \qquad Z_t = \mathbf{1}^\top \tilde{\boldsymbol{\alpha}}_t, \qquad \boldsymbol{\alpha}_t = \frac{\tilde{\boldsymbol{\alpha}}_t}{Z_t}, \qquad \hat{f}_t = \mathbf{q}^\top \boldsymbol{\alpha}_t.$$
4. **Key normalization Jacobian in `bptt_hmm_adjoint` (`thesis/diff_hmm_and_foils.py`):**
   Because $\boldsymbol{\alpha}_t = \tilde{\boldsymbol{\alpha}}_t / (\mathbf{1}^\top \tilde{\boldsymbol{\alpha}}_t)$, for any upstream gradient $\mathbf{g}_{\alpha_t} = \partial \mathcal{L} / \partial \boldsymbol{\alpha}_t$:
   $$\mathbf{g}_{\tilde{\alpha}_t} = \left(\frac{\partial \boldsymbol{\alpha}_t}{\partial \tilde{\boldsymbol{\alpha}}_t}\right)^\top \mathbf{g}_{\alpha_t} = \frac{\mathbf{g}_{\alpha_t} - (\mathbf{g}_{\alpha_t}^\top \boldsymbol{\alpha}_t)\mathbf{1}}{Z_t}.$$
   Then $\nabla_{\mathbf{A}} \mathcal{L} \mathrel{+}= \boldsymbol{\alpha}_{t-1} (\mathbf{g}_{\tilde{\alpha}_t} \odot \mathbf{e}_t)^\top$ and $\mathbf{g}_{\alpha_{t-1}} = \mathbf{A}(\mathbf{g}_{\tilde{\alpha}_t} \odot \mathbf{e}_t)$. Verified against central finite differences to $\le 4.77 \times 10^{-9}$!

### Deep Optimization & Shortcut Forensics (Crucial Examiner Insight!)
- **Why do `8`-parameter `R2e` (`6.849 bpm`) and `3`-parameter `R1a` (`6.990 bpm`) tie after Holm correction ($p_{\mathrm{Holm}} = 0.6641$)?**
  Inspecting the Karush–Kuhn–Tucker (KKT) conditions of `R2e`'s full-cohort L-BFGS-B optimum shows that **`7 of 8` parameters are pinned at their box lower bounds** ($w_1=+2.0$, $w_6=-0.5$, $\kappa_1=0$, $\kappa_2=0$, $\sigma_{\mathrm{slow}}=1.0\text{ bpm}$, $\sigma_{\mathrm{jump}}=5.0\text{ bpm}$, $\pi_{\mathrm{jump}}=0.0009$), with strictly positive KKT boundary multipliers ($\partial \mathcal{L}/\partial \theta_i > 0$), leaving only the anchor weight $w_5 = +3.995$ in the interior ($\partial \mathcal{L}/\partial w_5 \approx -1.8 \times 10^{-6}$). Thus `R2e` collapses to a **1-free-interior-parameter specialization** closely matching `R1a`!
- **Why did memoryless `R3c` (`439p` Ridge) score `5.798 bpm` on `1 Hz` trends yet fail externally (`3.635 bpm`, slope `0.709`)?**
  - *Not* because `R3c` memorized a `10 s` temporal lag—`R3c` and `R3b` are **memoryless single-window maps** and cannot represent cross-window delay!
  - Instead, two statistical effects explain $100\%$ of the gap:
    1. **Systematic reference offset:** Smoothed `1 Hz` VitaGuard trends sit $\sim 2.15\text{ bpm}$ below physical trigger rates, so equivariant physical trackers have a positive bias on `1 Hz` (`R2e` bias $= +2.59\text{ bpm}$), whereas unconstrained regressors fit an intercept that centers `1 Hz` bias at $0.0\text{ bpm}$.
    2. **Linear MMSE prior shrinkage:** Under noisy NICU spectra ($\mathrm{SNR} < 1$), linear MMSE estimation shrinks noisy measurements toward the $\sim 49\text{ bpm}$ NICU cohort mean ($\hat{y} = a \hat{f} + (1-a)\mu_{\mathrm{prior}}$ with $a < 1$). Fitting just a **2-parameter LOPO affine calibration** on `R2e`'s scalar output ($\hat{y}_t = 0.620\,\hat{f}_t^{\mathrm{R2e}} + 16.94$, slope $0.620 \pm 0.041$) drops `R2e`'s `1 Hz` $\mathrm{RMSE}_{\mathrm{sess}}$ from `6.849` to **`5.867 bpm`** — matching `R3c`'s `5.798 bpm` without a 439-parameter vector regressor! And that shrinkage slope ($0.62$–$0.71$) is the exact reason `R3c` collapses to slope **`0.709`** on the external `30–80 bpm` phantom!
- **Is it low parameter count or translation equivariance that prevents shortcut collapse?**
  Our **204-parameter Frequency-Convolutional 1D-CNN + HMM control (`R2g`)** scales equivariant emission capacity by $25\times$ over `R2e` (`1 Hz` $\mathrm{RMSE}_{\mathrm{sess}} = 6.582\text{ bpm}$, `10/11` infants vs `R0` $p_{\mathrm{pat}}=0.0049$; `Trig -10 s` $\mathrm{RMSE}_{\mathrm{sess}} = 8.107\text{ bpm}$, TOST-equivalent to `R2e` at $p_{\mathrm{TOST,pat}}=0.0082$): because its 7-tap parity-symmetric frequency convolutions share weights across all $73$ rate bins without bin-index bias, `R2g` preserves exact translation equivariance (`36 -> 46 bpm` shift `+10.005 bpm`) and transfers zero-touch to the external $24.2\text{ GHz}$ phantom at **`0.0226 bpm` in-band RMSE** (calibration slope **`1.0003`**, `20 bpm` skirt **`0.0992 bpm`**), proving that **symmetry—not mere parameter starvation—prevents shortcut collapse**.

---

## 4. Quiet-Apnea Safety vs. OOD Detection (`WP4`, Chapter 5)

- **The clinical-safety paradox:** During a quiet central/mixed breathing pause ($> 5\text{ s}$, present in `1,581 / 6,640 = 23.8%` of `pool30_sync` windows), periodic chest motion weakens and the window spectrum flattens—just like broadband white noise (WGN). Memoryless spectral entropies (`U3`/`U4`) therefore spike during pauses and reject `1.39x–1.42x` as many pause windows as regular windows, risking silent suppression of real bradypnea/apnea episodes.
- **How `U2` and `U6b` behave:**
  - `U2` (normalized Markov posterior SD, 0 fitted weights, 0 thresholds) relies on temporal state continuity to bridge brief pauses (`1.02x` pause rejection ratio) and lowers selective risk in `10/11` infants (`1 Hz` E-AURC $= -0.245\text{ bpm}$, raw $p_{\mathrm{pat}} = 0.0098$, Holm $0.0781$), but cannot alone catch sustained WGN (`0.841` AUROC).
  - `U6b` combines `U2`, posterior entropy `U1`, and a 3-hop (`6 s`) causal mixture-entropy barrier $b_{\mathrm{ood}} = \operatorname{clip}\bigl((h_{\mathrm{mix}} - \tau_{\mathrm{ood}})/(1 - \tau_{\mathrm{ood}}), 0, 1\bigr)$ via a geometric confidence score:
    $$u_{6b} = 1 - \bigl[(1 - u_2)(1 - u_1)(1 - b_{\mathrm{ood}})\bigr]^{1/3}.$$
    At $\tau_{\mathrm{ood}} = 0.90$, `U6b` keeps pause rejection $\le 1.15\times$ (`1.128x`) while achieving `0.9986` WGN AUROC and `0.9998` Stage 4 stopband (`5–10 bpm`) AUROC.
- **Lookahead honesty in abstention:** Standard risk–coverage curves (`session_macro`) rank windows retrospectively within each test session. Evaluating a strictly causal out-of-fold LOPO threshold ($\hat{\tau}_u^{(k)} = Q_{0.80}^{\mathrm{train}}(u)$ learned only on the 10 training infants) confirms that `U2` still reduces held-out risk causally without test-session lookahead, and calibrating $\tau_{\mathrm{ood}}^{(k)}$ solely on training-fold regular-breathing quantiles (`Q95` $\approx 0.912$) closely matches the locked `0.90` design point.

---

## 5. Finite-$K$ Clustered Conformal Bounds (`WP4–WP5`, Chapter 5)

### Whiteboard Derivation (90 Seconds)
1. **Single-level split conformal rank ceiling:** Given $K_{\mathrm{cal}}$ exchangeable patient-level scores $S_1 \le \dots \le S_{K_{\mathrm{cal}}}$, marginal coverage $\mathbb{P}(S_{\mathrm{new}} \le S_{(i_\alpha)}) \ge 1 - \alpha$ requires rank:
   $$i_\alpha = \bigl\lceil (K_{\mathrm{cal}} + 1)(1 - \alpha) \bigr\rceil \le K_{\mathrm{cal}} \iff \alpha \ge \alpha_{\min} = \frac{1}{K_{\mathrm{cal}} + 1}.$$
   In $11$-infant LOPO, $K_{\mathrm{cal}} = 10 \implies \alpha_{\min} = 1/11 \approx 0.0909$. At $95\%$ ($\alpha = 0.05$), $i_{0.05} = \lceil 11 \times 0.95 \rceil = 11 > 10 \implies \hat{q} = +\infty$ (vacuous). Non-vacuous $95\%$ requires $K_{\mathrm{cal}} \ge 19$.
2. **Two-level hierarchical $\alpha$-splitting (`C4`/`C5`):**
   - Naive unsplit `C5` uses $q_{\mathrm{in}} = 1-\alpha = 0.80$ inside each infant and outer level $\alpha_{\mathrm{out}} = 0.20$ across infants ($i = \lceil 11 \times 0.80 \rceil = 9$). Even under ideal two-level exchangeability, its marginal window lower bound is the product $(1-\alpha_{\mathrm{in}})(1-\alpha_{\mathrm{out}}) = 0.80 \times 0.80 = \mathbf{0.64}$, not $0.80$ (`2/11` infants under-covered, mean width `24.02 bpm`).
   - Enforcing a valid $80\%$ product split sets $1 - \alpha_{\mathrm{in}} = \sqrt{0.80} \approx 0.8944$ and $\alpha_{\mathrm{out}} = 1 - \sqrt{0.80} \approx 0.1056 \implies i = \lceil 11 \times 0.8944 \rceil = 10$ (the maximum across all 10 calibration infants!), achieving **`0/11` under-covered infants** (`min_cov = 81.7%`) at the cost of widening mean interval width to **`38.59 bpm`**.
   - Symmetric Bonferroni splitting ($\alpha_{\mathrm{in}} = \alpha_{\mathrm{out}} = \alpha/2$) is even stricter: $90\%$ requires $\alpha_{\mathrm{out}} = 0.05 \implies K_{\mathrm{cal}} \ge 19$, and $95\%$ requires $\alpha_{\mathrm{out}} = 0.025 \implies K_{\mathrm{cal}} \ge 39$!

---

## 6. Stage 5v2 Random Body Movement Mitigation (`EXP-5`, Chapter 7)

### Whiteboard Derivation: Diff-MS-HPSS, Frame-Doppler Excision, Dead-Zone Coasting & Annotated Ground Truth (3 Minutes)
1. **Exact Wiener-to-Logistic Equivalence & Multi-Scale Soft Mask (`Diff-MS-HPSS`):**
   With scale-homogeneous stabilizer $\varepsilon_1[m] = 10^{-12}\cdot\frac{1}{F_{\mathrm{band}}}\sum_k (H_2[k,m]+P_2[k,m])$:
   $$M_{\mathrm{HPSS}}[k,m] = \frac{\tilde{H}^\gamma}{\tilde{H}^\gamma + \tilde{P}^\gamma} = \sigma\!\left(\gamma\log\frac{\tilde{H}[k,m]}{\tilde{P}[k,m]}\right) \implies M_{\boldsymbol{\psi}}[k,m] = \sigma\!\left(\sum_{s=1}^3 \gamma_s \log\frac{\tilde{H}_s}{\tilde{P}_s} - \beta_M - \kappa_{\mathrm{frm}}\tilde{r}_P[m]\right),$$
   which reduces to locked `H0` to $\le 2.22 \times 10^{-16}$ at $\boldsymbol{\psi}_0=(0,2,0,0,0)$ and stays strictly $SO(2)\times\mathbb{R}_{>0}$-invariant. Via the precomputed $\mathbb{C}$-linear synthesis-filter-PSD matrices $\mathbf{L}_{g,\pm}$, downstream loss gradients $g_{\Phi_{t,0}}$ backpropagate through smooth $\ell_{24}$ normalization into $\boldsymbol{\psi}$ within $\le 1.25 \times 10^{-8}$ central finite-difference error (`M4/M5/M6`).
2. **Percussive Coasting (`M5`/`M6`) vs. Unified Dead-Zone + Frame-Doppler + Agile Architecture (`M8`/`M9`):**
   - **Unthresholded Coasting (`M5`/`M6`):** $\ell_t^{\mathrm{RBM}}(q_k) = (1 - r_P(t))^{\eta_{\mathrm{RBM}}}\,\ell_t^{\mathrm{FS8}}(q_k)$ recovers `FilterSafe-8` at $\eta=0$ (`0.0 bpm`) and pure Markov propagation as $r_P\to 1$. On clinical `1 Hz` trends, `M6` achieves **`6.358 bpm`** (`All Valid`), **`6.900 bpm`** (`Heavy-RBM`), and **`5.948 bpm`** across `175` real saturated bursts (`p_pat=0.00195` vs. `FS8`, `>15 bpm` jumps halved `7.20% -> 3.46%`), but incurs a `~0.19 bpm` clean-phantom tax (`0.189 bpm`) and fails pooled pause safety (`1.68x`).
   - **Stage 5v2 Dead-Zone + Frame-Doppler (`M1b`/`M8`/`M9`):** Weighting STFT frames by $w_{\mathrm{frm}}[m]=\exp(-\lambda_{\mathrm{hf}}\,\mathrm{softplus}(r_{\mathrm{hf}}[m]-\tau_{\mathrm{hf}}))$ (`M1b`, `3.15 ms/win`) and gating emissions strictly above an out-of-band `[3.0, 7.5] Hz` threshold $g_t^{\mathrm{DZ}} = \exp(-\eta_{\mathrm{dop}}\,\mathrm{softplus}(r_{\mathrm{hf}}-\tau_{\mathrm{dop}}))(1-r_P)^{\eta_p\sigma_{\mathrm{act}}}$ plus causal `12 s`/`30 s` agile blending (`M7`/`M9`, FD error $\le 3.81\times 10^{-8}$) eliminates the clean-phantom tax (`M8`: `0.0227`, `M9`: `0.0275 bpm`), cuts severe `-20 dB, 16 s` RF-phase phantom burst error **`10.8x`** (`1.556 -> 0.144 bpm`, `0.00 s` recovery), and wins `Heavy-RBM` breath triggers (**`8.544 bpm`**, $p_{\mathrm{Holm}}=0.0234$) and `Twin_Interference` (**`8.412 bpm`**).
3. **Clinical Observer Ground Truth (`beltrao_data/annotations.pdf`) & Pause-Safe Triage:**
   Digitizing all `36` sessions (`262` bedside events = `184` infant movement, `33` vocal, `27` care interventions, `18` twin interference) proves that `57.96%` of clinically quiet windows saturate impedance while `78.34%` of `Twin_Interference` stays valid (`Session 7.3` `O2-Sensor [170,195] s` triggers `4.51x` $r_{\mathrm{hf}}$ enrichment, peaking at `0.273`). Against `annotations.pdf` (`Active_RBM>=20%`), $r_P \cdot r_{\mathrm{hf}}$ distinguishes active motion from quiet pauses at **`0.8383` AUROC (`0.9578` AUPRC)** vs. `0.6906` for NMF, and decoupled `U6b_R2e + Doppler` keeps pause safety intact (`RR@80% = 1.0453x` pooled / `0.9600x` session).

---

## 7. Rapid-Fire Committee Q&A

1. **"Your `U2` selective risk $p$-value is `0.0098` raw, `0.0781` Holm-adjusted. Can you claim statistical significance?"**  
   *Answer:* "No—under our pre-registered 8-proxy Holm–Bonferroni family at $K=11$ infants, the minimum attainable two-sided Wilcoxon $p$-value is $2/2^{11} \approx 0.0010$, and `10/11` infant wins gives raw $p = 0.0098$, which becomes $0.0781$ after multiplying by $8$. We report `U2` transparently as consistent directional evidence (`10/11` infants on `1 Hz`, `9/11` on `Trig -10 s`, zero fitted weights, `1.02x` pause-safe), not a Holm-confirmed clinical claim."

2. **"Why not use Online Adaptive Conformal Inference (ACI) at the bedside to shrink the `24–39 bpm` intervals?"**  
   *Answer:* "Gibbs & Candès's ACI update $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathbb{1}\{y_t \notin \widehat{C}_t\})$ requires observing the ground-truth respiratory rate $y_t$ after every window. In contactless NICU deployment without adhesive ECG/impedance leads, $y_t$ is unobserved—so autonomous label-driven adaptation is physically impossible outside a wired shadow-mode trial."

3. **"What is the real latency of `FilterSafe-8` (`R2e`)?"**  
   *Answer:* "At the sequence level, the forward HMM decoder has `0 s` block lookahead (`0.0` future-window sensitivity). However, each input window spans $30\text{ s}$ stepped every $2\text{ s}$ (`15 s` window-center group delay, observed as $+6\text{ s}$ against smoothed VitaGuard trends and $+16\text{ s}$ against physical breath triggers), and the locked `H0` HPSS front end uses a centered 7-frame median (`3 s` STFT lookahead) plus block-wise `filtfilt`. Removing STFT lookahead (`H5`/`R2d`) costs $+0.266\text{ bpm}$ (`7.115` vs. `6.849 bpm`). True sample-by-sample causal IIR/online-HPSS streaming is the natural embedded engineering next step."

4. **"Why do `M5`/`M6` suffer a `~0.19 bpm` clean-phantom error when stationary sinusoidal phantoms should be trivially easy?"**  
   *Answer:* "Because even on a noise-free sinusoid, finite STFT leakage puts $r_P \approx 0.25$–$0.30$ in vertical sidelobes; with an unthresholded power gate $g_t = (1-r_P)^{\eta}$ and $\eta \approx 6$, emission log-likelihoods still get attenuated to $g_t \approx 0.15$–$0.20$ and $\sigma_{\mathrm{slow}}$ widens to $\sim 3.0\text{ bpm}$ for burst bridging—exchanging sub-fifth-of-a-bpm stationary precision for a $3.7\text{ bpm} \to 3.5\%$ reduction in catastrophic NICU motion excursions."

5. **"Why couldn't `Diff-MS-HPSS` (`M6`) beat fixed `(7,21)` HPSS (`M5`) by a wide margin when evaluated inside the HMM?"**  
   *Answer:* "Because once an infant moves continuously for $\gtrsim 12\text{ s}$, broadband Doppler splatter covers nearly half of every $30\text{ s}$ window, so *no* fixed or multi-scale single-window time–frequency filter can recover an occluded breathing harmonic—whereas temporal coasting (`g_t`) bridges the burst directly through the HMM prior. Consequently, L-BFGS-B pins $\gamma_1, \gamma_3, \kappa_{\mathrm{frm}}$ at zero inside `M6` (`K=11`)."

6. **"How were AI tools used in this thesis, and how do you guarantee scientific integrity?"**  
   *Answer:* "As documented in our `KI@BTU`-compliant Declaration of Authorship, AI coding and editorial assistants were used for Python modularization, clean-room audit scaffolding, interactive visualization, and LaTeX polishing. Every mathematical model, physical mechanism, and statistical claim was verified deterministically via zero-shared-code clean-room audit scripts (`thesis/audit_*.py`), central finite-difference gradient checks ($\le 3.81 \times 10^{-8}$ across Stage 5v2, $\le 4.77 \times 10^{-9}$ in Stage 2), symmetry/causality fuzzing (`43/43` `pytest` + `19/19` baseline checks), and SHA-256 artifact manifests (`113 + 18`)."
