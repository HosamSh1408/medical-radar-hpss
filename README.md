# Physics-Constrained Machine Learning for Contactless Neonatal Radar Respiratory Monitoring
### Parsimony, Causal Inductive Bias, Random Body Movement Mitigation, and Safety-Aware Uncertainty Quantification

**Brandenburg University of Technology Cottbus-Senftenberg (BTU)**  
**Faculty 1 — M.Sc. Artificial Intelligence (Module 13600, 30 ECTS)**  
**Author:** Hosam Shibly | **Frozen Stages 0–4:** `113/113` (`ad33e2cc8091dc7e`) | **Stage 5v2 RBM:** `18/18` (`7653ee54eb64bdf9`)

[![Freeze Manifest](https://img.shields.io/badge/SHA256%20freeze-113%2F113%20OK-brightgreen)](#start-here-10-minute-supervisor-review)
[![Stage 5 Manifest](https://img.shields.io/badge/Stage%205v2%20SHA256-18%2F18%20OK-brightgreen)](#start-here-10-minute-supervisor-review)
[![Thesis Suite](https://img.shields.io/badge/pytest-60%2F60%20passing-brightgreen)](#start-here-10-minute-supervisor-review)
[![Locked Baseline](https://img.shields.io/badge/v1%20baseline-19%2F19%20passing-blue)](#start-here-10-minute-supervisor-review)
[![Monograph](https://img.shields.io/badge/monograph-119%20pages%20A4%20twoside-informational)](#manuscript-compilation)

This repository contains the complete, cryptographically verified codebase, claim-gated audit ledger, and LaTeX source for a Master's thesis investigating whether encoding physical radar symmetries ($SO(2)\times\mathbb{R}_{>0}$ I/Q invariance, frequency translation equivariance, and causal discrete Markov continuity) into an **8-parameter differentiable Hidden Markov Model (`FilterSafe-8`, `R2e`)**, a **204-parameter frequency-equivariant 1D-CNN+HMM control (`R2g`)**, and **Stage 5v2 percussive/dead-zone Doppler coasting extensions (`M5`/`M6`/`M8`/`M9`)** outperforms high-capacity unconstrained regressors (`439`–`15,817` parameters) across internal preterm NICU validation, random body movement (RBM) mitigation validated against digitized clinical protocols (`beltrao_data/annotations.pdf`), pause-safe selective uncertainty, and zero-touch external hardware transfer.

---

## Start Here: 10-Minute Supervisor Review

Rather than reading `~25k` lines of orchestration and clean-room audit boilerplate, start with the curated review layer:

1. **Verify integrity & run all automated tests (`~50 s`):**
   ```bash
   pip install -r requirements-thesis.txt
   python3 verify_submission.py
   ```
   Verifies `113/113` Stages 0–4 freeze-manifest hashes, `18/18` Stage 5v2 RBM manifest hashes (`audit/stage5_rbm_manifest.sha256`), checks the frozen Stage 4 (`ad33e2cc...`) and Stage 5v2 (`7653ee54...`) model archives, runs the `56` portable pytest tests on a fresh clone (auto-deselecting the `4` tests that require the unbundled `>4 GB` Zenodo/Figshare raw corpora; all `60/60` run automatically when the full raw corpora are present or via `--force-all-pytest`), and prints the Stage 2–5 tables straight from immutable JSON logs. The post-submission Stage 6 (`24`) and Stage 7 (`24`) manifests are sealed separately under `audit/` and enforced by the test suite and their God-Mode audits.
2. **Open the zero-install interactive NICU Session `7.3` live demo (`0` setup):**
   - Double-click **[`examples/session_7_3_live_demo.html`](examples/session_7_3_live_demo.html)** offline in any browser to replay live causal `FilterSafe-8` (`R2e`) vs. `R0`/`R3a`/`R3b`/`R3c`, toggle `80% C5` conformal tubes & `U2`/`U6b` abstention, and run the `20 bpm` bradypnea & WGN dropout stress test (rebuildable via `python3 examples/build_interactive_demo.py`).
3. **Run or browse the clean executable code tour (`~5 s`):**
   - View rendered outputs & Okabe-Ito plots inline on GitHub: **[`notebooks/supervisor_code_tour.ipynb`](notebooks/supervisor_code_tour.ipynb)**
   - Or run standalone in terminal: `python3 examples/filtersafe_tour.py`
4. **Trace every thesis chapter & equation to exact symbols and line numbers:**
   - **[`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md)** maps Chapters 2–7 directly to the `8` core algorithm modules (`~5.8k` LOC total).

---

## Architecture & Verification Pipeline

```mermaid
flowchart LR
    IQ["24 GHz CW I/Q<br/>(fs=16 Hz, W=30 s)"] --> CSD["Locked F0: CSD +<br/>64-tap Kaiser FIR<br/>[0.30, 3.00] Hz"]
    CSD --> HPSS["Locked H0: Median<br/>HPSS Mask (48/16/256)<br/>(3 s STFT lookahead)"]
    HPSS --> SAL["Folded Salience Tensor<br/>SO(2)xR+ Invariant"]
    SAL --> R2E["R2e FilterSafe-8 (8p)<br/>Causal BPTT HMM<br/>Passband-Safe Ch."]
    SAL --> R3["Rung 3 Foils (439-16k p)<br/>Ridge / MLP / Causal TCN"]
    R2E --> UQ["U2 Post-SD & U6b Barrier<br/>+ C5 Conformal Quantiles"]
    R2E --> EXT["Zero-Touch L4 Transfer<br/>24.2 GHz Simulator (20 scen.)"]
```

---

## Headline Audited Results

### 1. Stage 2 NICU LOPO Complexity Ladder (`pool30_sync`: $K=11$ infants, $S=28$ sessions) & Stage 4 External Transfer

| Model | Params | Lookahead (`Blk/STFT`) | NICU `1 Hz` $\mathrm{RMSE}_{\mathrm{sess}}$ | NICU `Trig -10 s` $\mathrm{RMSE}_{\mathrm{sess}}$ ($p_{\mathrm{Holm}}$ vs `R0`) | External In-Band `>=28 bpm` (Slope) | External `20 bpm` Skirt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0` Locked `HPSS+NLS` | `0` | `0 / 3 s` | `7.817` | `8.727` (baseline) | `0.0284` (`1.0005`) | `0.0694` |
| `R1a` Online Fwd MMSE | `3` | `0 / 3 s` | `6.990` | `8.197` (`0.1953`) | `0.0300` (`1.0002`) | `0.1610` |
| `R1f` Offline FB MMSE | `3` | `inf / 3 s` | `6.395` | `7.597` (`0.0293`) | `0.0149` (`0.9999`) | `0.0527` |
| **`R2e` `FilterSafe-8`** | **`8`** | **`0 / 3 s`** | **`6.849`** (`p_Holm=0.0117`) | **`8.063`** (**`0.0215`**, `10/11` inf.) | **`0.0197`** (**`0.9994`**) | **`0.0949`** |
| `R2g` Equivariant CNN+HMM | `204` | `0 / 3 s` | `6.582` (`raw p=0.0049`) | `8.107` (`TOST p=0.0082` vs `R2e`) | `0.0226` (`1.0003`) | `0.0992` |
| `R3c` Spectral Ridge | `439` | `0 / 3 s` | `5.798` | `8.102` (`1.0000`) | `3.6353` (`0.7090`) | `11.7783` |
| `R3b` Spectral MLP | `14,593` | `0 / 3 s` | `6.584` | `8.515` (`1.0000`) | `3.5022` (`0.9293`) | `32.7040` |
| `R3a` Causal TCN | `15,817` | `0 / 3 s` | `6.075` | `8.498` (`1.0000`) | `3.1782` (`0.8623`) | `23.4714` |

- **KKT boundary saturation & MMSE shortcut forensics:** `7/8` parameters of `R2e` pin at active box lower bounds (leaving interior $w_5 = +3.995$), explaining why `R2e` vs. `R1a` is Holm-non-significant ($p_{\mathrm{pat,Holm}} = 0.6641$ on `1 Hz`, $1.0000$ on `Trig -10 s`); meanwhile, an out-of-sample 2-parameter LOPO affine calibration ($\hat{y}_t = 0.620\,\hat{f}_t^{\mathrm{R2e}} + 16.94 \to 5.867\text{ bpm}$) proves that unconstrained Rung 3 gains on `1 Hz` stem from offset centering and cohort-prior shrinkage rather than physical tracking, while `204`-parameter `R2g` confirms that translation equivariance—not mere parameter scarcity—preserves external transfer.
- **Protocol disclosure:** `R3a`/`R3b` use one held-out validation infant for early stopping (`9` fit / `1` val in LOPO; Patient 12 held out for Stage 4 refit), whereas `R3c`, `R2e`, and `R2g` train on all available training infants (`11` in Stage 4) and `R3c` still collapses externally.

### 2. Stage 3 Uncertainty Quantification, Quiet-Pause Safety & Finite-$K$ Conformal Bounds (`R2e`)

- **Selective risk (`U2_Posterior_SD`, strictly zero-parameter & threshold-free):** Improves E-AURC across `10/11` infants on `1 Hz` (`-0.2454 bpm`, raw $p_{\mathrm{pat}} = 0.0098$, Holm $0.0781$) and `9/11` on `Trig -10 s` (`-0.2929 bpm`, raw $p_{\mathrm{pat}} = 0.0244$, Holm $0.1953$) while keeping quiet `>5 s` pause rejection near unity (`1.02x`; causal out-of-fold `Q80` abstention lowers `1 Hz` $\mathrm{RMSE}_{\mathrm{sess}}$ to `6.724 bpm` at `0.99x` pause ratio).
- **Pause-safety vs. OOD trade-off (`U6b`):** Memoryless spectral entropies (`U3`/`U4`: `1.39x–1.42x`) and the `5`-parameter regularized linear composite (`U6c`: `1.24x`, `1 Hz` CI `[-0.5907, +0.0267]`) violate the `<= 1.15x` pause-safety cap; `U6b` (zero-fitted-weight heuristic geometric barrier with $\tau_{\mathrm{ood}}=0.90$, 3-hop history) achieves `1.1275x` pooled / `1.1209x` session pause safety, `0.9986` WGN AUROC (`0.0036` FPR@95%TPR), and `0.9998` Stage 4 stopband AUROC.
- **Finite-$K$ conformal limit & product $\alpha$-split:** At $K_{\mathrm{cal}}=10$ exchangeable calibration infants, $\alpha_{\min}=1/11\approx 0.0909$, rendering **95% patient-exchangeable split-conformal intervals vacuous (`width = inf`; $K_{\mathrm{cal}}\ge 19$ required)**; at `80%`, unsplit hierarchical calibration (`C5`) attains `0.8636` mean infant coverage (`2/11` undercovered, **`24.02 bpm` mean full width**), whereas valid product $\alpha$-splitting (`C5_prod`) achieves **`0/11` undercovered infants** (`0.9595` mean, `0.8171` min) at **`38.59 bpm` mean full width** (`18.02 bpm` / `100%` coverage in-band on external `gleichauf2024`).

### 3. Stage 5v2 Random Body Movement Mitigation (`EXP-5`, Chapter 7)

- **Reference-saturation discovery & digitized `annotations.pdf` ground truth:** Across all `20,531` `pool30_sync` radar windows (`20,333` in-overlap), **`13,693` windows (`67.34%`)** fail wired VitaGuard impedance gating during movement saturation. Digitizing Beltrao et al.'s complete clinical observation logs (`beltrao_data/annotations.pdf`: `36` sessions, `262` bedside events = `184` infant movement, `33` vocal transients, `27` care interventions, `18` twin interference) reveals that `57.96%` of `Clinical_Quiet` epochs also saturate wired leads while `78.34%` of `Twin_Interference` (`340/434` windows) passes impedance gating (`Session 7.3` `O2-Sensor [170,195] s` triggers a `4.51x` $r_{\mathrm{hf}}$ surge, peaking at `0.273`).
- **Dual-regime RBM tracking across a 14-model ladder (`M0`–`M9`):**
  - **Clinical `1 Hz` & blackout smoothing (`M5`/`M6`):** Unthresholded percussive coasting (`M6_Joint_DiffMSHPSS_Coasting_FS14`, $\eta_{\mathrm{RBM}} = 5.795$) lowers `All Valid` `1 Hz` $\mathrm{RMSE}_{\mathrm{sess}}$ from `7.817` (`R0`) / `6.849` (`FS8`) to **`6.358 bpm`** (`p_Holm = 0.0127` vs. `R0`), `Heavy-RBM` to **`6.900 bpm`**, and cuts burst excursion RMS across `175` real impedance-saturated blackouts (`11/11` infants) from `6.689` (`FS8`) to **`5.948 bpm`** (`10/11` infants, `p_pat = 0.00195`) while halving `>15 bpm` jumps (`7.20% -> 3.46%`), at the cost of a `~0.19 bpm` clean-phantom precision tax (`0.1891` vs. `0.0200 bpm` `FS8`) and `1.68x–1.79x` naive pause rejection.
  - **Eliminating the precision tax & `10x` RF-phase burst gain (`M8`/`M9`):** Our unified 14-parameter architecture (`M9`, combining intra-window `[3.0, 7.5] Hz` frame-Doppler soft excision `M1b`, `12 s`/`30 s` dual-horizon agility `M7`, and dead-zone Doppler coasting `M8`) preserves clean-phantom precision (**`0.0275 bpm`**, `M8` **`0.0227 bpm`**), slashes sustained `-20 dB, 16 s` RF-phase phantom burst error by **`10.8x`** (`1.556 -> 0.144 bpm`, **`0.00 s`** recovery lag), wins physical lag-aligned `Heavy-RBM` breath triggers (**`8.544 bpm`**, `p_Holm = 0.0234`) and `Twin_Interference` (**`8.412 bpm`**), and halves pooled pause confusion (`1.79x -> 1.245x`, `1.1386x` within-session).
- **Supervised RBM detection & pause-safe triage:** Against independent `annotations.pdf` ground truth (`Active_RBM>=20%`, $n=5{,}732$), `r_P * r_hf` achieves **`0.7553` AUROC** vs. `Clinical_Quiet` and **`0.8383` AUROC (`0.9578` AUPRC)** vs. `Quiet_Apnea >5 s` (beating NMF `0.6906` and passband `r_P` `0.7437`); pairing `U6b_R2e` with `b_motion` keeps `Decoupled_PauseSafe_R2e_DopplerTriage` strictly pause-safe (`RR@80% = 1.0453x` pooled / `0.9600x` session, `<= 1.15x`).

### 4. Epistemic Claim-Gate Status

| Level | Status | Scope |
| :---: | :---: | :--- |
| **`L0–L1`** | Authorized | Cryptographic `v1` parity (`0.0 bpm` on `33/33` caches) & `HPSS+NLS` vs. `NMF+NLS` TOST equivalence ($\pm 0.50\text{ bpm}$). |
| **`L2`** | **BLOCKED** | Exact reproduction of Beltrao et al. (2022) [DOI `10.1038/s41598-022-08836-3`] `N=18` cohort/denominator/proprietary rules. |
| **`L3 / L3+`** | Authorized | Strict `11`-infant LOPO evaluation, branch-neutral sync, dual references (`1 Hz` & `Trig -10 s`), Holm, symmetry & Stage 5 RBM audits. |
| **`L4`** | Authorized | Zero-touch physical hardware transfer (`gleichauf2024`, 20 scenarios) + Stage 5 multiplicative RF-phase burst transfer & triage limits. |
| **`L5`** | **BLOCKED** | Prospective clinical utility, autonomous apnea alarming, or wired-monitor replacement (`24.02 bpm` 80% conformal gap; retrospective burst bracketing). |

---

## Repository Map

```text
medical_radar/
├── README.md                          # Executive overview & reproduction quickstart
├── REVIEWER_GUIDE.md                  # Chapter/Equation -> Exact File::Symbol(Lines) examiner map
├── verify_submission.py               # 1-command SHA-256 (113 + 18) + pytest (60/60) + metrics verifier
├── requirements-thesis.txt            # Python 3.10+ dependencies for thesis/ and tests/
├── examples/filtersafe_tour.py        # Self-contained ~220-LOC runnable walkthrough
├── notebooks/supervisor_code_tour.ipynb # Pre-executed GitHub-renderable tour with inline plots
├── manuscript/                        # 119-page twoside LaTeX monograph (scrreprt, Tectonic, 8 chapters)
├── thesis/                            # Frozen Stages 0-4 + Stage 5v2 RBM & annotation modules
│   ├── outputs/stage3_uncertainty/frozen_stage4_models.npz  # Tracked frozen Gate G4 weights (262 KB)
│   └── outputs/stage5_rbm/frozen_stage5_rbm_models.npz      # Tracked frozen Stage 5v2 weights (34 KB)
├── tests/                             # 60/60 automated causality, invariance, BPTT, RBM & contract tests
├── paper_workspace/                   # Locked Python 3.9.6 v1 baseline engine & 33 SHA-256 caches
├── paper_orchestra_bundle/            # Raw audited JSON metrics (metrics_stage1..5*.json), BibTeX & figures
├── audit/                             # SHA-256 manifests (113 + 18 + 24 + 24) & clean-room verification logs
├── beltrao_data/                      # Tracked test fixtures (Sessions 7.3 & 2.3), annotations.pdf & MATLAB helpers
├── external_data/gleichauf2024/       # Figshare 24.2 GHz phantom manifests (49/49 extracted SHA-256s)
├── docs/defense_mastery_guide.md      # Oral defense (Kolloquium) & whiteboard derivation guide
└── docs/baseline_archive/             # Archived student baseline project logs (AUDIT_PLAN, Engineering Log)
```

---

## Manuscript Compilation & External Datasets

- **Compile PDF (`119` pages, `0` errors, `0` Underfull, `0` Overfull `>5 pt`):**
  ```bash
  tectonic -X compile -C --keep-logs --outdir manuscript/build manuscript/main_thesis.tex
  ```
- **Legacy `v1` Baseline Verification (`Python 3.9.6`):**
  ```bash
  /usr/bin/python3 -m paper_workspace.src.test_pipeline   # 19/19 checks require full beltrao_data/ (first 12 checks run on tracked Session 7.3)
  ```
- **Re-running Full 28-Session / 20-Scenario `thesis/exp*.py` Sweeps (Optional):**
  - Clinical NICU corpus (`33` sessions, `beltrao_data/`): referenced in Beltrao et al. (*Scientific Reports* 12, 5150, 2022, DOI [`10.1038/s41598-022-08836-3`](https://doi.org/10.1038/s41598-022-08836-3)), verified locally against `audit/postfix_manifest.sha256` (`154/154` baseline subset) and `paper_workspace/metadata/cohort_ledger.csv`.
  - External 24.2 GHz neonatal thorax simulator (`3.58 GiB` extracted subset, `49` files, 20 scenarios): Gleichauf et al. (*Scientific Data* 11, 110, 2024, DOI [`10.1038/s41597-024-02946-5`](https://doi.org/10.1038/s41597-024-02946-5); Figshare collection [`10.6084/m9.figshare.c.6809370.v1`](https://doi.org/10.6084/m9.figshare.c.6809370.v1)), verified locally against [`external_data/gleichauf2024/extracted_manifest.json`](external_data/gleichauf2024/extracted_manifest.json).
  - Precomputed master metric JSONs are tracked in git under [`paper_orchestra_bundle/raw_materials/`](paper_orchestra_bundle/raw_materials/), and `beltrao_data/` test fixtures (Sessions `7.3` & `2.3`) + [`frozen_stage4_models.npz`](thesis/outputs/stage3_uncertainty/frozen_stage4_models.npz) + [`frozen_stage5_rbm_models.npz`](thesis/outputs/stage5_rbm/frozen_stage5_rbm_models.npz) are bundled so `verify_submission.py` (`113/113` + `18/18` manifests, `56/60` portable pytest tests; `60/60` with full raw corpora) and `examples/filtersafe_tour.py` pass cleanly out-of-the-box on any fresh clone.
