# Stage 7 (`EXP-7`) Hybrid 3-Class AI-Physics RBM, Switching HMM (`M12c`), Stabilized Mondrian Conformal & Shadow-Mode Online ACI Report

- **Schema:** `stage7-hybrid-aci-v2`
- **Git Head:** `847127c` | Python `3.10.19`
- **Total Runtime:** `167.9 s`
- **Exact Parameter Counts:** `M11d CausalThreeClassTCN=2,611` | `M12c HybridTCNSwitchingHMM=32`

## 1. Benchmark 7A: 3-Class Causal TCN (`M11d`) & Post-Hoc Pause Risk Control (`K=11`, `S=28`)

| Detector | `RBM vs Quiet` Pool (Pat-Mean) | `RBM vs Pause>5s` Pool (Pat-Mean) | `BedsideCare` AUROC | `RR@80% Pool` | `RR@80% Sess` | `RR@80% Pat-Mean` | `RR@80% Pat-UCB` | Safe (`<=1.15x`) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `r_P_x_r_hf_product` | 0.7553 (0.7588) | 0.8383 (0.8650) | 0.5987 | -- | -- | -- | -- | -- |
| `Decoupled_PauseSafe_R2e_DopplerTriage` | 0.6653 (0.6606) | 0.7125 (0.6618) | 0.5561 | 1.0453 | 0.9600 | 1.0783 | 2.1734 | YES |
| `M11a_LogReg_L2_LOPO` | 0.8120 (0.8347) | 0.8908 (0.9037) | 0.5862 | 1.5008 | 1.3092 | 1.7510 | 3.3166 | NO |
| `M11b_HistGBT_LOPO` | 0.8094 (0.8409) | 0.8821 (0.8992) | 0.5156 | 1.4291 | 1.2712 | 1.7137 | 3.5488 | NO |
| `M11c_CausalSeq_TCN_RBM` | 0.8253 (0.8364) | 0.8907 (0.9101) | 0.5671 | 1.5008 | 1.2759 | 1.6613 | 2.4473 | NO |
| `M11c_ApneaSafe_TCN_RBM` | 0.7757 (0.7778) | 0.8294 (0.8101) | 0.5674 | 1.1675 | 1.2431 | 1.5420 | 2.4473 | NO |
| `Decoupled_U6b_ApneaSafe_TCN` | 0.6371 (0.6439) | 0.6698 (0.6412) | 0.5242 | 1.0623 | 1.0731 | 1.2648 | 2.3687 | YES |
| `M11d_3ClassTCN_pRBM` | 0.8012 (0.8224) | 0.8959 (0.8714) | 0.5573 | 1.1585 | 1.1475 | 1.6053 | 2.4473 | NO |
| `M11d_3ClassTCN_LogOdds` | 0.7959 (0.8132) | 0.8759 (0.8661) | 0.5431 | 1.2545 | 1.2016 | 1.6602 | 1.9478 | NO |
| `M11d_3ClassTCN_PauseRC_Raw` | 0.7073 (0.7588) | 0.8266 (0.8170) | 0.6162 | 0.6147 | 1.1122 | 1.6167 | 2.1439 | YES |
| `M11d_3ClassTCN_PauseRC_CDF` | 0.7026 (0.7588) | 0.7629 (0.8170) | 0.6238 | 1.3016 | 1.1122 | 1.6167 | 2.1439 | NO |
| `M11d_3ClassTCN_PauseRC_PatUCB_Raw` | 0.6878 (0.7456) | 0.8236 (0.8008) | 0.5962 | 0.4729 | 1.0990 | 1.4749 | 2.1439 | YES |
| `M11d_3ClassTCN_PauseRC_PatUCB_CDF` | 0.6906 (0.7456) | 0.7573 (0.8008) | 0.6170 | 1.0795 | 1.0990 | 1.4749 | 2.1439 | YES |
| `M11d_3ClassTCN_PreRegRC` | 0.7888 (0.8173) | 0.8871 (0.8660) | 0.5920 | 1.0709 | 1.0517 | 1.6120 | 2.5510 | YES |
| `Decoupled_U6b_M11d_PauseRC_CDF` | 0.6919 (0.7144) | 0.7500 (0.7505) | 0.5811 | 1.1319 | 1.1298 | 1.6556 | 1.9863 | YES |
| `Decoupled_U6b_M11d_PreRegRC` | 0.7211 (0.7319) | 0.7588 (0.7421) | 0.5886 | 1.1319 | 1.0904 | 1.5020 | 2.0789 | YES |
| `M12b_SwitchingHMM_SemiSup_pRBM` | 0.7602 (0.7848) | 0.7773 (0.8132) | 0.5107 | 1.5375 | 1.2431 | 1.7034 | 2.8963 | NO |
| `M12c_HybridTCN_Gated_pRBM` | 0.7753 (0.7942) | 0.7819 (0.8249) | 0.5697 | 1.6958 | 1.2571 | 1.8007 | 2.6781 | NO |
| `M12c_HybridTCN_Ungated_pRBM` | 0.7753 (0.7936) | 0.7799 (0.8251) | 0.5713 | 1.7071 | 1.2524 | 1.7901 | 2.5727 | NO |

### 1b. Nested Inner-OOF Calibrated `(beta, gamma)` Per Outer Fold

- **Standard PauseRC (`target_rr=1.08`):** `{'patient_02': {'beta': 12.0, 'gamma': 1.5, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': False, 'cal_auroc': 0.6303487124289778, 'cal_rr80_pool': 1.5920692178666027, 'cal_rr80_sess': 1.0007638107718781, 'cal_rr80_pat_mean': 2.78083399823144, 'cal_rr80_pat_ucb': 1.492063492063492}, 'patient_03': {'beta': 0.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': False, 'cal_auroc': 0.8283450257022456, 'cal_rr80_pool': 1.9054598609355249, 'cal_rr80_sess': 1.4204664766761659, 'cal_rr80_pat_mean': 1.559904603189167, 'cal_rr80_pat_ucb': 2.3448589626933574}, 'patient_04': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.8004300728753018, 'cal_rr80_pool': 0.8966476357780706, 'cal_rr80_sess': 0.9115296304646914, 'cal_rr80_pat_mean': 0.9163305589780931, 'cal_rr80_pat_ucb': 1.4688508314718292}, 'patient_05': {'beta': 1.0, 'gamma': 1.5, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.8006624371553323, 'cal_rr80_pool': 0.9801496794153449, 'cal_rr80_sess': 1.010017754105637, 'cal_rr80_pat_mean': 1.1849439470800027, 'cal_rr80_pat_ucb': 2.0901408450704224}, 'patient_06': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.7672593261466639, 'cal_rr80_pool': 0.7577915472116896, 'cal_rr80_sess': 0.9092833092833092, 'cal_rr80_pat_mean': 1.3304706335680478, 'cal_rr80_pat_ucb': 1.5904109589041096}, 'patient_07': {'beta': 0.5, 'gamma': 1.5, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.8190981794190904, 'cal_rr80_pool': 1.0645696558689848, 'cal_rr80_sess': 1.0773658494149716, 'cal_rr80_pat_mean': 1.507088630872219, 'cal_rr80_pat_ucb': 2.045238095238095}, 'patient_08': {'beta': 3.5, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.7516213375303042, 'cal_rr80_pool': 0.8542163557356159, 'cal_rr80_sess': 1.073473546069899, 'cal_rr80_pat_mean': 1.1191098697574906, 'cal_rr80_pat_ucb': 1.4381756756756758}, 'patient_09': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.7693225902314894, 'cal_rr80_pool': 1.0323268738838076, 'cal_rr80_sess': 1.0786255997523602, 'cal_rr80_pat_mean': 1.5056516035102103, 'cal_rr80_pat_ucb': 2.5510496671786993}, 'patient_10': {'beta': 1.0, 'gamma': 1.5, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.8109115018860554, 'cal_rr80_pool': 1.0506745667243171, 'cal_rr80_sess': 0.9505041197169816, 'cal_rr80_pat_mean': 1.0558360346503681, 'cal_rr80_pat_ucb': 1.6302631578947369}, 'patient_11': {'beta': 8.0, 'gamma': 0.5, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.6565105017073318, 'cal_rr80_pool': 1.0726578634457726, 'cal_rr80_sess': 0.8868539643261257, 'cal_rr80_pat_mean': 1.2966377117385575, 'cal_rr80_pat_ucb': 1.492063492063492}, 'patient_12': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': False, 'feasible': True, 'cal_auroc': 0.7877339241692554, 'cal_rr80_pool': 0.8703088402793889, 'cal_rr80_sess': 0.9975808266955232, 'cal_rr80_pat_mean': 1.3330064875734715, 'cal_rr80_pat_ucb': 2.045238095238095}}`
- **Patient-UCB CRC (`target_rr=1.08`, `alpha_ucb=0.20`):** `{'patient_02': {'beta': 12.0, 'gamma': 1.5, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': False, 'cal_auroc': 0.6303487124289778, 'cal_rr80_pool': 1.5920692178666027, 'cal_rr80_sess': 1.0007638107718781, 'cal_rr80_pat_mean': 2.78083399823144, 'cal_rr80_pat_ucb': 1.492063492063492}, 'patient_03': {'beta': 0.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': False, 'cal_auroc': 0.8283450257022456, 'cal_rr80_pool': 1.9054598609355249, 'cal_rr80_sess': 1.4204664766761659, 'cal_rr80_pat_mean': 1.559904603189167, 'cal_rr80_pat_ucb': 2.3448589626933574}, 'patient_04': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.8004300728753018, 'cal_rr80_pool': 0.8966476357780706, 'cal_rr80_sess': 0.9115296304646914, 'cal_rr80_pat_mean': 0.9163305589780931, 'cal_rr80_pat_ucb': 1.4688508314718292}, 'patient_05': {'beta': 1.0, 'gamma': 1.5, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.8006624371553323, 'cal_rr80_pool': 0.9801496794153449, 'cal_rr80_sess': 1.010017754105637, 'cal_rr80_pat_mean': 1.1849439470800027, 'cal_rr80_pat_ucb': 2.0901408450704224}, 'patient_06': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.7672593261466639, 'cal_rr80_pool': 0.7577915472116896, 'cal_rr80_sess': 0.9092833092833092, 'cal_rr80_pat_mean': 1.3304706335680478, 'cal_rr80_pat_ucb': 1.5904109589041096}, 'patient_07': {'beta': 0.5, 'gamma': 1.5, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.8190981794190904, 'cal_rr80_pool': 1.0645696558689848, 'cal_rr80_sess': 1.0773658494149716, 'cal_rr80_pat_mean': 1.507088630872219, 'cal_rr80_pat_ucb': 2.045238095238095}, 'patient_08': {'beta': 3.5, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.7516213375303042, 'cal_rr80_pool': 0.8542163557356159, 'cal_rr80_sess': 1.073473546069899, 'cal_rr80_pat_mean': 1.1191098697574906, 'cal_rr80_pat_ucb': 1.4381756756756758}, 'patient_09': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.7693225902314894, 'cal_rr80_pool': 1.0323268738838076, 'cal_rr80_sess': 1.0786255997523602, 'cal_rr80_pat_mean': 1.5056516035102103, 'cal_rr80_pat_ucb': 2.5510496671786993}, 'patient_10': {'beta': 5.0, 'gamma': 0.5, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.6687434742931683, 'cal_rr80_pool': 0.5031284544469129, 'cal_rr80_sess': 0.8650278690490782, 'cal_rr80_pat_mean': 0.9394226376689127, 'cal_rr80_pat_ucb': 1.122875816993464}, 'patient_11': {'beta': 8.0, 'gamma': 0.5, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.6565105017073318, 'cal_rr80_pool': 1.0726578634457726, 'cal_rr80_sess': 0.8868539643261257, 'cal_rr80_pat_mean': 1.2966377117385575, 'cal_rr80_pat_ucb': 1.492063492063492}, 'patient_12': {'beta': 2.0, 'gamma': 3.0, 'target_rr': 1.08, 'use_patient_ucb': True, 'feasible': True, 'cal_auroc': 0.7877339241692554, 'cal_rr80_pool': 0.8703088402793889, 'cal_rr80_sess': 0.9975808266955232, 'cal_rr80_pat_mean': 1.3330064875734715, 'cal_rr80_pat_ucb': 2.045238095238095}}`
- **Pre-Registered Fixed RC (uniform across all folds):** `beta=1.0`, `gamma=1.5` — eliminates inter-fold score-scale misalignment so pooled `RR@80%` is fully honest.
- **F1 Disclosure:** Fold-varying `(beta_k, gamma_k)` calibration produces fold-specific score scales. The ECDF-aligned variant (`PauseRC_CDF`) and the pre-registered fixed variant (`PreRegRC`) are reported side-by-side to make the pooled-vs-within-session safety distinction explicit.

### 1c. `M11d` 3-Class Causal TCN Stratum Posteriors

| Clinical Stratum | `N` | `mean P(Clean)` | `mean P(Active-RBM)` | `mean P(Quiet-Pause)` |
|---|---:|---:|---:|---:|
| `Clean_MinMove_Valid` | 3,551 | 0.5178 | 0.1760 | 0.3062 |
| `Quiet_Pause_gt5s_Valid` | 1,136 | 0.3447 | 0.1397 | 0.5156 |
| `Heavy_RBM_Valid` | 2,205 | 0.3788 | 0.2446 | 0.3766 |
| `Saturated_RBM` | 13,693 | 0.3329 | 0.4420 | 0.2251 |
| `Annotated_Infant_Move` | 5,752 | 0.2495 | 0.5789 | 0.1717 |
| `Direct_Bedside_Intervention` | 495 | 0.3903 | 0.3768 | 0.2329 |

## 2. Benchmark 7B & 7C: Hybrid Switching HMM (`M12c` Gated vs. Ungated) on NICU LOPO, Bursts & 24.2 GHz Phantoms

| Model | Params | `All 1Hz` | `vs R0 p_Holm` | `All Trig -10s` | `Trig vs R0 p_Holm` | `Heavy-RBM` | `Infant_Move` | `Clinical_Quiet` | `Sat175 RMS` | `Ann27 RMS` | `Clean Phantom` | `D16s,-10dB` | `D16s,-20dB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M3_Fixed_HPSS_NLS` | 0 | 7.8173 | -- | 8.7268 | -- | 8.2691 | 8.7053 | 7.7056 | 7.8271 | 10.3639 | 0.0289 | 1.3607 | 2.0208 |
| `M3b_Fixed_HPSS_FS8` | 8 | 6.8486 | 0.0068 | 8.0634 | 0.0068 | 7.3910 | 7.7904 | 6.7138 | 6.6888 | 9.1428 | 0.0200 | 0.8170 | 1.5557 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | 14 | 6.3576 | 0.0068 | 7.9916 | 0.0928 | 6.8998 | 7.8339 | 6.2353 | 5.9480 | 7.5593 | 0.1891 | 1.0231 | 1.5013 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | 14 | 6.7348 | 0.0068 | 8.0442 | 0.0068 | 7.0054 | 7.8853 | 6.4394 | 6.5838 | 8.7760 | 0.0275 | 0.3353 | 0.1439 |
| `M12a_SwitchingHMM_Unsup` | 30 | 6.6760 | 0.0244 | 8.1683 | 0.2148 | 7.1612 | 8.0416 | 6.5554 | 6.0884 | 7.4743 | 0.0267 | 0.7089 | 0.2545 |
| `M12b_SwitchingHMM_SemiSup` | 30 | 6.6564 | 0.0068 | 8.2093 | 0.2148 | 7.1646 | 7.9255 | 6.5445 | 6.3834 | 8.3520 | 0.0285 | 0.6403 | 0.1718 |
| `M12c_HybridTCN_Gated` | 32 | 6.6523 | 0.0068 | 8.2404 | 0.2148 | 7.1476 | 7.5414 | 6.5920 | 6.3858 | 8.2873 | 0.0276 | 0.7345 | 0.2751 |
| `M12c_HybridTCN_Ungated` | 32 | 6.6595 | 0.0068 | 8.2428 | 0.2148 | 7.1497 | 7.5593 | 6.5954 | 6.3838 | 8.2862 | 0.0250 | 0.7318 | 0.3050 |

- **Clean-Phantom Physics Dead-Zone Gate (`M12c_HybridTCN_Gated`):** max `g_t` across all 14 clean scenarios = `0.000e+00` (exact zero clean-phantom neural perturbation); min `P(Clean)` = `0.9871`.
- **Honest Parsimony Disclosure (`M12c_HybridTCN_Gated` vs. `M12b_SwitchingHMM_SemiSup`):** Rate-tracking differences are statistically null (`All 1Hz`: `delta_sess=-0.0041 bpm`, `p_pat=0.8311`, `p_Holm=1.0000`; `Infant_Movement`: `delta_sess=-0.3842 bpm`, `wins=6/11`, `p_pat=0.1475`, `p_Holm=0.1660`).

### 2b. `M12c_HybridTCN_Gated` 3-State Regime Posteriors

| Clinical Stratum | `N` | `mean P(Clean)` | `mean P(Active-RBM)` | `mean P(Quiet-Pause)` |
|---|---:|---:|---:|---:|
| `Clean_MinMove_Valid` | 3,551 | 0.5903 | 0.1289 | 0.2808 |
| `Quiet_Pause_gt5s_Valid` | 1,136 | 0.4604 | 0.2117 | 0.3279 |
| `Heavy_RBM_Valid` | 2,205 | 0.3976 | 0.2572 | 0.3452 |
| `Saturated_RBM` | 13,693 | 0.2939 | 0.4549 | 0.2512 |
| `Annotated_Infant_Move` | 5,752 | 0.2048 | 0.6426 | 0.1526 |
| `Direct_Bedside_Intervention` | 495 | 0.3512 | 0.3515 | 0.2973 |

## 3. Benchmark 7D-1: 4-Family Stabilized Nonconformity Mondrian Conformal (`80% C5_prod`, Primary Physics Gate)

| Model | Score Family | `Mondrian` Overall Cov (Pat-Mean) | `Mondrian` Clean Cov (Pool W / Clip W) | `Mondrian` RBM Cov (Pool W / Clip W) | `Unstrat C5_unsplit` Macro W |
|---|---|---:|---:|---:|---:|
| `M3b_Fixed_HPSS_FS8` | `raw_sd` | 98.1% (97.7%) | 99.0% (40.66 / 38.68) | 95.5% (48.94 / 44.14) | 24.02 |
| `M3b_Fixed_HPSS_FS8` | `constant_scale_c4` | 97.9% (97.2%) | 98.6% (37.48 / 37.15) | 96.0% (39.42 / 39.03) | 25.57 |
| `M3b_Fixed_HPSS_FS8` | `additive_adaptive` | 98.0% (97.1%) | 98.7% (37.61 / 37.29) | 96.0% (39.52 / 39.11) | 24.22 |
| `M3b_Fixed_HPSS_FS8` | `winsorized_sd` | 98.1% (97.7%) | 99.0% (40.16 / 38.67) | 95.5% (47.47 / 44.13) | 23.54 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | `raw_sd` | 98.2% (96.5%) | 98.9% (42.20 / 40.35) | 96.2% (42.16 / 41.60) | 27.49 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | `constant_scale_c4` | 98.0% (97.2%) | 98.3% (33.16 / 33.02) | 97.2% (40.66 / 40.45) | 25.17 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | `additive_adaptive` | 98.1% (96.6%) | 98.7% (34.50 / 34.37) | 96.1% (38.12 / 38.00) | 25.13 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | `winsorized_sd` | 97.8% (97.1%) | 98.1% (32.74 / 32.65) | 97.2% (40.65 / 40.44) | 24.33 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | `raw_sd` | 98.9% (97.6%) | 99.7% (64.21 / 49.72) | 96.6% (104.12 / 56.38) | 44.41 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | `constant_scale_c4` | 97.9% (96.9%) | 98.5% (37.51 / 37.19) | 96.1% (36.94 / 36.69) | 26.24 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | `additive_adaptive` | 98.1% (96.6%) | 98.6% (38.66 / 38.30) | 96.3% (41.13 / 40.75) | 27.22 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | `winsorized_sd` | 98.9% (97.6%) | 99.7% (56.60 / 49.71) | 96.6% (56.46 / 52.56) | 30.96 |
| `M12b_SwitchingHMM_SemiSup` | `raw_sd` | 98.2% (97.9%) | 98.9% (51.52 / 42.51) | 96.1% (96.80 / 54.12) | 36.10 |
| `M12b_SwitchingHMM_SemiSup` | `constant_scale_c4` | 98.1% (97.6%) | 98.5% (37.69 / 37.37) | 96.7% (39.62 / 39.40) | 25.86 |
| `M12b_SwitchingHMM_SemiSup` | `additive_adaptive` | 98.1% (97.6%) | 98.7% (39.17 / 38.78) | 96.3% (42.82 / 42.58) | 25.82 |
| `M12b_SwitchingHMM_SemiSup` | `winsorized_sd` | 98.2% (97.9%) | 98.9% (42.98 / 41.24) | 96.2% (44.36 / 43.94) | 27.46 |
| `M12c_HybridTCN_Gated` | `raw_sd` | 96.3% (96.4%) | 96.7% (39.25 / 34.20) | 95.2% (100.08 / 53.41) | 34.00 |
| `M12c_HybridTCN_Gated` | `constant_scale_c4` | 98.0% (97.8%) | 98.5% (37.35 / 37.03) | 96.6% (40.72 / 40.47) | 25.24 |
| `M12c_HybridTCN_Gated` | `additive_adaptive` | 98.1% (97.7%) | 98.7% (38.88 / 38.06) | 96.4% (50.86 / 45.78) | 25.64 |
| `M12c_HybridTCN_Gated` | `winsorized_sd` | 96.5% (96.5%) | 96.7% (32.75 / 32.36) | 95.8% (43.88 / 43.56) | 25.85 |

## 4. Benchmark 7D-2: Shadow-Mode Online Regime-Split Mondrian ACI (`gamma=0.02`, `stabilized_2p5_0p5`, Primary Physics Gate)

> **Epistemic Scope Notice:** Online ACI requires sequential observation of reference labels $y_t$ (wired monitor in shadow-mode validation) and is **not** deployable as an autonomous standalone contactless alarm (`L5` remains BLOCKED).

| Model | Delay | Strategy | Overall Cov (Pat-Min) | Clean Cov | RBM Cov | `|Clean - RBM|` Gap | Clipped Width (Clean / RBM) | Pin Lo / Hi |
|---|---|---|---|---:|---:|---:|---:|---:|
| `M3b_Fixed_HPSS_FS8` | `delay_2s` | `unstratified_aci` | 81.6% (66.7%) | 83.9% | 74.8% | 9.05 pp | 16.23 (15.31 / 18.94) | 0.7% / 6.9% |
| `M3b_Fixed_HPSS_FS8` | `delay_2s` | `mondrian_aci` | 81.7% (69.0%) | 81.6% | 82.1% | 0.48 pp | 16.58 (14.83 / 21.74) | 0.5% / 5.7% |
| `M3b_Fixed_HPSS_FS8` | `delay_10s` | `unstratified_aci` | 80.6% (66.7%) | 83.2% | 73.2% | 10.01 pp | 17.14 (16.22 / 19.84) | 1.5% / 6.4% |
| `M3b_Fixed_HPSS_FS8` | `delay_10s` | `mondrian_aci` | 81.1% (66.7%) | 81.1% | 81.0% | 0.08 pp | 17.13 (15.41 / 22.20) | 1.2% / 5.3% |
| `M3b_Fixed_HPSS_FS8` | `delay_30s` | `unstratified_aci` | 80.2% (66.7%) | 83.0% | 72.1% | 10.88 pp | 17.47 (16.72 / 19.68) | 1.8% / 6.3% |
| `M3b_Fixed_HPSS_FS8` | `delay_30s` | `mondrian_aci` | 80.5% (66.7%) | 80.4% | 80.7% | 0.29 pp | 17.38 (15.58 / 22.68) | 2.0% / 5.1% |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | `delay_2s` | `unstratified_aci` | 82.0% (69.0%) | 82.8% | 79.6% | 3.20 pp | 15.52 (14.17 / 19.47) | 0.9% / 7.7% |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | `delay_2s` | `mondrian_aci` | 82.1% (69.0%) | 82.1% | 81.9% | 0.20 pp | 15.88 (14.10 / 21.11) | 0.6% / 7.0% |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | `delay_2s` | `unstratified_aci` | 81.6% (59.5%) | 82.0% | 80.3% | 1.70 pp | 16.24 (14.49 / 21.41) | 0.5% / 5.8% |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | `delay_2s` | `mondrian_aci` | 81.9% (66.7%) | 81.6% | 82.8% | 1.22 pp | 16.91 (14.67 / 23.51) | 0.4% / 5.3% |
| `M12b_SwitchingHMM_SemiSup` | `delay_2s` | `unstratified_aci` | 81.5% (64.3%) | 81.8% | 80.4% | 1.40 pp | 16.61 (14.53 / 22.75) | 0.7% / 6.3% |
| `M12b_SwitchingHMM_SemiSup` | `delay_2s` | `mondrian_aci` | 81.4% (66.7%) | 81.4% | 81.3% | 0.09 pp | 17.07 (14.65 / 24.19) | 0.8% / 5.4% |
| `M12c_HybridTCN_Gated` | `delay_2s` | `unstratified_aci` | 81.4% (69.0%) | 81.8% | 80.3% | 1.52 pp | 16.70 (14.50 / 23.17) | 0.6% / 6.3% |
| `M12c_HybridTCN_Gated` | `delay_2s` | `mondrian_aci` | 81.4% (71.4%) | 81.4% | 81.1% | 0.31 pp | 17.13 (14.74 / 24.17) | 0.8% / 5.6% |
| `M12c_HybridTCN_Gated` | `delay_10s` | `unstratified_aci` | 80.8% (69.0%) | 81.2% | 79.3% | 1.95 pp | 17.51 (15.29 / 24.07) | 1.0% / 5.8% |
| `M12c_HybridTCN_Gated` | `delay_10s` | `mondrian_aci` | 80.5% (69.0%) | 80.7% | 80.0% | 0.75 pp | 17.99 (15.48 / 25.39) | 1.4% / 4.8% |
| `M12c_HybridTCN_Gated` | `delay_30s` | `unstratified_aci` | 80.0% (69.0%) | 81.0% | 77.0% | 4.03 pp | 17.93 (15.69 / 24.53) | 1.7% / 5.7% |
| `M12c_HybridTCN_Gated` | `delay_30s` | `mondrian_aci` | 79.9% (69.0%) | 80.3% | 78.6% | 1.67 pp | 18.06 (15.63 / 25.21) | 2.5% / 4.6% |
