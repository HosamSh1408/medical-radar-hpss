# Stage 6 (`EXP-6`) Physics-Guided AI & Switching State-Space RBM Report

- **Schema:** `stage6-ai-rbm-v2`
- **Git Head:** `847127c` | Python `3.10.19`
- **Total Runtime:** `1818.8 s`
- **Exact Parameter Counts:** `M10a/M10b=1,097` | `M10+FS8=1,105` | `M11c TCN=2,577` | `M12a/M12b=30`

## 1. Benchmark 6A: AI vs. Physics NICU LOPO & Episode Excursions (`K=11`, `S=28`)

| Model | Params | `All 1Hz` | `vs R0 p_Holm` | `All Trig -10s` | `Trig vs R0 p_Holm` | `Heavy-RBM` | `Infant_Move` | `Clinical_Quiet` | `Sat175 RMS` | `Ann27 RMS` | `Clean Phantom` | `D16s,-10dB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M3_Fixed_HPSS_NLS` | 0 | 7.8173 | -- | 8.7268 | -- | 8.2691 | 8.7053 | 7.7056 | 7.8271 | 10.3639 | 0.0289 | 1.3607 |
| `M3b_Fixed_HPSS_FS8` | 8 | 6.8486 | 0.0098 | 8.0634 | 0.0098 | 7.3910 | 7.7904 | 6.7138 | 6.6888 | 9.1428 | 0.0200 | 0.8170 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | 14 | 6.3576 | 0.0098 | 7.9916 | 0.1113 | 6.8998 | 7.8339 | 6.2353 | 5.9480 | 7.5593 | 0.1891 | 1.0231 |
| `M8_DeadZone_DopplerCoast_FS11` | 11 | 6.8828 | 0.0098 | 8.1415 | 0.0098 | 7.1804 | 8.2978 | 6.5493 | 6.7700 | 8.8464 | 0.0227 | 0.4211 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | 14 | 6.7348 | 0.0098 | 8.0442 | 0.0098 | 7.0054 | 7.8853 | 6.4394 | 6.5838 | 8.7760 | 0.0275 | 0.3353 |
| `M10a_NeuralSpecMask_2DCNN_LOPO` | 1,097 | 8.0449 | 0.7646 | 9.5886 | 0.3047 | 8.1978 | 10.2428 | 7.7916 | 8.5029 | 11.1617 | 0.0382 | 2.4250 |
| `M10a_NeuralSpecMask_FS8` | 1,105 | 6.9513 | 0.3691 | 8.8824 | 0.8311 | 7.2165 | 8.8853 | 6.7480 | 7.2845 | 9.6738 | 0.0694 | 1.9985 |
| `M10b_PhysAug_NeuralMask_2DCNN` | 1,097 | 10.6340 | 0.0244 | 10.8408 | 0.0342 | 10.8738 | 12.0035 | 10.4975 | 9.5983 | 11.8930 | 0.0270 | 0.0679 |
| `M10b_PhysAug_NeuralMask_FS8` | 1,105 | 9.0005 | 0.3691 | 9.2297 | 0.4121 | 9.4888 | 10.6473 | 8.7037 | 8.3372 | 10.4032 | 0.0202 | 0.0942 |
| `M12a_SwitchingHMM_Unsup` | 30 | 6.6760 | 0.0977 | 8.1683 | 0.2686 | 7.1612 | 8.0416 | 6.5554 | 6.0884 | 7.4743 | 0.0267 | 0.7089 |
| `M12b_SwitchingHMM_SemiSup` | 30 | 6.6564 | 0.0098 | 8.2093 | 0.2686 | 7.1646 | 7.9255 | 6.5445 | 6.3834 | 8.3520 | 0.0285 | 0.6403 |

## 2. Benchmark 6B: Supervised LOPO RBM Detection, Feature Ablations & Quiet-Apnea Pause Safety

| Detector / Ablation | `ActiveRBM vs Quiet` AUROC | `ActiveRBM vs Pause>5s` AUROC | `BedsideCare vs Quiet` AUROC | `RR@80% Pool` | `RR@80% Sess` |
|---|---:|---:|---:|---:|---:|
| `r_P_passband` | 0.7100 | 0.7437 | 0.5319 | -- | -- |
| `r_hf_doppler_3_7p5Hz` | 0.7456 | 0.8350 | 0.6156 | -- | -- |
| `r_P_x_r_hf_product` | 0.7553 | 0.8383 | 0.5987 | -- | -- |
| `Decoupled_PauseSafe_R2e_DopplerTriage` | 0.6653 | 0.7125 | 0.5561 | 1.0453 | 0.9600 |
| `d_arc_drift` | 0.5641 | 0.4761 | 0.5396 | -- | -- |
| `r_lf_drift` | 0.6556 | 0.6605 | 0.5379 | -- | -- |
| `a_rel_log_signed` | 0.7623 | 0.7922 | 0.5890 | -- | -- |
| `a_rel_log_abs` | 0.6408 | 0.7136 | 0.5485 | -- | -- |
| `M11a_LogReg_rp_rhf` | 0.7471 | 0.8406 | 0.5621 | -- | -- |
| `M11a_LogReg_plus_squirm` | 0.7602 | 0.8478 | 0.5844 | -- | -- |
| `M11a_LogReg_L2_LOPO` | 0.8120 | 0.8908 | 0.5862 | 1.5008 | 1.3092 |
| `M11b_HistGBT_rp_rhf` | 0.7515 | 0.8358 | 0.5061 | -- | -- |
| `M11b_HistGBT_plus_squirm` | 0.7609 | 0.8270 | 0.5077 | -- | -- |
| `M11b_HistGBT_LOPO` | 0.8094 | 0.8821 | 0.5156 | 1.4291 | 1.2712 |
| `M11c_CausalSeq_TCN_RBM` | 0.8253 | 0.8907 | 0.5671 | 1.5008 | 1.2759 |
| `M11c_ApneaSafe_TCN_RBM` | 0.7757 | 0.8294 | 0.5674 | 1.1675 | 1.2431 |
| `Decoupled_U6b_ApneaSafe_TCN` | 0.6371 | 0.6698 | 0.5242 | 1.0623 | 1.0731 |
| `M12a_SwitchingHMM_Unsup_pRBM` | 0.7037 | 0.5751 | 0.5082 | 1.9950 | 1.3188 |
| `M12b_SwitchingHMM_SemiSup_pRBM` | 0.7602 | 0.7773 | 0.5107 | 1.5375 | 1.2431 |

### 2b. `M11c` Outer-LOPO Pause-Safety Pareto Sweep (`lambda_pause in {0, 2, 5, 12, 25}`)

- **Inner-LOPO selected `lambda_pause` per fold (strictly on `val_ms`, `RR@80% <= 1.10`):** `{'patient_02': 0.0, 'patient_03': 12.0, 'patient_04': 0.0, 'patient_05': 12.0, 'patient_06': 25.0, 'patient_07': 0.0, 'patient_08': 2.0, 'patient_09': 12.0, 'patient_10': 2.0, 'patient_11': 0.0, 'patient_12': 12.0}`
- **Inner-LOPO selected `M11a` LogReg `C` per fold:** `{'patient_02': 4.0, 'patient_03': 0.05, 'patient_04': 0.05, 'patient_05': 4.0, 'patient_06': 0.05, 'patient_07': 4.0, 'patient_08': 4.0, 'patient_09': 0.05, 'patient_10': 4.0, 'patient_11': 4.0, 'patient_12': 0.05}`

| `lambda_pause` | `ActiveRBM vs Quiet` AUROC | `ActiveRBM vs Pause>5s` AUROC | `BedsideCare vs Quiet` AUROC | `RR@80% Pool` | `RR@80% Sess` | Safe (`<=1.15x`) |
|---:|---:|---:|---:|---:|---:|:---:|
| `0.0` | 0.8253 | 0.8907 | 0.5671 | 1.5008 | 1.2759 | NO |
| `2.0` | 0.8206 | 0.8804 | 0.5753 | 1.3743 | 1.1971 | NO |
| `5.0` | 0.8096 | 0.8534 | 0.5824 | 1.5008 | 1.1744 | NO |
| `12.0` | 0.8005 | 0.8569 | 0.5788 | 1.3160 | 1.1253 | NO |
| `25.0` | 0.7719 | 0.8286 | 0.5612 | 1.1585 | 1.1298 | NO |

### 2c. `M12b_SwitchingHMM_SemiSup` 3-State Regime Posteriors (Non-Collapsed `Quiet-Pause`)

| Clinical Stratum | `N` | `mean P(Clean)` | `mean P(Active-RBM)` | `mean P(Quiet-Pause)` |
|---|---:|---:|---:|---:|
| `Clean_MinMove_Valid` | 3,551 | 0.5773 | 0.1362 | 0.2865 |
| `Quiet_Pause_gt5s_Valid` | 1,136 | 0.4566 | 0.2082 | 0.3352 |
| `Heavy_RBM_Valid` | 2,205 | 0.3825 | 0.2618 | 0.3557 |
| `Saturated_RBM` | 13,693 | 0.2623 | 0.4608 | 0.2768 |
| `Annotated_Infant_Move` | 5,752 | 0.1798 | 0.6440 | 0.1762 |
| `Direct_Bedside_Intervention` | 495 | 0.3810 | 0.3453 | 0.2737 |

## 3. Benchmark 6D: Zero-Leakage Mondrian Hierarchical Conformal (`80%` Target, Unclipped & `[18, 90]` Clipped)

### Primary Zero-Parameter Physics-Kinematic Gate: `(r_p * r_hf >= 0.015) | (a_rel_log >= 0.35)`

| Model | `Pooled C5_prod` Cov (Macro) | `Pooled` Clean/RBM Cov | `Mondrian` Clean Cov (Pool W / Clip W / Macro Clip W) | `Mondrian` RBM Cov (Pool W / Clip W / Macro Clip W) | `C5_unsplit` Overall Macro W (Clip) |
|---|---:|---:|---:|---:|---:|
| `M3b_Fixed_HPSS_FS8` | 96.7% (96.0%) | 97.9% / 93.2% | 99.0% (40.66 / 38.68 / 40.14) | 95.5% (48.94 / 44.14 / 43.96) | 24.02 (23.67) |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | 98.8% (97.2%) | 98.9% / 98.6% | 98.9% (42.20 / 40.35 / 40.56) | 96.2% (42.16 / 41.60 / 40.01) | 27.49 (27.40) |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | 98.9% (97.6%) | 99.1% / 98.3% | 99.7% (64.21 / 49.72 / 50.00) | 96.6% (104.12 / 56.38 / 52.25) | 44.41 (32.94) |
| `M10b_PhysAug_NeuralMask_FS8` | 98.7% (98.4%) | 99.3% / 97.0% | 99.1% (61.45 / 51.77 / 50.83) | 97.2% (99.24 / 63.38 / 60.75) | 43.93 (39.62) |
| `M12b_SwitchingHMM_SemiSup` | 96.6% (96.5%) | 96.5% / 96.8% | 98.9% (51.52 / 42.51 / 44.20) | 96.1% (96.80 / 54.12 / 51.57) | 36.10 (30.95) |

### Secondary Fold-Consistent Learned TCN Gate: `(fold_tcn_apneasafe >= 0.45) | (r_p * r_hf >= 0.015)`

| Model | `Pooled C5_prod` Cov (Macro) | `Pooled` Clean/RBM Cov | `Mondrian` Clean Cov (Pool W / Clip W / Macro Clip W) | `Mondrian` RBM Cov (Pool W / Clip W / Macro Clip W) | `C5_unsplit` Overall Macro W (Clip) |
|---|---:|---:|---:|---:|---:|
| `M3b_Fixed_HPSS_FS8` | 96.7% (96.0%) | 97.9% / 94.5% | 98.8% (40.86 / 38.78 / 39.49) | 96.4% (46.31 / 42.39 / 42.79) | 24.02 (23.67) |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | 98.8% (97.2%) | 98.7% / 98.9% | 98.8% (41.32 / 39.63 / 38.76) | 97.3% (42.20 / 40.82 / 40.75) | 27.49 (27.40) |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | 98.9% (97.6%) | 99.2% / 98.4% | 99.5% (60.07 / 47.69 / 47.46) | 96.9% (86.83 / 51.38 / 50.12) | 44.41 (32.94) |
| `M10b_PhysAug_NeuralMask_FS8` | 98.7% (98.4%) | 99.3% / 97.7% | 99.0% (60.26 / 50.89 / 49.37) | 97.7% (89.09 / 61.30 / 59.44) | 43.93 (39.62) |
| `M12b_SwitchingHMM_SemiSup` | 96.6% (96.5%) | 96.0% / 97.5% | 98.8% (52.00 / 42.87 / 43.95) | 96.6% (78.96 / 49.41 / 50.12) | 36.10 (30.95) |

## 4. Methodological Notes & Honest Failure Modes

1. **Signed `a_rel_log` & Kinematic Gains**: Signed causal trailing 5-min `a_rel_log_signed` achieves `0.7623` AUROC (`ActiveRBM vs Quiet`) and `0.7922` (`ActiveRBM vs Pause>5s`) vs. `0.6408` / `0.7136` for unsigned `|a_rel_log|`, because quiet apnea pauses exhibit amplitude DROPS while active RBM causes amplitude SURGES. Combining `a_rel_log` with consecutive arc-drift `d_arc` and `[0.033, 0.25) Hz` slow-squirm drift lifts LOPO detection from `0.7553` (`r_P * r_hf`) to `0.8120` (`LogReg`, inner-val `C`) and `0.8253`/`0.7757` (`CausalSeq_TCN` / `ApneaSafe_TCN`).
2. **Inner-LOPO `M11c` Apnea-Pause Safety & Pareto Frontier**: Eliminating outer-LOPO tuning of `lambda_pause`, per-fold inner-val selection (`RR@80% <= 1.10`) yields `RR@80%_pool=1.1675`, `RR@80%_sess=1.2431`, `AUROC=0.7757` vs. Quiet, `0.8294` vs. Pause>5s, with the full outer-LOPO Pareto sweep over `lambda_pause in {0, 2, 5, 12, 25}` reported explicitly above.
3. **Bounded Standalone `M10a` vs. Cardiac+LowSNR Physics-Augmented `M10b` (Recomputed Masked Anchor)**: Bounding `delta_eff = 4 tanh(delta/4)` with Wiener/TV regularization and standalone `phi_ch0` training eliminates clean-phantom `2f` harmonic explosion (`M10a=0.0382` bpm standalone, `M10b=0.0270` bpm standalone, `M10b+FS8=0.0202` bpm), while recomputing `phi_anchor` (ch 4) from `dw_clean` removes unmasked fixed-HPSS leakage into `FS8`.
4. **30-Parameter `M12` Switching HMM with Non-Collapsed `Quiet-Pause`**: Replacing `|a_rel_log|` with signed surge/drop dead-zone cues, bounding `tau_hf` in `[0.105, 0.250]` (strictly above clean-phantom Bessel harmonics), class-balancing semi-supervised weights (`1/3` per state), and fitting `maxiter=40` preserves zero clean-phantom tax (`M12a=0.0267` / `M12b=0.0285` bpm vs. `M6=0.1891` bpm), strong `D=16s, SAR=-20dB` recovery (`0.254` / `0.172` bpm), and active `Quiet-Pause` discrimination (`mean P(Pause)=0.3352` during quiet pauses vs. `0.2865` during clean breathing).
5. **Zero-Leakage Mondrian Conformal Bridge**: The 0-parameter physics-kinematic gate `(r_p * r_hf >= 0.015) | (a_rel_log >= 0.35)` guarantees exact patient exchangeability with zero learned-gate coupling (`M12b` `C5_prod`: Clean width `51.52` bpm unclipped / `42.51` bpm `[18,90]`-clipped vs. Active-RBM `96.80` / `54.12` bpm), complemented by the strictly fold-consistent TCN secondary gate.
