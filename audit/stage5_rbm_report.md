# Stage 5v2 (`EXP-5`) Random Body Movement Mitigation Report

- **Schema:** `stage5-rbm-v2`
- **Git Head:** `847127c` | Python `3.10.19`
- **Total Runtime:** `982.5 s`

## Benchmark 5A: NMF-Stratified & Clinical-Annotation-Stratified NICU LOPO (`pool30_sync`, K=11, S=28)

| Model | `All 1Hz` Sess | `Heavy-RBM` 1Hz Sess | `Infant_Move` 1Hz Sess | `Care_Interv` 1Hz Sess | `Quiet` 1Hz Sess |
|---|---:|---:|---:|---:|---:|
| `M0_Raw_CSD_NLS` | 8.1719 | 8.7204 | 9.1240 | 5.8595 | 7.9876 |
| `M1_SubWin_VelGate_NLS` | 8.1629 | 8.4659 | 8.6709 | 7.8384 | 8.0070 |
| `M1c_Robust_PhaseVel_Huber_NLS` | 7.9459 | 8.6012 | 8.5401 | 5.2349 | 7.8774 |
| `M2_Beltrao_NMF_NLS` | 8.0736 | 8.8531 | 9.6929 | 4.9800 | 7.7521 |
| `M2b_Beltrao_NMF_FS8` | 7.0785 | 7.9012 | 8.3806 | 3.9756 | 6.7911 |
| `M3_Fixed_HPSS_NLS` | 7.8173 | 8.2691 | 8.7053 | 5.3048 | 7.7056 |
| `M3b_Fixed_HPSS_FS8` | 6.8486 | 7.3910 | 7.7904 | 4.3294 | 6.7138 |
| `M1b_FrameDoppler_HPSS_NLS` | 7.9971 | 8.6525 | 8.6980 | 4.7078 | 7.8548 |
| `M4_Diff_MS_HPSS_NLS` | 7.9519 | 8.5433 | 8.7023 | 5.0372 | 7.8193 |
| `M5_Fixed_HPSS_Coasting_FS9` | 6.3841 | 6.9084 | 7.7940 | 3.6992 | 6.2675 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | 6.3576 | 6.8998 | 7.8339 | 3.6604 | 6.2353 |
| `M7_DualHorizon_Agile_FS8` | 6.7533 | 7.2268 | 7.6647 | 4.3564 | 6.6341 |
| `M8_DeadZone_DopplerCoast_FS11` | 6.8828 | 7.1804 | 8.2978 | 4.5472 | 6.5493 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | 6.7348 | 7.0054 | 7.8853 | 4.4600 | 6.4394 |

## Benchmark 5B: Saturated Bursts (`175` eps) & Annotated Clinical Episodes

| Model | Sat Burst RMS | Sat `>15%` | Sat Rec5s | Ann-All RMS | Ann-Unsat RMS | Clean Phantom RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `M0_Raw_CSD_NLS` | 8.6176 | 14.09% | 7.05s | 11.1157 | 12.4625 | 0.0220 |
| `M1_SubWin_VelGate_NLS` | 8.2038 | 12.41% | 6.56s | 10.9157 | 11.6342 | 0.0220 |
| `M1c_Robust_PhaseVel_Huber_NLS` | 8.2290 | 11.38% | 7.98s | 10.3914 | 11.1558 | 0.0283 |
| `M2_Beltrao_NMF_NLS` | 7.7714 | 9.67% | 8.08s | 10.6547 | 9.3777 | 0.0273 |
| `M2b_Beltrao_NMF_FS8` | 6.6743 | 6.76% | 8.95s | 9.3008 | 8.1834 | 0.1037 |
| `M3_Fixed_HPSS_NLS` | 7.8271 | 10.41% | 7.30s | 10.3639 | 10.0230 | 0.0289 |
| `M3b_Fixed_HPSS_FS8` | 6.6888 | 7.20% | 8.97s | 9.1428 | 8.8672 | 0.0200 |
| `M1b_FrameDoppler_HPSS_NLS` | 7.9838 | 11.14% | 7.99s | 10.9110 | 9.9829 | 0.0300 |
| `M4_Diff_MS_HPSS_NLS` | 7.7140 | 9.63% | 7.84s | 10.2566 | 9.9494 | 0.0293 |
| `M5_Fixed_HPSS_Coasting_FS9` | 6.0140 | 3.67% | 9.92s | 7.6318 | 6.9210 | 0.2041 |
| `M6_Joint_DiffMSHPSS_Coasting_FS14` | 5.9480 | 3.46% | 9.66s | 7.5593 | 6.8552 | 0.1891 |
| `M7_DualHorizon_Agile_FS8` | 6.6831 | 7.32% | 8.51s | 9.0908 | 8.6853 | 0.0316 |
| `M8_DeadZone_DopplerCoast_FS11` | 6.7700 | 7.53% | 9.34s | 8.8464 | 8.1199 | 0.0227 |
| `M9_Unified_FrameDoppler_Agile_DZCoast14` | 6.5838 | 7.30% | 8.87s | 8.7760 | 8.1446 | 0.0275 |
