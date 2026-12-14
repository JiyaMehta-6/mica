# MICA experiment index

Generated from committed `results/latest.json` files. Do not edit by hand;
regenerate with `python -m mica report`.

Generated: 2026-12-14T15:50:08+00:00
Experiments: 72

| Domain | Experiments | Kinds |
|---|---:|---|
| [01-model-architecture](../../01-model-architecture/) | 2 | desktop |
| [02-model-graphs](../../02-model-graphs/) | 3 | desktop |
| [03-quantization](../../03-quantization/) | 4 | desktop |
| [04-model-compression](../../04-model-compression/) | 4 | desktop |
| [05-kernel-optimization](../../05-kernel-optimization/) | 3 | desktop |
| [06-memory-management](../../06-memory-management/) | 3 | desktop |
| [07-inference-runtime](../../07-inference-runtime/) | 2 | desktop, simulated-hardware |
| [08-input-preprocessing](../../08-input-preprocessing/) | 4 | desktop |
| [09-sensor-acquisition](../../09-sensor-acquisition/) | 4 | simulated-hardware |
| [10-streaming-inference](../../10-streaming-inference/) | 5 | desktop, simulated-hardware |
| [11-sensor-fusion](../../11-sensor-fusion/) | 4 | desktop, simulated-hardware |
| [12-latency-profiling](../../12-latency-profiling/) | 4 | desktop |
| [13-power-profiling](../../13-power-profiling/) | 4 | simulated-hardware |
| [14-thermal-characterization](../../14-thermal-characterization/) | 3 | simulated-hardware |
| [15-numerical-correctness](../../15-numerical-correctness/) | 3 | desktop |
| [16-functional-testing](../../16-functional-testing/) | 4 | desktop |
| [17-robustness-testing](../../17-robustness-testing/) | 5 | desktop |
| [18-stress-fuzz-endurance](../../18-stress-fuzz-endurance/) | 4 | desktop |
| [19-fault-tolerance](../../19-fault-tolerance/) | 3 | desktop, simulated-hardware |
| [20-deployment-portability-security](../../20-deployment-portability-security/) | 4 | desktop |

## 01-model-architecture

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `mlp-vs-depthwise-cnn` | desktop | `20261203T110251Z-2532d221` | `mlp_test_accuracy=0.9833 ratio`, `mlp_macro_f1=0.9839 ratio`, `mlp_parameters=2179 count`, `mlp_macs=2179 MACs/inference`, `mlp_weight_bytes_fp32=8716 bytes` |
| `parameter-mac-accounting` | desktop | `20261203T110238Z-af170108` | `mlp_parameters=2179 count`, `mlp_macs=2179 MACs/inference`, `cnn_parameters=1299 count`, `cnn_macs=21619 MACs/inference`, `depthwise-cnn_parameters=355 count` |

## 02-model-graphs

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `graph-visualisation` | desktop | `20261203T114627Z-a0022c40` | `activation_bytes=4748 bytes`, `initializer_bytes=5196 bytes`, `longest_path_operators=7 operators`, `deterministic_render=1 boolean` |
| `onnx-graph-inspection` | desktop | `20261203T114041Z-e6d1723e` | `nodes=7 nodes`, `unique_operators=5 operators`, `initializer_bytes=5196 bytes`, `file_bytes=5884 bytes`, `parity_max_abs_diff=2.384e-06 logit units` |
| `operator-compatibility` | desktop | `20261203T114103Z-5c72941b` | `tflm_ops_supported_nodes=6 nodes`, `tflm_ops_lowering_nodes=1 nodes`, `tflm_ops_unsupported_nodes=0 nodes`, `tflm_ops_direct_ratio=0.8571 ratio`, `cmsis_nn_kernels_supported_nodes=3 nodes` |

## 03-quantization

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `activation-calibration` | desktop | `20261207T103038Z-ff3aa1cf` | `fp32_accuracy=1 ratio`, `min_accuracy=1 ratio`, `best_logit_mae=0.05922 abs (logit)`, `minmax_logit_mae=0.05922 abs (logit)`, `minmax_activation_mse=0.0003733 MSE` |
| `affine-quantization` | desktop | `20261203T110621Z-87c3765d` | `int8_symmetric_per_tensor_mae=0.001381 abs`, `int8_symmetric_per_tensor_snr_db=36.33 dB`, `int8_asymmetric_per_tensor_mae=0.001009 abs`, `int8_asymmetric_per_tensor_snr_db=39.13 dB`, `int8_symmetric_per_channel_mae=0.000299 abs` |
| `int8-ptq` | desktop | `20261203T110724Z-241ebf90` | `fp32_accuracy=1 ratio`, `fp32_logit_mae=0 abs (logit)`, `fp32_logit_cosine=1 ratio`, `int8_weights_per_tensor_accuracy=1 ratio`, `int8_weights_per_tensor_logit_mae=0.07213 abs (logit)` |
| `qat-finetuning` | desktop | `20261207T110218Z-b76416eb` | `fp32_accuracy=1 ratio`, `ptq_w8_accuracy=1 ratio`, `ptq_w8_logit_mae=0.06012 abs (logit)`, `qat_w8_conservative_accuracy_mean=1 ratio`, `qat_w8_conservative_logit_mae_mean=0.05551 abs (logit)` |

## 04-model-compression

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `distillation` | desktop | `20261214T151109Z-2a2a4aed` | `teacher_accuracy=1 ratio`, `teacher_parameters=1299 count`, `teacher_macs=21619 MACs/inference`, `hidden8_parameters=547 count`, `hidden8_macs=547 MACs/inference` |
| `magnitude-pruning` | desktop | `20261203T111054Z-7ebc9f22` | `baseline_accuracy=1 ratio`, `global_max_surviving_sparsity=0.8994 fraction`, `layer_max_surviving_sparsity=0.6989 fraction`, `global_0pct_zero_shot_accuracy=1 ratio`, `global_0pct_fine_tuned_accuracy=1 ratio` |
| `structured-pruning` | desktop | `20261203T111125Z-00ede5e5` | `baseline_accuracy=0.9833 ratio`, `baseline_parameters=4355 count`, `baseline_macs=4355 MACs/inference`, `largest_reduction_within_2pct=0.8744 ratio`, `keep_100pct_parameters=4355 count` |
| `weight-sharing` | desktop | `20261203T111406Z-cd6601a6` | `baseline_accuracy=1 ratio`, `per_layer_min_clusters_within_2pct=2 clusters`, `global_min_clusters_within_2pct=2 clusters`, `low_rank_max_break_even_rank=12 rank`, `per_layer_2_clusters_accuracy=1 ratio` |

## 05-kernel-optimization

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `conv-im2col` | desktop | `20261204T103613Z-d38c23b4` | `max_abs_diff=3.576e-07 activation units`, `equivalence_pass=1 boolean`, `size_8_direct_p50_ms=3.159 ms (desktop)`, `size_8_im2col_p50_ms=0.1229 ms (desktop)`, `size_8_speedup=25.7 ratio` |
| `fixed-point-matmul` | desktop | `20261204T103745Z-0050c6fb` | `normalised_q15_max_error=2.544e-05 absolute`, `normalised_q31_max_error=3.952e-10 absolute`, `normalised_q15_saturated=0 elements`, `full_scale_q15_int32_overflow=2090 elements`, `full_scale_q31_int64_overflow=2090 elements` |
| `operator-fusion` | desktop | `20261204T103904Z-5adf0999` | `max_abs_diff=0 activation units`, `traffic_saved_bytes_32=65536 bytes`, `retained_ratio_32=1.894 ratio`, `retained_saved_bytes_32=32864 bytes (traced)`, `speedup_32=0.9794 ratio` |

## 06-memory-management

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `fragmentation` | desktop | `20261203T111652Z-f802e0df` | `trace_peak_live_bytes=1816 bytes`, `first_fit_min_capacity_zero_failures=2304 bytes`, `best_fit_min_capacity_zero_failures=2304 bytes`, `adversarial_first_fit_failures=1 count`, `adversarial_best_fit_failures=0 count` |
| `oom-handling` | desktop | `20261214T154812Z-89fa25ef` | `init_failure_threshold_bytes=5472 bytes`, `inference_failure_threshold_bytes=7776 bytes`, `fallback_init_threshold_bytes=2464 bytes`, `fallback_inference_threshold_bytes=2752 bytes`, `failed_inferences_before_fallback=2 count` |
| `peak-activation` | desktop | `20261203T111723Z-7d8d62a7` | `mlp_fp32_peak_activation_bytes=512 bytes (estimate)`, `mlp_fp32_naive_activation_sum_bytes=528 bytes (estimate)`, `mlp_fp32_reuse_saving=0.0303 ratio`, `mlp_int8_parameter_bytes=2179 bytes (estimate)`, `mlp_int8_total_bytes=2307 bytes (estimate)` |

## 07-inference-runtime

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `interpreter-lifecycle` | desktop | `20261204T104633Z-1b9e25cf` | `prepare_p50_ms=0.06685 ms (desktop)`, `direct_p50_ms=0.673 ms (desktop)`, `interpreted_p50_ms=0.6961 ms (desktop)`, `dispatch_overhead_ratio=1.034 ratio`, `output_max_abs_diff=0 logit units` |
| `scheduling-deadlines` | simulated-hardware | `20261204T104844Z-b6e5460d` | `max_zero_miss_utilisation=0.87 ratio`, `total_deadline_misses=233 jobs`, `total_unfinished=57 jobs`, `max_response_ms=345.2 ms (simulated)`, `scale_0_50_misses=0 jobs` |

## 08-input-preprocessing

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `image-preprocessing` | desktop | `20261204T105941Z-dc0a7d2d` | `native_accuracy=1 fraction`, `bilinear_accuracy=1 fraction`, `bilinear_input_rmse=0.07569 pixel value`, `bilinear_logit_drift=4.754 logit units`, `nearest_accuracy=1 fraction` |
| `mfcc-from-scratch` | desktop | `20261204T105636Z-397ced9e` | `spectrum_max_abs_diff=1.364e-12 power units`, `dct_max_abs_diff=0 coefficient units`, `filter_max_abs_diff=0 gain`, `mfcc_max_abs_diff=3.588e-13 coefficient units`, `validation_pass=1 boolean` |
| `normalization-parity` | desktop | `20261204T105856Z-bc410c91` | `raw_accuracy=1 fraction`, `float_zscore_accuracy=0.8167 fraction`, `float_zscore_logit_drift=0 logit units`, `q15_saturating_accuracy=0.6667 fraction`, `q15_saturating_logit_drift=7.447 logit units` |
| `streaming-features` | desktop | `20261204T110034Z-0abbb077` | `parity_pass=1 boolean`, `max_abs_diff=4.441e-15 coefficient units`, `naive_retention_100=0 fraction`, `naive_retention_500=0.5714 fraction`, `batch_p50_ms=0.9377 ms (desktop)` |

## 09-sensor-acquisition

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `adc-quantization` | simulated-hardware | `20261204T110635Z-12d17d1c` | `enob_12bit_clean=12.06 bits`, `enob_12bit_0_5lsb=11.01 bits`, `enob_12bit_1lsb=10.14 bits`, `enob_12bit_2lsb=9.186 bits`, `enob_16bit_clean=16.39 bits` |
| `calibration-offset` | simulated-hardware | `20261204T110728Z-6f563222` | `uncalibrated_rmse=0.4023 physical units`, `calibrated_rmse=0.01294 physical units`, `q16_rmse=0.01294 physical units`, `improvement_factor=31.09 ratio`, `q16_penalty_ratio=1 ratio` |
| `noise-characterization` | simulated-hardware | `20261204T111049Z-06cd79e0` | `spike_precision=1 fraction`, `spike_recall=1 fraction`, `naive_std_detrended=0.09887 sensor units`, `robust_std_detrended=0.05202 sensor units`, `robust_noise_relative_error=0.04049 fraction` |
| `sampling-jitter` | simulated-hardware | `20261204T110813Z-93861c04` | `snr_0_01=46.46 dB`, `snr_0_05=32.69 dB`, `snr_0_10=26.53 dB`, `snr_0_20=20.5 dB`, `snr_0_50=12.73 dB` |

## 10-streaming-inference

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `circular-buffer` | desktop | `20261204T111504Z-a7db87bf` | `total_mismatches=0 samples`, `buffer_bytes=1024 bytes`, `p50_push_ns=826.1 ns (desktop)`, `p99_push_ns=2571 ns (desktop)`, `pushes_per_second=1.211e+06 pushes/s (desktop)` |
| `end-to-end-budget` | desktop | `20261207T111158Z-00e40cdd` | `desktop_clean_accuracy=0.8089 ratio`, `desktop_full_pipeline_p50_ms=0.8253 ms (desktop)`, `desktop_full_pipeline_p99_ms=1.628 ms (desktop)`, `desktop_full_pipeline_p99_ci_low_ms=1.605 ms (desktop)`, `desktop_full_pipeline_p99_ci_high_ms=1.658 ms (desktop)` |
| `missing-samples` | simulated-hardware | `20261204T111716Z-e850f773` | `clean_detected=5 events`, `clean_latency_samples=76 samples`, `drop_10_hold_detected=5 events`, `drop_10_hold_latency_samples=76 samples`, `drop_10_hold_rmse=0.01393 sensor units` |
| `window-size-tradeoff` | desktop | `20261204T111633Z-ffce7d8e` | `best_detected=5 events`, `window_32_detected=5 events`, `window_64_detected=5 events`, `window_128_detected=5 events`, `window_512_detected=0 events` |
| `window-strategies` | desktop | `20261204T111559Z-968aa813` | `hop_16_detected=5 events`, `hop_16_latency_samples=64 samples`, `hop_64_detected=5 events`, `hop_64_latency_samples=96 samples`, `tumbling_detected=3 events` |

## 11-sensor-fusion

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `complementary-filter` | simulated-hardware | `20261204T112134Z-08f4623e` | `gyro_only_rmse=7.747 degrees`, `accel_only_rmse=2.002 degrees`, `best_rmse=0.3428 degrees`, `alpha_0_98_rmse=0.3493 degrees`, `alpha_1_rmse=7.587 degrees` |
| `early-vs-late-fusion` | desktop | `20261206T141144Z-d68375e1` | `early_accuracy=0.997 fraction`, `late_accuracy=1 fraction`, `sensor_a_accuracy=0.999 fraction`, `sensor_b_accuracy=0.847 fraction`, `fusion_gain_over_best_sensor=0.001 fraction` |
| `kalman-filter` | simulated-hardware | `20261204T112233Z-086a2a5a` | `best_tuning_rmse=0.1586 degrees`, `kalman_eval_rmse=0.1489 degrees`, `complementary_eval_rmse=0.3493 degrees`, `accel_eval_rmse=2.014 degrees`, `gyro_eval_rmse=8.756 degrees` |
| `synchronization` | simulated-hardware | `20261206T141228Z-4aae3a6e` | `estimate_50ms_error_samples=0 samples`, `estimate_20ms_error_samples=0 samples`, `unaligned_rmse_20ms=0.2946 signal units`, `aligned_rmse_20ms=0.03917 signal units`, `aligned_rmse_50ms=0.03972 signal units` |

## 12-latency-profiling

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `cold-vs-warm` | desktop | `20261203T112047Z-7d1f9e9c` | `cold_start_median_ms=0.2552 ms (desktop)`, `cold_start_max_ms=0.5336 ms (desktop)`, `warm_p50_median_ms=0.1918 ms (desktop)`, `cold_over_warm_median=1.326 ratio`, `cold_over_warm_max=2.776 ratio` |
| `layer-profile` | desktop | `20261203T112111Z-7b40bfdd` | `total_p50_ms=0.1928 ms (desktop)`, `sum_layer_p50_ms=0.1652 ms (desktop)`, `sum_over_total_ratio=0.8567 ratio`, `conv1_p50_ms=0.0715 ms (desktop)`, `conv2_p50_ms=0.0773 ms (desktop)` |
| `measurement-variance` | desktop | `20261207T110553Z-8acaf6b1` | `relative_p99_ci_width_smallest_n=0.1063 ratio`, `relative_p99_ci_width_largest_n=0.0289 ratio`, `p99_ci_width_ratio_largest_to_smallest=0.272 ratio`, `session_p50_cv=0.0154 ratio`, `session_p99_cv=0.06159 ratio` |
| `steady-state` | desktop | `20261203T112042Z-348a9d88` | `mlp_cold_start_ms=0.058 ms (desktop)`, `mlp_mean_ms=0.0103 ms (desktop)`, `mlp_p50_ms=0.00964 ms (desktop)`, `mlp_p90_ms=0.0104 ms (desktop)`, `mlp_p99_ms=0.02284 ms (desktop)` |

## 13-power-profiling

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `duty-cycle` | simulated-hardware | `20261207T110915Z-f280b3ae` | `active_ms_per_inference=18.2 ms`, `energy_per_inference_mj=0.7613 mJ`, `battery_life_1s_hours=721.5 h`, `battery_life_60s_hours=1.922e+04 h`, `average_current_1s_ma=0.2356 mA` |
| `energy-model` | simulated-hardware | `20261207T110911Z-d4cff95d` | `energy_per_inference_mj=0.7775 mJ`, `average_current_ma=0.2356 mA`, `compute_share=0.04329 fraction`, `sensor_share=0.0191 fraction`, `radio_share=0.9168 fraction` |
| `measurement-budget` | simulated-hardware | `20261206T141703Z-23d2741d` | `quantization_12bit_a=2.326e-05 A`, `relative_uncertainty_12bit_1sample=0.007147 fraction`, `relative_uncertainty_12bit_64samples=0.006866 fraction`, `averaging_gain_1_to_64=1.041 factor`, `best_relative_uncertainty=0.006458 fraction` |
| `sleep-wake` | simulated-hardware | `20261207T110919Z-cfa21340` | `break_even_compute_ms=1.765 ms`, `wake_share_at_1ms=0.5357 fraction`, `wake_share_at_20ms=0.07916 fraction`, `wake_overhead_at_1ms=0.8333 fraction`, `wake_overhead_at_20ms=0.08348 fraction` |

## 14-thermal-characterization

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `frequency-scaling` | simulated-hardware | `20261206T142036Z-218f605b` | `speedup_2x_pure_compute=2 factor`, `speedup_2x_40pct_fixed=1.429 factor`, `speedup_2x_80pct_fixed=1.111 factor`, `latency_half_clock_pure_compute_ms=20 ms`, `latency_half_clock_80pct_fixed_ms=12 ms` |
| `sustained-performance` | simulated-hardware | `20261206T142059Z-69d30cee` | `reference_frequency_hz=1e+08 Hz`, `throttled_frequency_hz=6e+07 Hz`, `throttle_temperature_c=85 °C`, `recover_temperature_c=80 °C`, `reference_first_throttle_s=322 s` |
| `thermal-model` | simulated-hardware | `20261206T142116Z-b4f60cc6` | `default_resistance_c_per_w=25 °C/W`, `default_capacitance_j_per_c=8 J/°C`, `threshold_c=85 °C`, `threshold_power_w=2.4 W`, `steady_state_3w_default_c=100 °C` |

## 15-numerical-correctness

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `accumulation-error` | desktop | `20261206T142518Z-c9df1396` | `mixed_naive_error=2.925e-08 fraction`, `mixed_pairwise_error=7.318e-10 fraction`, `mixed_kahan_error=2.832e-10 fraction`, `mixed_pairwise_improvement=39.97 factor`, `mixed_kahan_improvement=103.3 factor` |
| `float-int-parity` | desktop | `20261206T142537Z-d3e314b9` | `float_accuracy=1 fraction`, `quantized_accuracy=1 fraction`, `accuracy_drop=0 fraction`, `logit_agreement=1 fraction`, `final_logit_max_abs=0.3649 logits` |
| `rounding-saturation` | desktop | `20261206T142520Z-61bc3017` | `away_vs_even_disagreements=6 values`, `away_vs_even_fraction=0.5 fraction`, `trunc_vs_floor_disagreements=6 values`, `trunc_vs_floor_fraction=0.5 fraction`, `max_rounding_difference=1 integer` |

## 16-functional-testing

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `boundary-tests` | desktop | `20261203T112547Z-e9ba8dd7` | `passed_cases=34 cases`, `failed_cases=0 cases`, `pass_rate=1 ratio`, `arena_passed=11 cases`, `arena_failed=0 cases` |
| `golden-known-answer` | desktop | `20261203T112458Z-2a577d88` | `exact_logit_matches=1 boolean`, `max_recompute_abs_diff=0 logit units`, `prediction_agreement=1 ratio`, `digest_match=1 boolean`, `tolerance_pass=1 boolean` |
| `mutation-testing` | desktop | `20261207T102828Z-331c9596` | `invariant_killed=8 mutants`, `numeric_killed=13 mutants`, `invariant_mutation_score=0.6154 ratio`, `numeric_mutation_score=1 ratio`, `score_improvement=0.3846 ratio` |
| `regression-runner` | desktop | `20261203T112653Z-18ed02c8` | `baseline_accuracy=0.9583 ratio`, `candidates_passed=1 count`, `candidates_failed=6 count`, `baseline_max_abs_logit_diff=0 logit units`, `baseline_passed=1 boolean` |

## 17-robustness-testing

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `adversarial-attacks` | desktop | `20261207T111404Z-295d7ac8` | `clean_accuracy=1 ratio`, `robust_clean_accuracy=1 ratio`, `clean_accuracy_cost=0 ratio`, `standard_pgd_accuracy_at_finetune_epsilon=0.5333 ratio`, `robust_pgd_accuracy_at_finetune_epsilon=0.9944 ratio` |
| `calibration-under-shift` | desktop | `20261207T102931Z-b1b529f8` | `clean_accuracy=1 ratio`, `mean_shifted_accuracy=0.5271 ratio`, `worst_shifted_accuracy=0.3333 ratio`, `clean_ece_uncalibrated=1.764e-05 ECE`, `clean_ece_after_clean_temperature=0 ECE` |
| `missing-data` | desktop | `20261206T142948Z-9deed0f4` | `clean_accuracy=1 fraction`, `pixels_zero_10=0.9533 fraction`, `pixels_mean_10=0.9978 fraction`, `pixels_zero_50=0.38 fraction`, `pixels_mean_50=0.7711 fraction` |
| `noise-sweep` | desktop | `20261206T142946Z-5d87c13e` | `clean_accuracy=1 fraction`, `sigma_for_90pct_accuracy=0.75 noise std`, `sigma_for_50pct_accuracy=1.25 noise std`, `accuracy_at_0.5=0.9015 fraction`, `accuracy_at_1.0=0.5593 fraction` |
| `ood-detection` | desktop | `20261206T143155Z-bc505fff` | `pooled_energy_auroc=0.7782 AUROC`, `pooled_max_softmax_auroc=0.6922 AUROC`, `pooled_max_logit_auroc=0.7782 AUROC`, `uniform_energy_auroc=0.9679 AUROC`, `inverted_energy_auroc=0.6001 AUROC` |

## 18-stress-fuzz-endurance

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `input-fuzzing` | desktop | `20261203T113123Z-530a251d` | `total_failures=250 cases`, `failure_rate=0.0625 ratio`, `failure_rate_ci_lower=0.05541 ratio`, `failure_rate_ci_upper=0.07043 ratio`, `finite_failures=250 cases` |
| `reinitialization` | desktop | `20261203T113302Z-0166f1ba` | `max_abs_output_diff=0 logit units`, `reset_max_abs_diff=0 logit units`, `heap_growth_bytes=27645 bytes (Python heap)`, `heap_growth_per_cycle_bytes=145 bytes/cycle (Python heap)`, `heap_peak_bytes=384433 bytes (Python heap)` |
| `resource-exhaustion` | desktop | `20261203T113201Z-6303d144` | `arena_memory_errors=10 count`, `arena_recovered_after_free=10 scenarios`, `arena_64B_first_fit_allocations=4 count`, `arena_64B_best_fit_allocations=4 count`, `arena_128B_first_fit_allocations=8 count` |
| `soak-test` | desktop | `20261203T113556Z-fbadd571` | `clean_heap_growth_bytes=65552 bytes (Python heap)`, `controlled_leak_growth_bytes=3427563 bytes (Python heap)`, `leak_recovery_ratio=1.046 ratio`, `detector_ratio=52.29 ratio`, `clean_digest_mismatches=0 count` |

## 19-fault-tolerance

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `fault-injection` | desktop | `20261206T143510Z-8c130328` | `clean_accuracy=1 fraction`, `input_nan_prediction_changed_rate=0.6667 fraction`, `input_nan_detected_rate=1 fraction`, `input_nan_silent_rate=0 fraction`, `input_stuck_prediction_changed_rate=6.944e-05 fraction` |
| `recovery-time` | simulated-hardware | `20261206T143511Z-8ec52a8a` | `cold_0p1mb_p50_ms=52.26 ms`, `cold_16mb_p50_ms=1037 ms`, `cold_16mb_p99_ms=1312 ms`, `cached_p50_ms=12.07 ms`, `standby_p50_ms=8.575 ms` |
| `watchdog-model` | simulated-hardware | `20261206T143508Z-358ddb04` | `mean_gap_ms=10.63 ms`, `p99_gap_ms=22.61 ms`, `longest_gap_ms=40.74 ms`, `timeout_for_1_per_1000=30 ms`, `timeout_for_1_per_10000=40 ms` |

## 20-deployment-portability-security

| Experiment | Kind | Run | Key metrics |
|---|---|---|---|
| `merkle-attestation` | desktop | `20261207T103148Z-0559c337` | `tamper_detected=144 trials`, `tamper_detection_rate=1 ratio`, `false_accepts=0 trials`, `localised_trials=144 trials`, `localisation_rate=1 ratio` |
| `model-packaging` | desktop | `20261206T144313Z-3c396aac` | `model_bytes=5355 bytes`, `parameter_bytes=5196 bytes`, `arena_bytes=2304 bytes`, `manifest_bytes=376 bytes`, `package_bytes=5732 bytes` |
| `rollback` | desktop | `20261206T144055Z-3ba12ac2` | `bootable_fraction=1 fraction`, `bricked_trials=0 trials` |
| `signed-update` | desktop | `20261206T144026Z-2dc63c2c` | `package_bytes=5732 bytes`, `invalid_rejected=10 cases`, `invalid_rejection_rate=1 fraction`, `valid_accepted=1 cases`, `sha256_us=11.8 us` |
