# Cheat Sheet — "I want to know X"

One row per question, pointing at the experiment that answers it. Every linked
experiment has a README with method, measured results, limitations and
references, plus committed `results/latest.json`. Kinds are `desktop`,
`simulated-hardware` or `hardware` — see the
[measurement policy](../README.md#measurement-policy).

Regenerate the machine-readable index with `python -m mica report`; browse all
runs with `python -m mica benchmark`.

## Choosing a model

| I want to know… | Experiment |
|---|---|
| Which small architecture is cheapest for my accuracy target | [01 · MLP vs CNN vs depthwise CNN](../01-model-architecture/experiments/mlp-vs-depthwise-cnn/) |
| Exactly how many parameters and MACs a model has | [01 · Parameter and MAC accounting](../01-model-architecture/experiments/parameter-mac-accounting/) |
| What operators survive an ONNX/TFLite conversion | [02 · Operator compatibility](../02-model-graphs/experiments/operator-compatibility/) |
| How to inspect a converted graph and check numeric parity | [02 · ONNX graph inspection](../02-model-graphs/experiments/onnx-graph-inspection/) |

## Making the model smaller

| I want to know… | Experiment |
|---|---|
| Whether INT8/INT4 keeps accuracy, and what actually degrades | [03 · INT8 post-training quantisation](../03-quantization/experiments/int8-ptq/) |
| How to choose calibration data and range ranges | [03 · Activation calibration](../03-quantization/experiments/activation-calibration/) |
| When quantisation-aware training beats post-training quantisation | [03 · QAT vs PTQ](../03-quantization/experiments/qat-finetuning/) |
| How much sparsity a model tolerates with masked fine-tuning | [04 · Magnitude pruning](../04-model-compression/experiments/magnitude-pruning/) |
| Whether pruning a layer at a time is safe | [04 · Structured pruning](../04-model-compression/experiments/structured-pruning/) |
| Whether codebooks or low-rank factorisation pay off | [04 · Weight sharing](../04-model-compression/experiments/weight-sharing/) |
| Whether a small student can be distilled from a teacher | [04 · Distillation](../04-model-compression/experiments/distillation/) |
| Whether a faster kernel is numerically safe | [05 · Fixed-point matmul](../05-kernel-optimization/experiments/fixed-point-matmul/) |
| What operator fusion actually saves | [05 · Conv+ReLU fusion](../05-kernel-optimization/experiments/operator-fusion/) |
| Whether im2col or direct convolution is right for you | [05 · Direct vs im2col convolution](../05-kernel-optimization/experiments/conv-im2col/) |

## Memory

| I want to know… | Experiment |
|---|---|
| How much SRAM a model really needs (weights + activations) | [06 · Peak activation](../06-memory-management/experiments/peak-activation/) |
| Why an arena larger than the peak can still fail | [06 · Fragmentation](../06-memory-management/experiments/fragmentation/) |
| How an interpreter allocates, dispatches and pays overhead | [07 · Interpreter lifecycle](../07-inference-runtime/experiments/interpreter-lifecycle/) |

## Latency and throughput

| I want to know… | Experiment |
|---|---|
| The P50/P90/P99 of an inference, not just the mean | [12 · Steady-state latency](../12-latency-profiling/experiments/steady-state/) |
| How much of the budget is cold start | [12 · Cold vs warm](../12-latency-profiling/experiments/cold-vs-warm/) |
| Which layer dominates the runtime | [12 · Layer profile](../12-latency-profiling/experiments/layer-profile/) |
| How many samples a timing claim needs to be believable | [12 · Measurement variance](../12-latency-profiling/experiments/measurement-variance/) |
| Whether a periodic task misses its deadlines | [07 · Scheduling and deadlines](../07-inference-runtime/experiments/scheduling-deadlines/) |
| The cost of resizing, normalising and feature extraction | [08 · Image preprocessing](../08-input-preprocessing/experiments/image-preprocessing/) |

## Power and energy

| I want to know… | Experiment |
|---|---|
| Energy per inference from an explicit state model | [13 · Energy model](../13-power-profiling/experiments/energy-model/) |
| Whether duty cycling or inference dominates battery life | [13 · Duty cycle](../13-power-profiling/experiments/duty-cycle/) |
| Whether sleep/wake costs more than it saves | [13 · Sleep vs wake](../13-power-profiling/experiments/sleep-wake/) |
| How much a current-measurement setup distorts the number | [13 · Measurement budget](../13-power-profiling/experiments/measurement-budget/) |
| How clock frequency and throttling change latency | [14 · Frequency scaling](../14-thermal-characterization/experiments/frequency-scaling/) |
| How long a device can run before it throttles | [14 · Sustained performance](../14-thermal-characterization/experiments/sustained-performance/) |

## Data and sensors

| I want to know… | Experiment |
|---|---|
| What ADC resolution and noise do to usable precision | [09 · ADC quantisation](../09-sensor-acquisition/experiments/adc-quantization/) |
| How to calibrate offset and gain without overfitting | [09 · Calibration](../09-sensor-acquisition/experiments/calibration-offset/) |
| What the noise floor and drift look like | [09 · Noise characterisation](../09-sensor-acquisition/experiments/noise-characterization/) |
| What sampling jitter does to features | [09 · Sampling jitter](../09-sensor-acquisition/experiments/sampling-jitter/) |
| Whether float, fixed-point and int8 preprocessing agree | [08 · Normalisation parity](../08-input-preprocessing/experiments/normalization-parity/) |
| How to compute MFCCs without a library | [08 · MFCC from scratch](../08-input-preprocessing/experiments/mfcc-from-scratch/) |
| Whether streaming features match batch features | [08 · Streaming feature parity](../08-input-preprocessing/experiments/streaming-features/) |
| How to fuse accelerometer and gyroscope | [11 · Early vs late fusion](../11-sensor-fusion/experiments/early-vs-late-fusion/) |
| When a Kalman filter is worth its cost | [11 · Kalman filter](../11-sensor-fusion/experiments/kalman-filter/) |
| How to align two asynchronous streams | [11 · Synchronisation](../11-sensor-fusion/experiments/synchronization/) |

## Streaming

| I want to know… | Experiment |
|---|---|
| Sliding vs tumbling windows for detection | [10 · Window strategies](../10-streaming-inference/experiments/window-strategies/) |
| How window length trades delay against misses | [10 · Window size trade-off](../10-streaming-inference/experiments/window-size-tradeoff/) |
| How to buffer samples without losing order | [10 · Circular buffer](../10-streaming-inference/experiments/circular-buffer/) |
| What dropped, duplicated or delayed samples do | [10 · Missing samples](../10-streaming-inference/experiments/missing-samples/) |
| Whether the whole pipeline fits one period on a target | [10 · End-to-end budget](../10-streaming-inference/experiments/end-to-end-budget/) |

## Robustness and correctness

| I want to know… | Experiment |
|---|---|
| How accuracy degrades with input noise | [17 · Noise sweep](../17-robustness-testing/experiments/noise-sweep/) |
| What missing pixels or rows do to a prediction | [17 · Missing data](../17-robustness-testing/experiments/missing-data/) |
| Whether confidence tells you an input is out of distribution | [17 · OOD detection](../17-robustness-testing/experiments/ood-detection/) |
| Whether calibration survives a controlled input shift | [17 · Calibration under shift](../17-robustness-testing/experiments/calibration-under-shift/) |
| What adversarial training does — and where it stops working | [17 · Adversarial attacks](../17-robustness-testing/experiments/adversarial-attacks/) |
| Whether integer and float inference agree | [15 · Float vs int8 parity](../15-numerical-correctness/experiments/float-int-parity/) |
| How summation order changes the answer | [15 · Accumulation error](../15-numerical-correctness/experiments/accumulation-error/) |
| Where rounding and saturation bite | [15 · Rounding and saturation](../15-numerical-correctness/experiments/rounding-saturation/) |

## Testing, faults and deployment

| I want to know… | Experiment |
|---|---|
| How to write a known-answer test | [16 · Golden known-answer test](../16-functional-testing/experiments/golden-known-answer/) |
| Which boundaries break an implementation | [16 · Boundary tests](../16-functional-testing/experiments/boundary-tests/) |
| Whether your tests would catch a real bug | [16 · Mutation testing](../16-functional-testing/experiments/mutation-testing/) |
| How to run a regression gate on every change | [16 · Regression runner](../16-functional-testing/experiments/regression-runner/) |
| What random and fuzzed inputs reveal | [18 · Input fuzzing](../18-stress-fuzz-endurance/experiments/input-fuzzing/) |
| Whether repeated re-initialisation stays clean | [18 · Re-initialisation](../18-stress-fuzz-endurance/experiments/reinitialization/) |
| What resource exhaustion looks like before it crashes | [18 · Resource exhaustion](../18-stress-fuzz-endurance/experiments/resource-exhaustion/) |
| How a leak shows up over a soak run | [18 · Soak test](../18-stress-fuzz-endurance/experiments/soak-test/) |
| How silent memory corruption changes predictions | [19 · Fault injection](../19-fault-tolerance/experiments/fault-injection/) |
| Which recovery strategy restores service fastest | [19 · Recovery time](../19-fault-tolerance/experiments/recovery-time/) |
| How to size a watchdog without false resets | [19 · Watchdog model](../19-fault-tolerance/experiments/watchdog-model/) |
| How to package a model with version and device checks | [20 · Model packaging](../20-deployment-portability-security/experiments/model-packaging/) |
| How to detect a tampered or wrong-version model | [20 · Signed update](../20-deployment-portability-security/experiments/signed-update/) |
| What happens when an update fails mid-way | [20 · Rollback](../20-deployment-portability-security/experiments/rollback/) |
| How to attest firmware with a Merkle proof | [20 · Merkle attestation](../20-deployment-portability-security/experiments/merkle-attestation/) |

## Measurement methodology

| I want to know… | Experiment |
|---|---|
| What to report alongside a latency number | [`docs/benchmark-methodology.md`](benchmark-methodology.md) and [12 · Measurement variance](../12-latency-profiling/experiments/measurement-variance/) |
| What "reproducible" requires of an experiment | [`docs/experiment-guidelines.md`](experiment-guidelines.md) |
| What each committed result must contain | [`python -m mica verify`](../README.md#running-experiments) |
