# Regression Report

- Baseline accuracy: 0.9583 on 120 samples
- Policy: accuracy drop <= 0.01, logit diff <= 0.05, agreement >= 0.98, checksum required = True
- Result: 1 passed, 6 failed

| Candidate | Accuracy | Accuracy drop | Agreement | Max logit diff | Checksum | Result | Reasons |
|---|---:|---:|---:|---:|---|---|---|
| baseline | 0.9583 | 0.0000 | 1.0000 | 0.000000 | match | pass |  |
| weights-round-3dp | 0.9583 | 0.0000 | 1.0000 | 0.012645 | changed | FAIL | model checksum changed |
| weights-round-1dp | 0.9500 | 0.0083 | 0.9917 | 1.134768 | changed | FAIL | max logit diff 1.1348 > 0.0500; model checksum changed |
| weights-int8 | 0.9583 | 0.0000 | 1.0000 | 0.220567 | changed | FAIL | max logit diff 0.2206 > 0.0500; model checksum changed |
| input-4bit | 0.9583 | 0.0000 | 1.0000 | 0.330405 | match | FAIL | max logit diff 0.3304 > 0.0500 |
| one-weight-1e-3 | 0.9583 | 0.0000 | 1.0000 | 0.001762 | changed | FAIL | model checksum changed |
| zero-conv2 | 0.3333 | 0.6250 | 0.3250 | 9.235456 | changed | FAIL | accuracy drop 0.6250 > 0.0100; max logit diff 9.2355 > 0.0500; agreement 0.3250 < 0.9800; model checksum changed |
