# Structured Hidden-Unit Pruning

## Objective

Remove entire hidden units from an MLP so that the weight tensors genuinely
shrink, then measure the accuracy retained at each size. This contrasts with
unstructured pruning, where the tensor shapes and dense compute stay fixed.

## Background

A hidden unit in a fully connected layer contributes one row of the input weight
matrix and one column of the output weight matrix. Removing it reduces both
matrices. For an MLP with input `F`, hidden `H` and output `C`, the parameter
count is `F·H + H + H·C + C`. Removing one unit saves `F + C + 1` parameters and
the same number of MACs per inference.

Choosing which units to remove requires an importance score. This experiment
uses the product of the L2 norm of a unit's incoming weights and the L2 norm of
its outgoing column. A unit with small incoming and outgoing weights has little
influence on either the representation or the logits. The score is a heuristic;
it is not guaranteed to identify the units whose removal costs the least
accuracy.

Because the units are physically removed, fine-tuning is ordinary training on
the smaller model. There is no mask to maintain.

## Method

| Item | Value |
|---|---|
| Model | `TinyMLP`, 64 → 64 → 3 (4,355 parameters) |
| Data | Synthetic 8×8 images, 240 total, deterministic 75/25 split |
| Training | Adam, 60 epochs, batch 16, lr 0.01 |
| Keep fractions | 100, 75, 50, 37.5, 25, 12.5, 6.25, 3.125% |
| Fine-tuning | Adam, 20 epochs, batch 16, lr 0.005 |
| Seed | 2026 |

Units are ranked once on the trained baseline and the top `k` are kept. The
pruned model is evaluated before fine-tuning and after. Parameters, MACs and
FP32 weight bytes are recomputed from the smaller shapes.

## How to run

```bash
python -m mica run model-compression --experiment structured-pruning
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/accuracy-vs-hidden-units.png`.

## Results

Measured 2026-12-03, run `20261203T111125Z-00ede5e5`, desktop, Python 3.14.7,
NumPy 2.5.5. Baseline accuracy is 0.983.

| Hidden units | Keep | Parameters | Parameter reduction | MACs | Accuracy before FT | Accuracy after FT |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 100% | 4,355 | 0% | 4,355 | 0.983 | 0.983 |
| 48 | 75% | 3,267 | 25.0% | 3,267 | 0.983 | 0.983 |
| 32 | 50% | 2,179 | 50.0% | 2,179 | 0.983 | 0.983 |
| 24 | 37.5% | 1,635 | 62.5% | 1,635 | 0.983 | 0.983 |
| 16 | 25% | 1,091 | 75.0% | 1,091 | 0.967 | 0.983 |
| 8 | 12.5% | 547 | 87.4% | 547 | 0.833 | 0.983 |
| 4 | 6.25% | 275 | 93.7% | 275 | 0.617 | 0.700 |
| 2 | 3.125% | 139 | 96.8% | 139 | 0.300 | 0.533 |

Observations:

- **Accuracy survives an 87% parameter reduction.** Eight hidden units retain
  0.983 after fine-tuning, with 547 parameters instead of 4,355. The synthetic
  task needs far less capacity than the baseline provides.
- **Fine-tuning matters near the cliff.** At 8 units, zero-shot accuracy is
  0.833 and recovers to 0.983. At 4 units it improves from 0.617 to 0.700 but
  cannot recover; at 2 units the model is below majority-class performance.
- **The cliff is sharp.** The difference between 8 and 4 units is 0.283
  accuracy for 272 parameters. Aggregate size metrics hide this kind of
  threshold, which is why the whole curve is reported.
- **Parameters and MACs fall together** because the dense shapes shrink. This
  is the practical advantage over unstructured sparsity on a dense kernel.

## Limitations

- The importance score is a one-shot heuristic. Iterative pruning or
  fine-tuning between removal rounds could retain more accuracy.
- The ranking is computed once on the full model; the units are not re-scored
  after each removal.
- The task is saturated and the baseline MLP is over-parameterised. A harder
  dataset would move the cliff.
- Only one hidden layer is pruned. Convolutional channel pruning requires
  propagating channel removal through adjacent layers and is not implemented.
- Weight bytes are FP32 estimates; deployment would quantise the survivors
  (Domain 03) and re-measure accuracy.

## References

1. Li et al., *Pruning Filters for Efficient ConvNets*, arXiv:1608.08710.
2. Molchanov et al., *Pruning Convolutional Neural Networks for Resource
   Efficient Inference*, arXiv:1611.06440.
3. Han et al., *Learning both Weights and Connections for Efficient Neural
   Networks*, arXiv:1506.02626.
