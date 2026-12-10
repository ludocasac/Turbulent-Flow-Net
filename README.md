# TF-Net: hyperparameter study and physics-term experiments

A fork of [Turbulent-Flow-Net](https://github.com/Rose-STL-Lab/Turbulent-Flow-Net) (Wang, Kashinath, Mustafa, Albert, Yu, *Towards Physics-informed Deep Learning for Turbulent Flow Prediction*, KDD 2020). I used it to study how the learning rate, batch size, dropout and the weight of the divergence-free penalty (`coef`) affect training of TF-Net on Rayleigh–Bénard convection data.

> **Attribution.** The base code (`models/`, `utils/`, `notebooks/`, `run_model.py`, `data_gen.py`) belongs to the original authors and is kept here for personal study and reproducibility. The original repository does not specify a license: all rights to the base code remain with the authors, and I will remove it on request.
> **My own work** is everything under `tuning/` and `experiments/` (hyperparameter search, configuration comparison, analysis notebooks). The original README is in [`README_original.md`](README_original.md).

## Summary of findings

All numbers below are on the validation set (normalised units) unless stated otherwise. Every run uses a single seed, so read the differences with the noise level in mind (see "Reading the results").

1. **Learning rate and batch size dominate.** Learning rates ≥ 1e-2 diverge; 5e-4 to 1e-3 work best. Batch size 32 beats 64 and 128 (mean best val RMSE 0.51, 0.58 and 0.69 respectively, at lr ≤ 1e-3, dropout 0, `coef` 0.01). In the final 70-epoch runs, batch size 64 is clearly worse (val RMSE 0.402 vs ≈ 0.30–0.31).
2. **Run-to-run noise is as large as the dropout and `coef` effects.** The same configuration (lr 5e-4, batch 32, dropout 0, `coef` 0.01) was sampled 23 times by Optuna: best val RMSE has mean 0.50, standard deviation 0.06, range 0.41–0.62. From the search alone I therefore make **no claim** about the effect of dropout or `coef` on RMSE.
3. **`coef` is under-sampled by the search.** In the second round the TPE sampler placed 61 of 92 trials on `coef = 0.01` (13 on 0, 9 on 0.001, 9 on 0.1), so the study cannot be used to compare coefficients.
4. **The physics term does not obviously cost accuracy**, but this is weak evidence: in the final runs, `coef` and dropout were changed together (see table), and the effect on divergence and on the energy spectrum has not been quantified here yet (see "Open items").

## Hyperparameter search (Optuna)

Two rounds, 142 trials in total, with median pruning. Results: `tuning/Tuning/` and `tuning/Tuning Pro/` (`optuna_results.csv` per epoch, `optuna_trials_summary.csv` per trial), plots in `tuning_plot.ipynb`.

| | Round 1 (`Tuning/`) | Round 2 (`Tuning Pro/`) |
|---|---|---|
| Trials | 50 (11 complete, 39 pruned) | 92 (19 reached ≥ 20 epochs) |
| Learning rate | continuous, log scale | grid: 5e-4, 1e-3, 5e-3, 1e-2, 5e-2 |
| Batch size | 32, 64, 128 | 32, 64, 128 |
| Dropout | 0, 0.2 | 0, 0.2 |
| `coef` | 0.001, 0.01, 0.1 | 0, 0.001, 0.01, 0.1 |
| Max epochs per trial | 38 | 50 |
| Best val RMSE | 0.445 (lr 1.2e-3, bs 32, dropout 0, `coef` 0.1) | 0.398 (lr 1e-3, bs 32, dropout 0, `coef` 0.01) |

Mean best val RMSE by factor in round 2, restricted to the stable region (lr ≤ 1e-3):

| Factor | Value | Mean best val RMSE | n |
|---|---|---|---|
| Batch size | 32 / 64 / 128 | 0.51 / 0.58 / 0.69 | 33 / 6 / 2 |
| Dropout (bs 32) | 0 / 0.2 | 0.505 / 0.526 | 39 / 12 |
| `coef` (bs 32, dropout 0) | 0 / 0.001 / 0.01 / 0.1 | 0.51 / 0.55 / 0.51 / 0.48 | 2 / 1 / 33 / 3 |

The `coef` rows have very different sample sizes and a noise level of ≈ 0.06, so they are not distinguishable. The two rounds differ in search space, and their best values (0.445 vs 0.398) lie within the noise: I do not read it as an improvement.

Caveats: single seed per trial; the reported value is the minimum validation RMSE over epochs (optimistic, selected on the same set); pruned trials saw fewer epochs than completed ones and are not directly comparable; trials with val RMSE > 5.5 (diverged) are excluded from the plots.

## Final runs (70–80 epochs)

Training logs (per-epoch train and validation RMSE) are in the Kaggle notebooks under `experiments/`. Fixed settings: kernel size 3, 26 input steps, 6 output steps, Adam with StepLR (γ = 0.9 per epoch), MSE loss plus the divergence penalty weighted by `coef`, seed 0, deterministic cuDNN. About 2.2 minutes per epoch on a Kaggle GPU.

| Run | `coef` | Dropout | Batch | LR | Epochs | Final val RMSE | Test RMSE |
|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 32 | 5e-3 | 70 | 0.296 | 1346.7 |
| B | 0.001 | 0.2 | 32 | 5e-3 | 70 | 0.309 | 1338.5 |
| C | 0.01 | 0.2 | 64 | 5e-3 | 70 | 0.402 | 1355.5 |
| D | 0.001 | 0.2 | 32 | 1e-3 | 80 | 0.306 | 1376.8 |

**Test RMSE** is in physical units (after denormalisation) and averaged over a 60-step autoregressive rollout on the held-out test indices, so it is not on the same scale as the validation RMSE (computed over the 6-step output used in training).

## Reading the results

- Run C is clearly worse than the others, consistent with the search: batch size 64 does worse here.
- A, B and D differ by about 4% in validation RMSE and about 3% in test RMSE, with one seed each. Given the noise measured above, I treat them as indistinguishable.
- A and B differ in both `coef` and dropout, so this pair does not isolate the effect of the physics term. A clean comparison needs identical settings and several seeds.

## Open items

- **Physics metrics.** The effect of `coef` on divergence and on the turbulent kinetic energy spectrum is shown in `experiments/results_comparison/` as plots, but I have not yet reported it numerically or with several seeds.
- **Seeds.** All final runs use a single seed. A planned ablation: fix the best configuration and compare `coef ∈ {0, 0.01, 0.1}` over 3–5 seeds, reporting mean ± standard deviation for RMSE and divergence.
- **Evaluation notebooks.** The post-processed evaluation notebooks are being re-checked: the test metrics there must be traceable to a specific checkpoint. Use the numbers in the table above (from the original training logs) until this is done.

## Data and setup

The dataset (`rbc_data.pt`, Rayleigh–Bénard convection simulations) is not included because of its size. Download it from the link in the original authors' [repository](https://github.com/Rose-STL-Lab/Turbulent-Flow-Net#dataset). Train, validation and test sets are contiguous index ranges (3850 / 1120 / 1330 samples in the Kaggle runs).

```bash
pip install -r requirements.txt
```

Hyperparameters (`batch_size`, `learning_rate`, `dropout_rate`, `coef`, `num_epoch`, seed) are set in the configuration cell at the top of each experiment notebook. Checkpoints and prediction files are not versioned (see `.gitignore`).

## Citation

If you use this work, please cite the original paper:

```
@article{Wang2020TF,
   title={Towards Physics-informed Deep Learning for Turbulent Flow Prediction},
   author={Rui Wang and Karthik Kashinath and Mustafa Mustafa and Adrian Albert and Rose Yu},
   journal={Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining},
   year={2020}
}
```
