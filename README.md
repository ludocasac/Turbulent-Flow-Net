# TF-Net: personal experiments on Physics-Informed Neural Networks

> ⚠️ **Attribution**: this project is based on the original work **[Turbulent-Flow-Net](https://github.com/Rose-STL-Lab/Turbulent-Flow-Net)**
> by Rui Wang, Karthik Kashinath, Mustafa Mustafa, Adrian Albert, Rose Yu —
> *"Towards Physics-informed Deep Learning for Turbulent Flow Prediction"*, KDD 2020.
> The base code (`models/`, `utils/`, `notebooks/`, `run_model.py`, `data_gen.py`) belongs to the
> original authors and is kept here **for personal study and educational purposes only**, to make
> the experiments reproducible. The original repository does not specify an explicit license: all
> rights to the base code remain with the original authors. If you are one of the authors and would
> prefer this material not be redistributed here, please contact me and I will remove it immediately.
>
> Everything under `experiments/`, `tuning/`, and the debug/analysis notebooks in the root
> is **my own work**: hyperparameter tuning experiments, configuration comparisons and result
> analysis, carried out to better understand how Physics-Informed Neural Networks (PINNs)
> work when applied to turbulent flow prediction.

## What I did

I took the original TF-Net architecture (coupling RANS/LES with a U-net, using a
"divergence-free" regularizer to incorporate physical constraints) and ran a series of experiments
to understand how the various hyperparameters affect the balance between physical fidelity and
predictive accuracy:

- **Hyperparameter tuning with Optuna** (`tuning/`): systematic search over learning rate, batch size,
  dropout, and the physics-penalty coefficient (`coef`), with pruning of unpromising trials.
  Results in `tuning/Tuning/optuna_results.csv` and `tuning/Tuning Pro/optuna_results.csv`, plus a
  visualization notebook (`tuning_plot.ipynb`).
- **Configuration comparison** (`experiments/`): full runs with different combinations of
  `coef` (0, 0.001, 0.01, 0.1), dropout, and batch size, to observe the effect of the physics term
  on prediction quality (mass conservation, turbulent kinetic energy spectrum).
- **Analysis and comparison notebook** (`experiments/results_comparison/`): a collection and
  direct comparison of results across the various runs.
- **Debug and exploration notebooks** in the root (`TFNet_debug_notebook_*.ipynb`, `debug.ipynb`,
  `note-60epoch-coef0-0.ipynb`): minor experiments and intermediate checks made during development.

## Dataset

The dataset (`rbc_data.pt`, Rayleigh–Bénard convection simulations) **is not included** in this
repository due to its size — it is available at the link provided by the original authors in their
[repository](https://github.com/Rose-STL-Lab/Turbulent-Flow-Net#dataset).

## Citation

If you use this work, please cite the original paper:

```bibtex
@article{Wang2020TF,
   title={Towards Physics-informed Deep Learning for Turbulent Flow Prediction},
   author={Rui Wang and Karthik Kashinath and Mustafa Mustafa and Adrian Albert and Rose Yu},
   journal={Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining},
   year={2020}
}
```

---

The original authors' README, with installation and setup instructions for the base code,
is available in [`README_original.md`](README_original.md).
