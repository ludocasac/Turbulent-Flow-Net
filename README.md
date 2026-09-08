# TF-Net: esperimenti personali su Physics-Informed Neural Networks

> ⚠️ **Attribuzione**: questo progetto è basato sul lavoro originale **[Turbulent-Flow-Net](https://github.com/Rose-STL-Lab/Turbulent-Flow-Net)**
> di Rui Wang, Karthik Kashinath, Mustafa Mustafa, Adrian Albert, Rose Yu —
> *"Towards Physics-informed Deep Learning for Turbulent Flow Prediction"*, KDD 2020.
> Il codice base (`models/`, `utils/`, `notebooks/`, `run_model.py`, `data_gen.py`) è degli autori originali
> e viene mantenuto qui **solo a scopo di studio personale e didattico**, per rendere gli esperimenti
> riproducibili. Il repository originale non specifica una licenza esplicita: tutti i diritti sul codice
> base restano degli autori originali. Se sei uno degli autori e preferisci che questo materiale non sia
> ridistribuito qui, contattami e lo rimuovo immediatamente.
>
> Tutto quello che si trova in `experiments/`, `tuning/` e i notebook di debug/analisi nella root
> è **lavoro mio**: esperimenti di hyperparameter tuning, confronto di configurazioni e analisi dei
> risultati, condotti per approfondire il funzionamento delle Physics-Informed Neural Networks (PINN)
> applicate alla predizione di flussi turbolenti.

## Cosa ho fatto io

Ho ripreso l'architettura TF-Net originale (coupling tra RANS/LES e U-net, con regolarizzazione
"divergence-free" per incorporare vincoli fisici) e ho condotto una serie di esperimenti per capire
come i vari iperparametri influenzano l'equilibrio tra fedeltà fisica e accuratezza predittiva:

- **Hyperparameter tuning con Optuna** (`tuning/`): ricerca sistematica su learning rate, batch size,
  dropout e coefficiente di penalizzazione fisica (`coef`), con pruning dei trial poco promettenti.
  Risultati in `tuning/Tuning/optuna_results.csv` e `tuning/Tuning Pro/optuna_results.csv`, più notebook
  di visualizzazione (`tuning_plot.ipynb`).
- **Confronto di configurazioni** (`experiments/`): run complete con diverse combinazioni di
  `coef` (0, 0.001, 0.01, 0.1), dropout e batch size, per osservare l'effetto del termine fisico
  sulla qualità delle predizioni (conservazione della massa, spettro di energia cinetica turbolenta).
- **Notebook di analisi e confronto** (`experiments/results_comparison/`): raccolta e
  confronto diretto dei risultati tra le varie run.
- **Notebook di debug ed esplorazione** nella root (`TFNet_debug_notebook_*.ipynb`, `debug.ipynb`,
  `note-60epoch-coef0-0.ipynb`): esperimenti minori e verifiche intermedie durante lo sviluppo.

## Dataset

Il dataset (`rbc_data.pt`, simulazioni di Rayleigh–Bénard convection) **non è incluso** in questo
repository per motivi di dimensione — è disponibile al link fornito dagli autori originali nel loro
[repository](https://github.com/Rose-STL-Lab/Turbulent-Flow-Net#dataset).

## Citazione

Se usi questo lavoro, cita per favore il paper originale:

```bibtex
@article{Wang2020TF,
   title={Towards Physics-informed Deep Learning for Turbulent Flow Prediction},
   author={Rui Wang and Karthik Kashinath and Mustafa Mustafa and Adrian Albert and Rose Yu},
   journal={Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining},
   year={2020}
}
```

---

Il README originale degli autori, con le istruzioni per l'installazione e l'esecuzione del codice
base, è disponibile in [`README_original.md`](README_original.md).
