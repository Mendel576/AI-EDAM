# Constraint-Aware Selection of Deep Learning Architectures for Maritime Corrosion Inspection

Code, configuration, data splits and per-run results supporting the article

> Espinoza, J., Orrego, R., Medel, A., Verdugo, I. and Garcés, H. O. *Constraint-Aware Selection of Deep Learning Architectures for Maritime Corrosion Inspection: A Multi-Criteria Decision Framework.* Submitted to *Artificial Intelligence for Engineering Design, Analysis and Manufacturing (AI EDAM)*.

The study formulates architecture selection as a constraint-aware multi-criteria decision. Six segmentation architectures (U-Net, U-Net-R34, DeepLabV3, FPN, Mask R-CNN, YOLOv8n-seg) are trained on three maritime corrosion datasets (66 training runs), measured under one protocol (pooled IoU, end-to-end p95 latency, NVML training energy and CO2e), screened against requirement profiles, and ranked with weighted sum, lexicographic order and TOPSIS. The robustness of each decision is evaluated through the probability of feasibility across seeds, random preference weights, threshold sweeps and cross-domain transfer.

## Repository contents

```
code/                      experiment and decision-analysis code (Python)
  config.yaml              all settings: datasets, models, training, latency protocol, requirement profiles
  fix_runner.py            main pipeline (training, measurement, cross-domain, robustness, analysis)
  decision_analysis.py     feasibility, aggregation rules, P_f, weight sensitivity, transfer
  make_liaci_groups.py     near-duplicate grouping of LIACi video frames (leak-free splits)
  make_qualitative_figure.py   prediction examples (Figure 2) from saved weights
  requirements.txt
AI_EDAM_Resultados_v2/     results used in the article
  model_master_summary_v2.csv   replicate-mean indicators per dataset and architecture
  efficiency_v2.csv             per-run latency, energy, emissions and training time
  metrics_all_v2.csv            per-image metrics of every run
  liaci_groups.csv              LIACi near-duplicate groups (threshold 0.8125, 1,562 groups)
  runs/<dataset>_<model>_<replicate>/  splits.csv, latency_raw.csv, metrics.csv, history.csv, summary.json
  analysis/                     Friedman, Wilcoxon-Holm, bootstrap CIs
  reports/                      Pareto sets, scenario selections, threshold sweeps
  reports/decision/             rule agreement, P_f, weight sensitivity, stability, transfer
  cross_domain/                 models applied to other datasets without retraining
  robustness/                   image-corruption results
paper_figures/             figures of the article and make_figures.py to regenerate them
```

## Datasets (not included)

Download each dataset from its provider and place it under `datasets/` next to `code/`, with the folder names used in `code/config.yaml`:

| Dataset | Source | Folder |
|---|---|---|
| Instance-Corrosion v2 (Original) | Roboflow Universe, https://universe.roboflow.com/cawilcorrosionsegmentation/instance-corrosion/dataset/2 (YOLO format) | `datasets/original` |
| LIACi | Waszak et al. (2023), IEEE Journal of Oceanic Engineering, doi:10.1109/JOE.2022.3219129 | `datasets/LIACi` |
| MaVeCoDD | Chliveros et al. (2021), Mendeley Data, doi:10.17632/ry392rp8cj.1 | `datasets/MaVeCoDD_clean` |

The exact images of every training, validation and test split are listed in `AI_EDAM_Resultados_v2/runs/*/splits.csv`.

## Reproducing the results

Environment used: one NVIDIA A100-SXM4-40GB (Google Colab Pro), Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, Ultralytics 8.4.239, CUDA 13.0.

```bash
pip install -r code/requirements.txt
cd <folder containing code/ and datasets/>
python code/fix_runner.py --config code/config.yaml                    # all stages: groups, training, measurement, cross-domain, robustness, analysis (GPU, about 10 GPU-hours)
python code/fix_runner.py --config code/config.yaml --stages analysis  # decision analysis only, from stored indicators (CPU)
python paper_figures/make_figures.py AI_EDAM_Resultados_v2            # regenerate the figures (CPU)
```

Steps after measurement (feasibility, Pareto, aggregation, robustness and transfer) run on the stored CSV files, so thresholds, weights and decision rules can be changed without retraining. Requirement profiles are defined in the `scenarios` section of `code/config.yaml`.

Trained weights are not included because of their size. `code/LEEME_v2.md` (Spanish) documents the pipeline stages in more detail.

## Notes

- Emissions use 320 g CO2e/kWh and PUE 1.0; both scale all architectures equally and do not change the decisions.
- Latency was measured on a data-centre GPU; absolute values on embedded hardware will differ.

## Citation

If you use this code or these results, please cite the article above (full reference to be added upon publication).

## License

Code is released under the MIT License (see `LICENSE`). The datasets keep the licenses of their providers.
