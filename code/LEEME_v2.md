# Código v2: corrección de los experimentos (AI EDAM)

Esta carpeta reemplaza a `Codigo/` sin modificarla. Los resultados v2 se escriben en
`AI_EDAM_Resultados_v2/`, así que nunca se sobrescribe `AI_EDAM_Resultados/` (v1).

## Cómo correr en Colab (A100)

```bash
# desde la carpeta raíz del proyecto (la que contiene datasets/, AI_EDAM_Resultados/ y Codigo_v2/)
%cd /content/drive/MyDrive/<ruta>/New
!pip install -q -r Codigo_v2/requirements.txt

# 0) prueba rápida (1 época, subconjuntos mínimos; ~10 min en GPU)
!python Codigo_v2/fix_runner.py --config Codigo_v2/config.yaml --smoke-test

# 1) corrida real, por partes (es reanudable: si Colab se corta, se vuelve a lanzar el mismo comando)
!python Codigo_v2/fix_runner.py --config Codigo_v2/config.yaml --stages groups
!python Codigo_v2/fix_runner.py --config Codigo_v2/config.yaml --stages reuse train --only original
!python Codigo_v2/fix_runner.py --config Codigo_v2/config.yaml --stages train --only mavecodd
!python Codigo_v2/fix_runner.py --config Codigo_v2/config.yaml --stages train --only liaci
!python Codigo_v2/fix_runner.py --config Codigo_v2/config.yaml --stages cross analysis
```

Revisa la salida de la etapa `groups`. Si el grupo más grande supera el 15 % de las
imágenes, sube `groups_threshold` (por ejemplo a 0.93), borra `datasets/LIACi/liaci_groups.csv`
y repite la etapa.

`ai_edam_master.py` hace la corrida completa desde cero con el mismo código; solo hace
falta si quieren rehacer todo.

## Qué corre y cuánto tarda (A100, estimado a partir de los tiempos de v1)

Todo se reentrena con el código corregido, para que la energía se mida igual en todas las corridas (`reuse_v1: {}`).

| Bloque | Qué | Tiempo aprox. |
|---|---|---|
| groups | agrupación de casi-duplicados de LIACi (el umbral se ajusta solo) | ~5 min |
| train | Original × 6 modelos × 3 semillas | ~4,5–5 h |
| train | LIACi × 6 modelos × 3 semillas (split agrupado) | ~4 h |
| train | MaVeCoDD × 6 modelos × 5 folds | ~1,3 h |
| cross | todas las arquitecturas evaluadas en los otros datasets | ~40 min |
| robust | 6 corrupciones × 2 severidades, 6 modelos, Original, todas las semillas | ~20 min |
| analysis | tablas, estadística, Pareto, escenarios y análisis de decisión | ~1 min |

Total: unas 11 h de A100.

## Lo que queda guardado para no tener que volver a correr nada

- Pesos de los 54 modelos (`checkpoints/`, `yolo_*/runs/.../best.pt`).
- Métricas por imagen (`runs/*/metrics.csv`) y listas exactas de train/val/test (`runs/*/splits.csv`).
- Latencias crudas cuadro a cuadro (`runs/*/latency_raw.csv`): cualquier estadístico se puede recalcular después.
- Energía de entrenamiento e inferencia, memoria GPU e historial de entrenamiento.
- Robustez por imagen (`robustness/`) y evaluación entre datasets por imagen (`cross_domain/`).

Las decisiones (umbrales, pesos, reglas) se recalculan solo con CPU y en segundos:
`python decision_analysis.py --config config.yaml --out AI_EDAM_Resultados_v2`

## Cambios por archivo

| Archivo | Cambio | Problema v1 que corrige |
|---|---|---|
| `performance_benchmark.py` | Protocolo único de latencia para los 5 modelos: extremo a extremo (frame RGB en memoria → máscara binaria en memoria) y solo-red; batch 1, FP32, warm-up, sincronización CUDA, 100 frames reales × 3 repeticiones; media, p50, p95, p99 y FPS. | Latencias medidas de forma distinta para cada modelo (tensor aleatorio vs. `predict(ruta)` con lectura de disco). |
| `energy_benchmark.py` | `EnergyMeter`: contador de energía NVML (mJ) durante todo el entrenamiento y la inferencia, con muestreo de potencia como respaldo; informa el método usado. | Energía = potencia de inferencia × tiempo de entrenamiento, o 150 W fijos para Mask R-CNN/YOLO. |
| `metrics.py` | Imágenes sin corrosión: IoU = 1 si la predicción también está vacía y 0 si hay falsa alarma; recall/FNR = NaN. Se agregan `gt_empty`, `false_alarm` y `pooled_metrics` (IoU micro). | IoU forzado a 0 en el 88 % de LIACi. |
| `dataset_adapters.py` | Split agrupado (`groups_csv`) y k-fold agrupado (`cv_folds`). Sin grupos, el split es idéntico al de v1. | Fuga de frames casi idénticos en LIACi; test de 12 imágenes en MaVeCoDD. |
| `make_liaci_groups.py` (nuevo) | Agrupa frames casi duplicados (ResNet50 ImageNet, coseno ≥ 0,90, el corte que usan los autores de LIACi) por componentes conexas. | Los nombres de LIACi no traen el video de origen ni están en orden temporal. |
| `yolov8_adapter.py` | `seed` y `deterministic`; AdamW, lr 1e-4, weight decay 1e-4, patience 8; máscaras devueltas al frame original quitando el letterbox; energía NVML. | Las 3 semillas eran idénticas (seed=0); `optimizer=auto` (lr 0,01); posible desalineación de máscaras. |
| `maskrcnn_adapter.py` | Pérdida de validación, early stopping y mejor checkpoint; reconstrucción sin descarga de pesos y compatible con FrozenBatchNorm. | Sin validación; el historial guardaba la pérdida de entrenamiento como validación; se usaba la última época. |
| `benchmark_v2.py` | Energía de entrenamiento con NVML; DataLoader con semilla; registra parámetros y épocas efectivas. | Proxy de energía. |
| `models.py` | `weights_backbone=None` al reconstruir modelos (sin descargas); `unet_r34` opcional (U-Net con encoder ResNet34 preentrenado). | La U-Net propia parte de cero y los demás modelos de pesos preentrenados (asimetría; decisión de los autores). |
| `analysis.py` | Métricas por corrida (pooled) con media ± DE entre réplicas; tests imagen a imagen solo en imágenes con corrosión; Wilcoxon con corrección de Holm y tamaño de efecto (rank-biserial). | Sin corrección por comparaciones múltiples; sesgo por imágenes vacías. |
| `scenario_recommendation.py` | Escenarios desde `config.yaml`: restricciones duras → conjunto factible → utilidad normalizada solo sobre los factibles. Agrega barrido de sensibilidad (L_max × Q_min). | Umbrales fijos en el código, p50 de latencias no comparables y FPN elegido en todos los escenarios. |
| `pareto_analysis.py` | Pareto sobre IoU pooled, latencia p95 extremo a extremo y CO₂ medido; indica qué modelo domina a cuál. | Mezclaba métricas no comparables. |
| `fix_runner.py` (nuevo) | Corre solo lo necesario, por etapas y de forma reanudable. | |
| `decision_analysis.py` (nuevo) | Probabilidad de factibilidad entre réplicas, comparación de reglas de decisión (suma ponderada, lexicográfica, TOPSIS), sensibilidad a los pesos, estabilidad entre réplicas y transferencia de la decisión entre datasets. Solo CPU. | El método de decisión era una suma ponderada sin análisis de robustez. |
| `ai_edam_master.py` | Corrida completa v2 usando las mismas etapas. | |
| `config.yaml` | Secciones `yolo`, `maskrcnn`, `latency`, `scenarios` y `fix_plan`; LIACi con `groups_csv`; MaVeCoDD con `cv_folds: 5` y ruta `MaVeCoDD_clean`. | |

## Salidas principales (`AI_EDAM_Resultados_v2/`)

- `model_master_summary_v2.csv`: una fila por dataset × modelo con calidad pooled (media/DE), latencia extremo a extremo y solo-red, energía y CO₂, y número de parámetros.
- `analysis/wilcoxon_holm.csv`, `friedman.csv`, `run_level_summary.csv`, `bootstrap_ci_nonempty.csv`
- `reports/pareto_<ds>.csv`, `scenarios_<ds>.csv`, `scenarios_<ds>_feasibility.csv`, `selection_sensitivity_<ds>.csv`
- `cross_domain/cross_domain_summary.csv`, `figures/fig_pareto_<ds>.pdf`, `environment.json` (versiones de GPU y librerías, para la sección 3)
- `runs/<dataset>_<modelo>_<réplica>/`: métricas, resumen e historial de cada corrida.
