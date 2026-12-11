# Marine Nature Mapping (Marint Naturkart): Drone-Based Green LiDAR

Drone-borne green LiDAR random-forest (RF) point-cloud classifiers for **Marint Naturkart** (2025–2027), sites **Raet** and **Runde**.

Scripts train multiclass RF on annotated LAS points (Paul et al. 2025–inspired neighbourhood features) and classify survey LAZ. Production meta RDS: `engine = ranger` (`randomForest` is the script fallback).

Related: [nk-fieldgeo](https://github.com/naturkart-miljodir/nk-fieldgeo), [nkm-niva](https://github.com/Naturkart-miljodir/nkm-niva), [NiN 3.0](https://artsdatabanken.no/naturtyper/natur-i-norge/NIN-3.0-T-C-PE-NA-MB-NA-M).

Share package `MDir_share_01-12-2026`: RF scripts + UAV elevation GeoTIFFs (EPSG:25832). Annotations and survey LAZ live under `MNK_ROOT` on the server (see [Input / Output](#input--output)). Server inventory: [`server_env_report.md`](server_env_report.md) (2026-12-10 10:36 Europe/Oslo).

---

## Requirements / Dependencies

### Hardware (JupyterHub production, inventory 2026-12-10)

| Item | Value |
| ---- | ----- |
| Host | `jupyterhub-1732197739-jupyter-2` (`notebook`) |
| OS | Ubuntu 22.04.1 LTS (kernel Linux 4.18.0-553.el8_10.x86_64) |
| CPU | AMD EPYC 7713; 256 logical processors; scripts default **32** threads (cap ≤ 64) |
| RAM | 527.6 GB total / 319.3 GB available |
| Storage | `projects` mount: 300 T total, 71 T free |

### Execution environment

JupyterHub; `MNK_ROOT` resolved to `…/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart`. Libraries: `R_LIBS_USER=/opt/R` and `/opt/conda/lib/R/library`. Scripts resolve LAZ/annotation paths from candidates when env vars are unset. `ensure_packages()` can install missing CRAN deps from `https://cloud.r-project.org`.

### Software / programming language

- **R 4.2.3** (2023-03-15), platform `x86_64-conda-linux-gnu`
- BLAS/LAPACK: OpenBLAS `/opt/conda/lib/libopenblasp-r0.3.21.so`

### AI tools

**TBD**

### Analysis environment / R packages

Scripts use: `lidR`, `ranger`, `randomForest`, `caret`, `dplyr`, `ggplot2`, `tidyr`, `tibble`, `nabor` or `RANN`, `rlas` (Raet `.lax`).

Installed versions on JupyterHub at inventory (2026-12-10):

| Package | Version |
| ------- | ------- |
| lidR | 4.1.1 |
| rlas | 1.6.2 |
| data.table | 1.14.4 |
| randomForest | 4.7-1.1 |
| caret | 6.0-93 |
| terra | 1.7-29 |
| sf | 1.0-12 |
| dplyr | 1.0.10 |
| ggplot2 | 3.4.0 |
| tidyr | 1.2.1 |
| tibble | 3.1.8 |

`ranger` / `nabor` / `RANN` were not present in the inventory session; both site meta RDS still record **`engine = ranger`** (installed during the RF runs via `ensure_packages()`). **TBD:** `renv.lock`.

---

## Structure

```text
nkm-niva-lidar/
├── R/
│   ├── MNK_RF_classify_Raet_server.R
│   └── MNK_RF_classify_Runde_server.R
├── LICENSE
└── README.md
```

Companion share package `MDir_share_01-12-2026` also holds UAV elevation GeoTIFFs, `collect_mnk_rf_server_env.{R,sh}`, and `server_env_report.md` / `.json` (not all checked into this repo yet).

Server data/outputs: `MNK_ROOT/{Raet,Runde}/Annotation_data/`, survey LAZ, `RF_classification/`. Share has no `config/` or formal data LICENSE yet (**TBD** for LICENSE terms on LAZ/annotations/GeoTIFFs).

---

## Input / Output

### Model settings (both sites)

| Item | Value |
| ---- | ----- |
| Features | `dz_local_min`, `z_percentile`, `plane_residual`, `local_slope`, `planarity`, `linearity`, `sphericity`, `vert_span`, `slab_score`, `frac_below`, `mean_nn_dist`, `intensity_norm` |
| Neighbourhood | k = 40, radius = 3.0 m; Raet `inten_scale` = 2734, Runde = 3991 |
| Classifier | `ranger`, 200 trees, `min.node.size` = 2, permutation importance |
| Balance / hold-out | ≤ 30 000 pts/class; `SEED = 42`; stratified ~20% test (`caret::createDataPartition`) |
| Prediction chunk | 50 000 |

### Raet — `R/MNK_RF_classify_Raet_server.R` (5 classes)

| Code | Name |
| ---: | ---- |
| 2 | land |
| 40 | bottom |
| 41 | water_surface |
| 42 | vegetation |
| 45 | noise |

**Inputs:** `Raet/Annotation_data/{vegetation_annotation,bottom_annotation_merged,land_annotation_merged,noise_annotation_merged,surface_annotation_merged}.las`; wide LAZ `20260630_NIVA_RaMap_H1_25832.laz` (1.92 GB, training neighbours); AOI LAZ `…_AOI.laz` (181.17 MB, prediction).

**Annotation counts** (server header, 2026-12-10): land 226 805; bottom 476 247; water_surface 689 891; vegetation 29 229; noise 891 011; **total 2 313 183**.

**Outputs** → `Raet/RF_classification/`: `raet_rf_multiclass.rds`, `raet_rf_meta.rds`, feature cache, hold-out txt/csv/png, variable importance, `…_AOI_RFclassified.laz` (179.55 MB).

**Hold-out:** Accuracy 0.7613, Kappa 0.7016; macro F1 0.761 (from count CM). Train on wide-cloud neighbourhoods; predict AOI only.

Env: `MNK_ROOT`, `RAET_TRAIN_LAZ`, `RAET_PRED_LAZ`, `RAET_PRED_CHUNK`, `RAET_MAX_TRAIN`, `RAET_NTREE`, `RAET_TRAIN_TILE_M`, `RAET_MAX_LOCAL_REF`, `RAET_SKIP_FEATURES`, `RAET_N_THREADS`.

### Runde — `R/MNK_RF_classify_Runde_server.R` (6 classes)

| Code | Name |
| ---: | ---- |
| 2 | land |
| 39 | soft_bottom |
| 40 | hard_bottom |
| 41 | water_surface |
| 42 | vegetation |
| 45 | noise |

**Inputs:** `Runde/Annotation_data/{Soft_bottom,Hard_bottom,Vegetation,Land,Noise,Water_surface}_annotation.las`; full LAZ `20260827_RundeE_H1_EPSG25832_v2.laz` (1.22 GB). Annotations matched ≤ 2 cm and hard-locked after prediction.

**Annotation counts** (server header, 2026-12-10): land 200 055; soft_bottom 111 943; hard_bottom 320 574; water_surface 457 339; vegetation 668 446; noise 423 788; **total 2 182 145**.

**Outputs** → `Runde/RF_classification/`: `runde_rf_multiclass.rds`, `runde_rf_meta.rds`, feature cache, hold-out txt/csv/png, variable importance, `…_RFclassified.laz` (866.47 MB).

**Hold-out:** Accuracy 0.7611, Kappa 0.7133; macro F1 0.760 (from count CM).

Env: `MNK_ROOT`, `RUNDE_LAZ`, `RUNDE_PRED_CHUNK`, `RUNDE_MAX_TRAIN`, `RUNDE_NTREE`, `RUNDE_N_THREADS`.

---

## Data delivery

- [Dataleveranser — Marint Naturkart](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/)

This share is a technical package (scripts + GeoTIFFs, EPSG:25832). National `nkm-niva` products use EPSG:25833.

**TBD:** whether classified LAZ / hold-out figures belong in formal Dataleveranser packaging.

---

## Installation / Execution

Scripts are independent (any order). Refresh inventory if needed (collector lives in the companion share package):

```bash
cd ~/CPL_NIVA_SeaBee/LiDAR/MarintNaturKart
Rscript collect_mnk_rf_server_env.R
```

```r
Sys.setenv(MNK_ROOT = "/path/to/MarintNaturKart")  # optional
source("R/MNK_RF_classify_Raet_server.R")
source("R/MNK_RF_classify_Runde_server.R")
```

```bash
Rscript R/MNK_RF_classify_Raet_server.R
Rscript R/MNK_RF_classify_Runde_server.R
```

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `*_N_THREADS` | 32 | Threads (cap ≤ 64) |
| `*_PRED_CHUNK` | 50000 | Prediction / kNN chunk size |
| `*_MAX_TRAIN` | 30000 | Max training points per class |
| `*_NTREE` | 200 | Trees |
| `RAET_TRAIN_TILE_M` | 80 | Raet training tile size (m) |
| `RAET_SKIP_FEATURES` | 0 | `1` = reuse Raet feature cache |

Hold-out metrics are stratified random on annotation points. Raet predicts AOI only; Runde classifies the full LAZ in memory.

---

## License / Rights

See the [**LICENSE** file](LICENSE) for more information. Intended **MIT** for code. Data-use terms for LAZ/annotations/GeoTIFFs (**TBD**).
