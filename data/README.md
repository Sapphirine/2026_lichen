# data/

The project's working folder. In Google Drive it lives at `MyDrive/e6893_lichen/data`, and every notebook reads from and writes to it (the `WORK` path at the top of each notebook). The files are kept in one flat folder because the notebooks refer to them by name.

Only the small files below are in the repository. Large working files (the pilot scene cube `cube_pilot.npy`, about 1 GB, and its clear-sky mask `clear_pilot.npy`, which notebook 01 saves for notebook 03; feature tables `*.parquet`, map rasters `*.tif`) and the paper PDFs are regenerated or downloaded by the notebooks and are excluded by `.gitignore`.

## Labels (hand-drawn, used by notebooks 01 and 02)

| File | Contents |
|---|---|
| `lichen.geojson` | 24 lichen-field polygons |
| `bare.geojson` | 7 bare-gravel polygons |
| `box.geojson` | The 10 × 10 km pilot box |

## Results

| File | Notebook | Contents |
|---|---|---|
| `dates_pilot.csv` | 01 | Acquisition dates of the 224 pilot scenes |
| `cleaning_log_pilot.csv` | 01 | Pixels kept and removed by the cloud mask and fog test, per pilot scene |
| `results_01.json` | 01 | Pilot summary: scenes, pixels kept, label counts, NDVI and best-feature AUC, spatial-CV AUCs |
| `index_ranking.csv` | 01 | ROC-AUC of every feature with 90% block-bootstrap intervals |
| `block_size_test.csv` | 01 | Spatial CV with 1 km vs 3 km blocks |
| `ablation.csv` | 01 | Spatial CV with groups of features left out |
| `results_02.json` | 02 | Study area: chronological AUCs, loss area, suitability AUC, was-here area |
| `results_03.json` | 03 | GPU timings, speedups and Amdahl's-law limit |
| `extraction_results_all.csv` | 04 | Every site extracted from the 13 papers by both models |
| `extract_local_log.csv`, `extract_remote_log.csv` | 04 | Time and tokens per LLM call |
| `gold_sites.csv` | 04b | Answer key: 25 verified sites |
| `extraction_benchmark.csv` | 04b | Recall, precision and error per model and coordinate method |
| `extraction_benchmark_by_paper.csv` | 04b | The same, per paper |

## Figures

| File | Notebook | Shows |
|---|---|---|
| `fig_index_ranking.png` | 01 | Top 15 features by ROC-AUC, with the NDVI line |
| `fig_importance.png` | 01 | Permutation importance |
| `fig_lichen_prob.png` | 01 | Median true colour and lichen probability (pilot) |
| `fig_removed_by_month.png` | 02 | Pixel-dates removed by the cloud mask and fog test, per month |
| `fig_loss_map.png` | 02 | Lichen probability early, late and the change (single-period model) |
| `fig_loss_before_after.png` | 02 | Change map before and after normalization |
| `fig_was_here.png` | 02 | Habitat suitability and was-here candidates |
| `fig_kmeans.png` | 02 | K-means clusters |
| `fig_gpu_scaling.png` | 03 | GPU vs CPU time by problem size |
| `fig_extraction_sites.png` | 04b | Extracted vs verified study sites, with a Central Namib inset |

## papers/

Put the benchmark PDFs here for notebooks 04 and 04b (not in the repository: they are the publishers' copyrighted files). See `papers/README.md` for the list and file names.
