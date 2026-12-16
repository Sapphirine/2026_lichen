# Mapping Lichen Loss in the Namib Desert From Space

The goal of this project is to map the lichen fields of Namibia's Central Namib Desert from satellite imagery: where they are today, where they have been lost, and where they should grow. Lichen fields are slow-growing, fog-dependent soil crusts that take decades to recover after being driven over, and no map of them exists at satellite resolution.

The pipeline processes nine years of Sentinel-2 imagery (2017–2026, about 229 million pixel-dates) with Apache Spark on Google Cloud Dataproc, detects lichen fields with a gradient-boosting classifier (ROC-AUC 0.99 under spatial cross-validation, against 0.74 for NDVI), corrects sensor drift before measuring change, and flags "was-here" candidates: ground that suits lichen but has little today. An LLM layer turns published papers into verified study-site coordinates, and an interactive app goes from a paper or a coordinate to four maps.

This project is also the pilot for a 2027 Fulbright study at the Gobabeb – Namib Research Institute, Namibia.

## EECS E6893 Big Data Analytics, Fall 2026 (Prof. Ching-Yung Lin)

## Links

- **Live app (Hugging Face Space):** https://huggingface.co/spaces/e3506110/namib-lichen-explorer
- **Video:** [Watch Presentation](https://www.youtube.com/watch?v=q1hI7jz1yOE)
- **Demo:** [Watch Demo](https://youtu.be/La3jEFYUtRE)
- **Report:** [`report/et2833_Final_Paper.pdf`](report/et2833_Final_Paper.pdf)
- **Slides:** [`et2833_E6893_Final_Presentation.pdf`](slides/et2833_E6893_Final_Presentation.pdf)

---

## Project Structure

```text
e6893_lichen/
├── README.md
├── .gitignore
├── spark/                                  Distributed jobs (Google Cloud Dataproc 2.2)
│   ├── ingest_scenes.py                    STAC search, 20 m grid, offset fix, SCL mask, per-scene cleaning log
│   ├── features.py                         Fog test + 49 indices × 4 temporal stats per pixel (applyInPandas + NumPy)
│   ├── kmeans.py                           Spark MLlib K-means baseline
│   └── archive/
│       └── features_percentile_approx.py   First version of features.py (Spark percentile_approx); too slow, replaced
├── notebooks/                              Google Colab, run in order
│   ├── 01_features_and_index_ranking.ipynb Pilot: feature ranking, spatial CV, permutation importance,
│   │                                       3 km block test and feature-group ablation
│   ├── 02_tile_maps.ipynb                  Study area: chronological test, change detection, suitability and
│   │                                       was-here maps; saves the two models and d3_grid.json
│   ├── 03_gpu_benchmark.ipynb              Numba CUDA index kernel vs NumPy, Amdahl's law
│   ├── 04_llm_label_extraction.ipynb       LLM site extraction on 13 papers (GPT-4o mini and Qwen2.5-7B)
│   ├── 04b_extraction_benchmark.ipynb      Scores extraction against 25 verified sites, Namibia filter, map
│   └── 05_lichen_app.ipynb                 Development version of the app (Colab)
├── data/                                   Working folder for the notebooks (see data/README.md)
│   ├── lichen.geojson, bare.geojson, box.geojson    Hand-drawn labels (24 lichen, 7 bare) and the pilot box
│   ├── results_0*.json, *.csv              Saved results from each notebook
│   ├── fig_*.png                           Figures used in the report
│   └── papers/                             Benchmark PDFs (not included; list in papers/README.md)
├── app/                                    Deployed app (Hugging Face Space)
│   ├── app.py                              Gradio app: paper → sites → maps
│   ├── requirements.txt
│   ├── README.md                           Space settings (SDK, version)
│   ├── namibia.geojson                     Namibia outline (Natural Earth 1:50m) for the location check
│   ├── model_lichen.joblib                 Trained lichen-field classifier (from notebook 02)
│   └── model_suit.joblib                   Trained habitat-suitability classifier (from notebook 02)
├── website/                                Website that embeds the app
│   ├── index.html                          User Guide / Output / Process tabs + embedded app
│   └── images/
├── d3/                                     D3.js scrolling story page
│   ├── index.html
│   └── d3_grid.json                        Written by notebook 02
└── report/
    └── et2833_Final_Paper.pdf             Final report (IEEE format)
```

Not included: the Parquet pixel and feature tables (5.8 GiB, kept in Google Cloud Storage), large working files that the notebooks regenerate, and the benchmark papers (publishers' copyrighted PDFs; see `data/papers/README.md`). The two trained models are small and are included in `app/`.

---

## Setup Instructions

**You need:** a Google Cloud project with billing (Dataproc, Cloud Storage), Google Colab (T4 GPU for notebooks 03 and 04), and an OpenAI API key for the paper step, stored as the Colab secret `OpenAI_API` or the Hugging Face secret `OPENAI_API_KEY`. The satellite and elevation data are public (Microsoft Planetary Computer); no account is needed.

**Google Cloud (Cloud Shell):** create a bucket and a Dataproc cluster with the Python packages installed. The Cloud NAT lines are only needed if your organization blocks external IPs on VMs, as Columbia's does.

```bash
PROJECT=<your-project-id>; REGION=us-east1; BUCKET=gs://${PROJECT}-lichen
gcloud config set project $PROJECT
gsutil mb -l $REGION $BUCKET

# only if external IPs are blocked
gcloud compute routers create lichen-router --network=default --region=$REGION
gcloud compute routers nats create lichen-nat --router=lichen-router --region=$REGION --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
gcloud compute networks subnets update default --region=$REGION --enable-private-ip-google-access

gcloud dataproc clusters create lichen --region=$REGION --image-version=2.2-debian12 \
  --master-machine-type=n2-standard-4 --worker-machine-type=n2-standard-4 --num-workers=2 \
  --properties='^#^dataproc:pip.packages=planetary-computer==1.0.0,pystac-client==0.8.5,rasterio==1.4.3,pyproj==3.7.1' \
  --max-idle=60m
gsutil cp spark/*.py $BUCKET/jobs/
```

---

## How To Run the Pipeline

### Step 1: Spark jobs (Dataproc)

Run in order. Each job reads from and writes to the bucket.

```bash
# 1. ingest: 20 x 20 km around Gobabeb (half-width 10 km), up to 2 scenes per month, 2017-2026
gcloud dataproc jobs submit pyspark $BUCKET/jobs/ingest_scenes.py --cluster=lichen --region=$REGION \
  -- --bucket=$BUCKET --half-km=10 --per-month=2

# 2. features: 49 indices x 4 temporal statistics, for the all / early / late periods
gcloud dataproc jobs submit pyspark $BUCKET/jobs/features.py --cluster=lichen --region=$REGION \
  -- --bucket=$BUCKET

# 3. K-means baseline
gcloud dataproc jobs submit pyspark $BUCKET/jobs/kmeans.py --cluster=lichen --region=$REGION \
  -- --bucket=$BUCKET --k=6
```

The first version of the features job, kept in `spark/archive/features_percentile_approx.py`, used Spark's `percentile_approx` and was cancelled after more than 50,137 vCPU-seconds; the current `features.py` groups pixels by image row and computes exact percentiles with NumPy.

`features.py` also accepts `--fog-k` (fog-test threshold, default 3.0), `--min-obs` (minimum clear observations per pixel, default 10) and `--no-band-pairs` (skip the 29 band-pair indices). Add `--async` to any job to return to the prompt while it runs.

| Job | Output in the bucket | Time | vCPU-seconds |
|---|---|---|---|
| `ingest_scenes.py` | `pixels/` (3.54 GiB), `meta/cleaning_log_*` | 7 min 46 s | 3,482 |
| `features.py` | `features/period={all,early,late}/` (2.24 GiB) | 62 min | 29,664 |
| `kmeans.py` | `meta/kmeans_profiles` | 6 min 46 s | 3,081 |

YARN progress shows 0.1 for the whole time a job runs; check `gcloud dataproc jobs describe <JOB_ID>` instead.

When finished, delete the cluster and the NAT so they stop costing money:

```bash
gcloud dataproc clusters delete lichen --region=$REGION --quiet
gcloud compute routers delete lichen-router --region=$REGION --quiet
```

### Step 2: Notebooks (Colab)

Upload this whole `e6893_lichen` folder to the top of your Google Drive (`MyDrive/e6893_lichen`), give your Colab Google account read access to the bucket, then run the notebooks in order. Each starts by mounting Google Drive and uses `MyDrive/e6893_lichen/data` as its working folder.

1. **01:** pilot feature ranking and robustness tests (spatial CV, permutation importance; section 13b: 3 km blocks and ablation).
2. **02 (`02_tile_maps`):** study-area models and maps. It saves `d3_grid.json` for the story page, and `model_lichen.joblib` and `model_suit.joblib` to Drive, which the app needs.
3. **03:** GPU benchmark (needs a GPU runtime; uses the pilot cube saved by notebook 01).
4. **04, then 04b:** LLM extraction on the papers in `data/papers/`, then the benchmark. 04 takes about 30 minutes for both models and saves after every paper, so it can resume after a disconnect.

The benchmark papers go in `data/papers/`; the list of file names is in `data/papers/README.md`. Everything each notebook reads and writes is described in `data/README.md`.

### Step 3: Run the app

**Hosted:** open the Hugging Face link above.

**Locally**, from the `app` folder (the two model files are already there):

```bash
pip install gradio plotly -r requirements.txt
export OPENAI_API_KEY=<your key>          # Windows: set OPENAI_API_KEY=<your key>
python app.py
```

Then open http://127.0.0.1:7860.

**To deploy your own Space:** create a Gradio Space and upload the six files in `app/`. Hosting a Gradio Space requires a Hugging Face PRO account. Keep `scikit-learn==1.6.1` in `requirements.txt` (the version that saved the models).

### Step 4: Website and story page

```bash
cd website        # or: cd d3
python -m http.server 8000
```

Then open http://localhost:8000. The app address is set in the `SPACE_URL` line near the bottom of `website/index.html`.

---

## Example Usage

1. Open the app (Hugging Face link, or the website).
2. **From coordinates:** go to **2 · Map an area**, keep the default point (−23.0564, 14.6345, the study site of Hinchliffe et al. 2017), a 3 km square and 18 scenes, and select **Make maps**.
3. Read the summary (areas of likely lichen, highly suitable ground and was-here candidates), then switch between the four map tabs: **True colour**, **Lichen-field probability**, **Habitat suitability** and **Was-here over current lichen**.
4. Hover over any map to read the latitude, longitude, lichen probability and suitability of a pixel.
5. **From a paper:** go to **1 · From a paper**, keep the example URL (https://pmc.ncbi.nlm.nih.gov/articles/PMC5663711/) or upload a PDF, and select **Extract sites**. The table lists each site with its quote, converted coordinates and whether it is in Namibia. Choose a Namibian site and select **Use this site in tab 2**.
6. Points outside Namibia are refused, because the models were trained only on Central Namib labels.

A new area takes a few minutes (most of it downloading images); repeated areas load from the cache.

---

## Reproducing the Main Results

| Result | Value | Where |
|---|---|---|
| Single-feature ROC-AUC, best (brightness) vs NDVI | 0.899 vs 0.760 | Notebook 01 |
| Spatial CV (1 km blocks): NDVI / top 5 / all features | 0.740 / 0.935 / 0.990 | Notebook 01 |
| Spatial CV with 3 km blocks: NDVI / all features | 0.717 / 0.982 | Notebook 01, section 13b |
| Ablation: red edge only / SWIR only / without brightness and BSCI | 0.984 / 0.980 / 0.987 | Notebook 01, section 13b |
| Chronological test (train ≤2020, test ≥2023): NDVI vs all 98 features | 0.723 vs 0.935 | Notebook 02 (`02_tile_maps`) |
| Candidate loss before / after normalization | 17.36 → 4.68 km² | Notebook 02 (`02_tile_maps`) |
| Habitat suitability ROC-AUC (without location) | 0.886 | Notebook 02 (`02_tile_maps`) |
| Was-here candidates | 29.31 km² | Notebook 02 (`02_tile_maps`) |
| K-means silhouette (k = 4 / 6 / 8); max lichen share per cluster | 0.354 / 0.403 / 0.337; 11% | Spark `kmeans.py` |
| GPU speedup: kernel / with transfers / whole pipeline (Amdahl) | 76.4× / 6.5× / 1.002× | Notebook 03 |
| LLM extraction, GPT-4o mini with code conversion: recall, precision | 88%, 100% (25 sites, 13 papers) | Notebooks 04, 04b |

---

## System Structure

```text
Microsoft Planetary Computer (Sentinel-2 L2A 2017–2026, Copernicus DEM)
        |
        v
spark/ingest_scenes.py   (Dataproc)
  - 239 scenes onto a 20 m grid, 2022 offset correction
  - SCL cloud mask + pixel-relative fog test, cleaning log
        |
        v
spark/features.py   (Dataproc)
  - 49 spectral indices × median, range, SD, trend = 196 features per period
        |                                   |
        v                                   v
Google Cloud Storage (Parquet)        spark/kmeans.py (MLlib, unsupervised baseline)
        |
        v
Colab notebooks 01–03
  - feature ranking, spatial and chronological validation, ablation
  - pseudo-invariant normalization + pooled change model
  - habitat suitability + was-here, GPU benchmark
  - saves model_lichen.joblib, model_suit.joblib
        |
        v
app/app.py   (Gradio on Hugging Face Spaces)
  +-- Tab 1: paper URL/PDF -> LLM sites with quotes (notebook 04 method)
  |          -> quote check -> coordinates converted in code -> Namibia filter
  +-- Tab 2: point + square size + scene count
             -> download scenes + DEM -> same 98 features -> both models
             -> four interactive maps in tabs, hover read-out, cache
        |
        v
website/index.html (embeds the app)        d3/index.html (D3.js)
```

---

## Data Sources

- **Sentinel-2 Level-2A**, European Space Agency (Copernicus), via the Microsoft Planetary Computer.
- **Copernicus DEM GLO-30**, European Space Agency, via the Microsoft Planetary Computer.
- **Namibia outline:** Natural Earth 1:50m Admin 0 Countries.
- **Reference labels:** hand-drawn polygons around published field sites (10,834 lichen and 145,340 bare-gravel pixels in 107 blocks of 1 km).
- **Example study site:** G. Hinchliffe et al., "Advanced photogrammetry to assess lichen colonization in the hyper-arid Namib Desert," *Frontiers in Microbiology* 8:2083, 2017.
