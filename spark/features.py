"""Spark job 2 (outline step 12): pixel table -> per-pixel features.  Fast version.

Spark splits the image into rows of pixels (groupBy row); for each row, NumPy builds a small
(date x band x column) cube and computes everything exactly, the same way notebook 01 does:

1. Fog test: per pixel, blue (B02) far above its own clear-sky median (median + K x robust SD)
   is treated as fog the SCL missed and dropped.  Fog removals are logged per date.
2. 20 named spectral indices, plus 29 band-pair normalized differences (skip with --no-band-pairs).
3. Per pixel and period: median, seasonal range (p90 - p10), SD and trend (per year) of every index.
   Periods: all (2017-2026), early (2017-2020), late (2023-2026).

Output: gs://BUCKET/features/period={all,early,late}/  and  gs://BUCKET/meta/cleaning_log_fog/
Usage: gcloud dataproc jobs submit pyspark features.py ... -- --bucket=gs://YOUR_BUCKET
"""
import argparse, itertools, warnings
import numpy as np, pandas as pd
from pyspark.sql import SparkSession, functions as F, types as T

p = argparse.ArgumentParser()
p.add_argument("--bucket", required=True)
p.add_argument("--pixels", default="pixels")
p.add_argument("--out", default="features")
p.add_argument("--fog-k", type=float, default=3.0)
p.add_argument("--min-obs", type=int, default=10)
p.add_argument("--no-band-pairs", action="store_true", help="skip the 29 band-pair indices")
a = p.parse_args()

BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
BI = {b: i for i, b in enumerate(BANDS)}
NAMED = ["NDVI", "NDRE1", "RE_slope", "S2REP", "GNDVI", "EVI", "SAVI", "MSAVI", "NDWI", "NDMI", "NBR",
         "NDBI", "BSI", "CI_crust", "BSCI", "CRI1", "red_green", "red_blue", "SWIR_ratio", "brightness"]
PAIRS = []
if not a.no_band_pairs:
    PB = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
    ALREADY = [{"B04", "B8A"}, {"B05", "B8A"}, {"B05", "B07"}, {"B03", "B8A"}, {"B8A", "B11"}, {"B8A", "B12"}, {"B02", "B04"}]
    PAIRS = [(x, y) for x, y in itertools.combinations(PB, 2) if {x, y} not in ALREADY]
INDEX_NAMES = NAMED + [f"ND_{x}_{y}" for x, y in PAIRS]
STATS = ["med", "range", "sd", "trend"]
FEATS = [f"{k}_{s}" for k in INDEX_NAMES for s in STATS]
PERIODS = {"all": (2000, 2100), "early": (2000, 2020), "late": (2023, 2100)}
FOG_K, MIN_OBS = a.fog_k, a.min_obs
print(len(INDEX_NAMES), "indices,", len(FEATS), "features per pixel and period")


def nd(x, y):
    return (x - y) / (x + y + 1e-6)


def indices(cube):
    """cube: (T, band, C) reflectance with NaN where masked -> dict name -> (T, C)"""
    b = {k: cube[:, i, :] for k, i in BI.items()}
    blue, green, red, re1, re2, re3 = b["B02"], b["B03"], b["B04"], b["B05"], b["B06"], b["B07"]
    nir, sw1, sw2 = b["B8A"], b["B11"], b["B12"]
    out = {
        "NDVI": nd(nir, red), "NDRE1": nd(nir, re1), "RE_slope": nd(re3, re1),
        "S2REP": 705 + 35 * ((red + re3) / 2 - re1) / (re2 - re1 + 1e-6),
        "GNDVI": nd(nir, green), "EVI": 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1),
        "SAVI": 1.5 * (nir - red) / (nir + red + 0.5),
        "MSAVI": (2 * nir + 1 - np.sqrt(np.maximum((2 * nir + 1) ** 2 - 8 * (nir - red), 0))) / 2,
        "NDWI": nd(green, nir), "NDMI": nd(nir, sw1), "NBR": nd(nir, sw2), "NDBI": nd(sw1, nir),
        "BSI": nd(sw1 + red, nir + blue), "CI_crust": 1 - nd(red, blue),
        "BSCI": (1 - 2 * np.abs(red - green)) / ((green + red + nir) / 3 + 1e-6),
        "CRI1": 1 / (blue + 1e-3) - 1 / (green + 1e-3), "red_green": red / (green + 1e-6),
        "red_blue": red / (blue + 1e-6), "SWIR_ratio": sw1 / (sw2 + 1e-6),
        "brightness": (blue + green + red + nir + sw1 + sw2) / 6,
    }
    for x, y in PAIRS:
        out[f"ND_{x}_{y}"] = nd(b[x], b[y])
    return out


def row_cube(pdf):
    """one image row -> dates, cols, cube (T, band, C) with NaN gaps, fog mask (T, C)"""
    dates = np.sort(pdf["date"].unique())
    cols = np.sort(pdf["col"].unique())
    di = np.searchsorted(dates, pdf["date"].values)
    ci = np.searchsorted(cols, pdf["col"].values)
    cube = np.full((len(dates), len(BANDS), len(cols)), np.nan, np.float32)
    vals = pdf[BANDS].to_numpy(np.float32) / 1e4
    cube[di, :, ci] = vals
    blue = cube[:, 0, :]
    med = np.nanmedian(blue, 0)
    mad = np.nanmedian(np.abs(blue - med), 0) * 1.4826 * 1e4
    fog = blue * 1e4 > med * 1e4 + FOG_K * np.maximum(mad, 50)
    cube[np.broadcast_to(fog[:, None, :], cube.shape)] = np.nan
    return dates, cols, cube, fog


def features_for_row(pdf):
    warnings.filterwarnings("ignore")
    if pdf.empty:
        return pd.DataFrame(columns=["period", "row", "col", "n_clear"] + FEATS)
    dates, cols, cube, _ = row_cube(pdf)
    dt = pd.to_datetime(dates)
    years = ((dt - pd.Timestamp("2017-01-01")).days / 365.25).values.astype(np.float32)
    idx = indices(cube)
    clear = ~np.isnan(cube[:, 0, :])
    out = []
    for period, (y0, y1) in PERIODS.items():
        m = (dt.year >= y0) & (dt.year <= y1)
        if m.sum() == 0:
            continue
        n = clear[m].sum(0)
        res = {"period": period, "row": int(pdf["row"].iloc[0]), "col": cols.astype("int32"), "n_clear": n.astype("int32")}
        t = years[m][:, None]
        for k, x in idx.items():
            x = x[m].astype(np.float32)
            x[~np.isfinite(x)] = np.nan
            p10, p50, p90 = np.nanpercentile(x, [10, 50, 90], axis=0)
            v = ~np.isnan(x); nv = v.sum(0)
            tbar = np.where(v, t, 0).sum(0) / np.maximum(nv, 1)
            xbar = np.nansum(x, 0) / np.maximum(nv, 1)
            dtt = np.where(v, t - tbar, 0)
            den = (dtt ** 2).sum(0)
            trend = np.nansum(dtt * (np.nan_to_num(x) - xbar), 0) / np.where(den > 0, den, np.nan)
            trend[nv < 10] = np.nan
            res[f"{k}_med"] = p50; res[f"{k}_range"] = p90 - p10
            res[f"{k}_sd"] = np.nanstd(x, 0); res[f"{k}_trend"] = trend
        d = pd.DataFrame(res)
        out.append(d[d.n_clear >= MIN_OBS])
    df = pd.concat(out) if out else pd.DataFrame(columns=["period", "row", "col", "n_clear"] + FEATS)
    df[FEATS] = df[FEATS].astype("float32")
    return df[["period", "row", "col", "n_clear"] + FEATS]


def fog_for_row(pdf):
    if pdf.empty:
        return pd.DataFrame({"date": [], "scl_clear": [], "fog_removed": []})
    dates, _, cube, fog = row_cube(pdf)
    present = ~np.isnan(cube[:, 1, :])            # green is untouched by the fog mask only where not fog
    scl_clear = (present | fog).sum(1)
    return pd.DataFrame({"date": dates, "scl_clear": scl_clear.astype("int64"), "fog_removed": fog.sum(1).astype("int64")})


spark = SparkSession.builder.appName("lichen-features").getOrCreate()
spark.conf.set("spark.sql.shuffle.partitions", "200")
px = spark.read.parquet(f"{a.bucket}/{a.pixels}").select("row", "col", "date", *BANDS)

schema = T.StructType([T.StructField("period", T.StringType()), T.StructField("row", T.IntegerType()),
                       T.StructField("col", T.IntegerType()), T.StructField("n_clear", T.IntegerType())]
                      + [T.StructField(f, T.FloatType()) for f in FEATS])
feat = px.groupBy("row").applyInPandas(features_for_row, schema=schema)
feat.write.mode("overwrite").partitionBy("period").parquet(f"{a.bucket}/{a.out}")
print("features written")

fog_schema = "date string, scl_clear long, fog_removed long"
fog = px.groupBy("row").applyInPandas(fog_for_row, schema=fog_schema)
(fog.groupBy("date").agg(F.sum("scl_clear").alias("scl_clear"), F.sum("fog_removed").alias("fog_removed"))
    .orderBy("date").coalesce(1).write.mode("overwrite").option("header", True)
    .csv(f"{a.bucket}/meta/cleaning_log_fog"))
print("fog log written")
spark.stop()
