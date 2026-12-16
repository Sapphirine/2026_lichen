"""Pixel table to per-pixel features.

1) fog test: per pixel, blue (B02) far above its own clear-sky median (median + K x robust SD)
   is treated as fog the SCL missed and dropped.  Fog removals are logged per date.
2) ~20 named spectral indices plus 29 band-pair normalized differences per pixel and date
3) Per pixel and period: median, seasonal range (p90 - p10), SD and trend (per year)
   of every index.  Periods: all (2017-2026), early (2017-2020), late (2023-2026);
   early vs late is what the loss map and the chronological test use.
"""
import argparse
from pyspark.sql import SparkSession, functions as F, Window

p = argparse.ArgumentParser()
p.add_argument("--bucket", required=True)
p.add_argument("--pixels", default="pixels")
p.add_argument("--out", default="features")
p.add_argument("--fog-k", type=float, default=3.0)
p.add_argument("--min-obs", type=int, default=10)
p.add_argument("--no-band-pairs", action="store_true", help="skip the 29 extra band-pair indices")
a = p.parse_args()

spark = SparkSession.builder.appName("lichen-features").getOrCreate()
px = spark.read.parquet(f"{a.bucket}/{a.pixels}")

# 1) fog test
med = px.groupBy("row", "col").agg(F.percentile_approx("B02", 0.5, 200).alias("b2_med"))
px = px.join(med, ["row", "col"])
mad = px.groupBy("row", "col").agg(
    (F.percentile_approx(F.abs(F.col("B02") - F.col("b2_med")), 0.5, 200) * 1.4826).alias("b2_mad"))
px = px.join(mad, ["row", "col"]).withColumn(
    "fog", F.col("B02") > F.col("b2_med") + a.fog_k * F.greatest(F.col("b2_mad"), F.lit(50.0)))
(px.groupBy("date").agg(F.count("*").alias("scl_clear"), F.sum(F.col("fog").cast("long")).alias("fog_removed"))
   .orderBy("date").coalesce(1).write.mode("overwrite").option("header", True)
   .csv(f"{a.bucket}/meta/cleaning_log_fog"))
px = px.filter(~F.col("fog"))

#2) indices
r = {b: F.col(b).cast("double") / 10000.0 for b in
     ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]}
blue, green, red, re1, re2, re3, nir, sw1, sw2 = (r["B02"], r["B03"], r["B04"], r["B05"], r["B06"],
                                                  r["B07"], r["B8A"], r["B11"], r["B12"])
nd = lambda x, y: (x - y) / (x + y + 1e-6)
INDICES = {
    "NDVI": nd(nir, red),
    "NDRE1": nd(nir, re1),
    "RE_slope": nd(re3, re1),
    "S2REP": 705 + 35 * ((red + re3) / 2 - re1) / (re2 - re1 + 1e-6),
    "GNDVI": nd(nir, green),
    "EVI": 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1),
    "SAVI": 1.5 * (nir - red) / (nir + red + 0.5),
    "MSAVI": (2 * nir + 1 - F.sqrt(F.greatest((2 * nir + 1) ** 2 - 8 * (nir - red), F.lit(0.0)))) / 2,
    "NDWI": nd(green, nir),
    "NDMI": nd(nir, sw1),
    "NBR": nd(nir, sw2),
    "NDBI": nd(sw1, nir),
    "BSI": nd(sw1 + red, nir + blue),
    "CI_crust": 1 - nd(red, blue),
    "BSCI": (1 - 2 * F.abs(red - green)) / ((green + red + nir) / 3 + 1e-6),
    "CRI1": 1 / (blue + 1e-3) - 1 / (green + 1e-3),
    "red_green": red / (green + 1e-6),
    "red_blue": red / (blue + 1e-6),
    "SWIR_ratio": sw1 / (sw2 + 1e-6),
    "brightness": (blue + green + red + nir + sw1 + sw2) / 6,
}
# remaining band pairs as normalized difference, skipping pairs named indices
if not a.no_band_pairs:
    import itertools
    PAIR_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
    ALREADY = [{"B04", "B8A"}, {"B05", "B8A"}, {"B05", "B07"}, {"B03", "B8A"}, {"B8A", "B11"}, {"B8A", "B12"}, {"B02", "B04"}]
    for x, y in itertools.combinations(PAIR_BANDS, 2):
        if {x, y} not in ALREADY:
            INDICES[f"ND_{x}_{y}"] = nd(r[x], r[y])
print(len(INDICES), "indices")

t = F.datediff(F.to_date("date"), F.lit("2017-01-01")) / 365.25
idx = px.select("row", "col", "date", "year", t.alias("t"), *[e.alias(k) for k, e in INDICES.items()])

periods = (idx.withColumn("period", F.lit("all"))
           .unionByName(idx.filter(F.col("year") <= 2020).withColumn("period", F.lit("early")))
           .unionByName(idx.filter(F.col("year") >= 2023).withColumn("period", F.lit("late"))))

#3) per-pixel time-series features
aggs = [F.count("*").alias("n_clear")]
for k in INDICES:
    q = F.percentile_approx(k, [0.1, 0.5, 0.9], 200)
    aggs += [q.alias(f"{k}_q"), F.stddev(k).alias(f"{k}_sd"),
             (F.covar_pop("t", k) / F.var_pop("t")).alias(f"{k}_trend")]
feat = periods.groupBy("period", "row", "col").agg(*aggs)
cols = ["period", "row", "col", "n_clear"]
for k in INDICES:
    cols += [F.col(f"{k}_q")[1].alias(f"{k}_med"), (F.col(f"{k}_q")[2] - F.col(f"{k}_q")[0]).alias(f"{k}_range"),
             F.col(f"{k}_sd"), F.col(f"{k}_trend")]
feat = feat.select(*cols).filter(F.col("n_clear") >= a.min_obs)
feat.write.mode("overwrite").partitionBy("period").parquet(f"{a.bucket}/{a.out}")
print("features written")
spark.stop()
