"""Sentinel-2 scenes -> Parquet pixel table.

One Spark task per scene, reads the study area (AOI) out of every band's
cloud-optimized GeoTIFF with HTTP range reads (no full-scene download), puts all bands
on one 20 m grid, applies the 2022 offset and the SCL mask, and returns the clear pixels
as rows. Output: gs://BUCKET/pixels/ partitioned by year, plus a per-scene cleaning log.
"""
import argparse, math
import numpy as np, pandas as pd
from pyspark.sql import SparkSession, types as T, functions as F

BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
KEEP_SCL = [4, 5, 6, 7, 11]
RES = 20

p = argparse.ArgumentParser()
p.add_argument("--bucket", required=True)
p.add_argument("--lat", type=float, default=-(23 + 3.383 / 60))
p.add_argument("--lon", type=float, default=14 + 38.071 / 60)
p.add_argument("--half-km", type=float, default=15.0)      # 30 x 30 km AOI by default
p.add_argument("--dates", default="2017-01-01/2026-12-31")
p.add_argument("--max-cloud", type=float, default=60)
p.add_argument("--per-month", type=int, default=4)
p.add_argument("--since", default=None, help="only scenes after this date (for incremental updates)")
p.add_argument("--out", default="pixels")
a = p.parse_args()

spark = SparkSession.builder.appName("lichen-ingest").getOrCreate()

#find scenes
import pystac_client, planetary_computer as pc
from pyproj import Transformer

dlat = a.half_km / 111.0
dlon = a.half_km / (111.0 * math.cos(math.radians(a.lat)))
bbox = [a.lon - dlon, a.lat - dlat, a.lon + dlon, a.lat + dlat]
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
dates = a.dates if a.since is None else f"{a.since}/{a.dates.split('/')[1]}"
items = list(cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=dates).items())
meta = pd.DataFrame([{"id": i.id, "date": pd.Timestamp(i.datetime).tz_localize(None),
                      "tile": i.properties.get("s2:mgrs_tile"), "cloud": i.properties.get("eo:cloud_cover"),
                      "baseline": float(i.properties.get("s2:processing_baseline", "0")),
                      "epsg": i.properties.get("proj:epsg") or i.properties.get("proj:code", "EPSG:32733")} for i in items])
if meta.empty:
    print("no new scenes"); spark.stop(); raise SystemExit(0)
tile = meta.tile.mode()[0]
meta = meta[(meta.tile == tile) & (meta.cloud < a.max_cloud)].copy()
meta["month"] = meta.date.dt.to_period("M").astype(str)
meta = meta.sort_values("cloud").groupby("month").head(a.per_month).sort_values("date")
by_id = {i.id: i for i in items}
meta["hrefs"] = [{b: by_id[i].assets[b].href for b in BANDS + ["SCL"]} for i in meta.id]
epsg = int(str(meta.epsg.iloc[0]).split(":")[-1])

# AOI in the tile's UTM CRS, snapped to the 20 m grid, every scene lands on identical pixels
tr = Transformer.from_crs(4326, epsg, always_xy=True)
xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
x0, x1 = math.floor(min(xs) / RES) * RES, math.ceil(max(xs) / RES) * RES
y0, y1 = math.floor(min(ys) / RES) * RES, math.ceil(max(ys) / RES) * RES
H, W = int((y1 - y0) / RES), int((x1 - x0) / RES)
print(f"tile {tile}, EPSG:{epsg}, AOI {W}x{H} px at {RES} m, {len(meta)} scenes")
grid = {"x0": x0, "y1": y1, "H": H, "W": W, "epsg": epsg, "res": RES, "tile": tile, "bbox": bbox}
spark.sparkContext.parallelize([pd.Series(grid).to_json()], 1).saveAsTextFile(
    f"{a.bucket}/meta/grid_{pd.Timestamp.now():%Y%m%d%H%M%S}")

scenes = spark.createDataFrame(pd.DataFrame({
    "id": meta.id, "date": meta.date.dt.strftime("%Y-%m-%d"), "baseline": meta.baseline,
    "hrefs": meta.hrefs.map(lambda d: "|".join(f"{k}={v}" for k, v in d.items()))}))
scenes = scenes.repartition(len(meta), "id")

#executors: read one scene
OUT = T.StructType([T.StructField("scene", T.StringType()), T.StructField("date", T.StringType()),
                    T.StructField("row", T.IntegerType()), T.StructField("col", T.IntegerType())]
                   + [T.StructField(b, T.ShortType()) for b in BANDS] + [T.StructField("scl", T.ByteType())])

def read_scene(rec):
    import rasterio, planetary_computer as pc
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    hrefs = dict(kv.split("=", 1) for kv in rec["hrefs"].split("|"))
    arrs = {}
    for b in BANDS + ["SCL"]:
        for attempt in range(3):
            try:
                with rasterio.open(pc.sign(hrefs[b])) as src:
                    win = from_bounds(x0, y0, x1, y1, transform=src.transform)
                    rs = Resampling.nearest if b == "SCL" else Resampling.average
                    arrs[b] = src.read(1, window=win, out_shape=(H, W), resampling=rs,
                                       boundless=True, fill_value=0)
                break
            except Exception:
                if attempt == 2: raise
    off = 1000 if rec["baseline"] >= 4.0 else 0
    nodata = arrs["B04"] == 0
    clear = np.isin(arrs["SCL"], KEEP_SCL) & ~nodata
    r, c = np.nonzero(clear)
    df = pd.DataFrame({"scene": rec["id"], "date": rec["date"], "row": r.astype("int32"), "col": c.astype("int32")})
    for b in BANDS:
        v = arrs[b][clear].astype("int32") - off
        df[b] = np.clip(v, -32768, 32767).astype("int16")
    df["scl"] = arrs["SCL"][clear].astype("int8")
    return df

def pixels(it):
    for pdf in it:
        for _, rec in pdf.iterrows():
            yield read_scene(rec)

px = scenes.mapInPandas(pixels, schema=OUT)
px = px.withColumn("year", px.date.substr(1, 4).cast("int"))
mode = "append" if a.since else "overwrite"
px.write.mode(mode).partitionBy("year").parquet(f"{a.bucket}/{a.out}")

# cleaning log from the written table and scene list (avoids second read)
written = spark.read.parquet(f"{a.bucket}/{a.out}").groupBy("scene", "date").count().withColumnRenamed("count", "kept")
log = (scenes.select("id", "date").withColumnRenamed("id", "scene")
       .join(written.drop("date"), "scene", "left").fillna(0, ["kept"]).withColumn("pixels", F.lit(H * W)))
log.coalesce(1).write.mode(mode).option("header", True).csv(f"{a.bucket}/meta/cleaning_log_scl")
print("done")
spark.stop()
