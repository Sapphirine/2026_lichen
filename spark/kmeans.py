"""K-means first look, no labels.

Clusters every pixel by its median index values (period 'all') and writes the cluster id per pixel,
plus each cluster's mean features, so you can see whether lichen fields form their own group.
"""
import argparse
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

p = argparse.ArgumentParser()
p.add_argument("--bucket", required=True)
p.add_argument("--k", type=int, default=6)
a = p.parse_args()
spark = SparkSession.builder.appName("lichen-kmeans").getOrCreate()
feat = spark.read.parquet(f"{a.bucket}/features").filter(F.col("period") == "all")
cols = [c for c in feat.columns if c.endswith("_med") or c.endswith("_range")]
feat = feat.na.drop(subset=cols)
vec = VectorAssembler(inputCols=cols, outputCol="raw").transform(feat)
vec = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(vec).transform(vec)
scores = {}
for k in sorted({max(2, a.k - 2), a.k, a.k + 2}):
    m = KMeans(k=k, seed=0, featuresCol="features").fit(vec.sample(0.2, seed=0))
    scores[k] = ClusteringEvaluator(featuresCol="features").evaluate(m.transform(vec.sample(0.05, seed=1)))
    print(f"k={k} silhouette={scores[k]:.3f}")
model = KMeans(k=a.k, seed=0, featuresCol="features").fit(vec)
out = model.transform(vec).select("row", "col", F.col("prediction").alias("cluster"))
out.write.mode("overwrite").parquet(f"{a.bucket}/kmeans")
(model.transform(vec).groupBy("prediction").agg(F.count("*").alias("pixels"), *[F.avg(c).alias(c) for c in cols])
      .coalesce(1).write.mode("overwrite").option("header", True).csv(f"{a.bucket}/meta/kmeans_profiles"))
spark.stop()
