"""PySpark pipeline: clean payment data, then build collections KPIs.

Outputs (written to ./output):
  dq_report.csv          - data-quality checks and how many rows each removed
  monthly_kpis.csv       - delinquency rate, 30+/60+/90+ balances, cure rate by month
  roll_rates.csv         - month-over-month transition matrix between DPD buckets
  segment_cure_rates.csv - cure rate from 30 DPD by product, region and score band
  model_base.csv         - one row per (account, month) that is 30 DPD, with next-month outcome
"""
import os
from pyspark.sql import SparkSession, functions as F, Window

OUT = "output"


def bucket(col):
    return (F.when(col == 0, "Current")
             .when(col <= 30, "30 DPD")
             .when(col <= 60, "60 DPD")
             .when(col <= 90, "90 DPD")
             .otherwise("120+ DPD"))


def main():
    spark = (SparkSession.builder.appName("collections-kpis")
             .master("local[*]").config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    os.makedirs(OUT, exist_ok=True)

    acc = spark.read.csv("accounts.csv", header=True, inferSchema=True)
    pay = spark.read.csv("payments.csv", header=True, inferSchema=True)

    # ---- data quality ----
    n0 = pay.count()
    pay_d = pay.dropDuplicates(["account_id", "month"])
    n1 = pay_d.count()
    pay_c = pay_d.filter(F.col("amount_paid") >= 0)
    n2 = pay_c.count()
    pay_c = pay_c.join(acc.select("account_id"), "account_id", "inner")
    n3 = pay_c.count()
    dq = spark.createDataFrame([
        ("raw rows", n0, 0),
        ("duplicate (account, month) rows", n1, n0 - n1),
        ("negative payment amounts", n2, n1 - n2),
        ("payments with no matching account", n3, n2 - n3),
    ], ["check", "rows_after", "rows_removed"])
    dq.toPandas().to_csv(f"{OUT}/dq_report.csv", index=False)

    df = (pay_c.join(acc, "account_id")
          .withColumn("bucket", bucket(F.col("days_past_due")))
          .withColumn("score_band", F.when(F.col("credit_score") < 600, "<600")
                      .when(F.col("credit_score") < 660, "600-659")
                      .when(F.col("credit_score") < 720, "660-719")
                      .otherwise("720+")))
    w = Window.partitionBy("account_id").orderBy("month")
    df = (df.withColumn("next_bucket", F.lead("bucket").over(w))
            .withColumn("next_dpd", F.lead("days_past_due").over(w))
            .withColumn("months_delinquent_l6",
                        F.sum((F.col("days_past_due") > 0).cast("int")).over(w.rowsBetween(-5, 0)))
            .withColumn("paid_ratio", F.col("amount_paid") / F.col("min_due")))
    df.cache()

    # ---- monthly KPIs ----
    monthly = (df.groupBy("month").agg(
        F.count("*").alias("accounts"),
        F.round(F.avg((F.col("days_past_due") > 0).cast("int")) * 100, 2).alias("delinquency_rate_pct"),
        F.round(F.sum(F.when(F.col("days_past_due") >= 30, F.col("balance")).otherwise(0)), 0).alias("bal_30_plus"),
        F.round(F.sum(F.when(F.col("days_past_due") >= 60, F.col("balance")).otherwise(0)), 0).alias("bal_60_plus"),
        F.round(F.sum(F.when(F.col("days_past_due") >= 90, F.col("balance")).otherwise(0)), 0).alias("bal_90_plus"),
        F.round(F.avg(F.when(F.col("bucket") == "30 DPD", (F.col("next_dpd") == 0).cast("int"))) * 100, 2)
            .alias("cure_rate_from_30_pct"))
        .orderBy("month"))
    monthly.toPandas().to_csv(f"{OUT}/monthly_kpis.csv", index=False)

    # ---- roll rates (transition matrix) ----
    trans = df.filter(F.col("next_bucket").isNotNull())
    roll = (trans.groupBy("bucket", "next_bucket").count()
            .withColumn("pct", F.round(F.col("count") / F.sum("count").over(Window.partitionBy("bucket")) * 100, 2)))
    roll.toPandas().pivot(index="bucket", columns="next_bucket", values="pct").fillna(0).to_csv(f"{OUT}/roll_rates.csv")

    # ---- cure rates by segment ----
    d30 = trans.filter(F.col("bucket") == "30 DPD").withColumn("cured", (F.col("next_dpd") == 0).cast("int"))
    seg = (d30.groupBy("product", "score_band")
           .agg(F.count("*").alias("cases"), F.round(F.avg("cured") * 100, 1).alias("cure_rate_pct"))
           .orderBy("product", "score_band"))
    seg.toPandas().to_csv(f"{OUT}/segment_cure_rates.csv", index=False)

    # ---- modelling base for the cure-propensity model ----
    (d30.select("account_id", "month", "product", "region", "credit_score", "tenure_months",
                "credit_limit", "balance", "min_due", "amount_paid", "paid_ratio",
                "months_delinquent_l6", "cured")
        .toPandas().to_csv(f"{OUT}/model_base.csv", index=False))

    print(dq.toPandas().to_string(index=False))
    print(monthly.toPandas().tail(3).to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
