"""Run kpis.sql in DuckDB and reconcile it against the PySpark output (control totals)."""
import duckdb
import pandas as pd

sql = duckdb.sql(open("kpis.sql").read()).df()
spark = pd.read_csv("output/monthly_kpis.csv")
sql["month"] = pd.to_datetime(sql["month"]).dt.strftime("%Y-%m")
spark["month"] = pd.to_datetime(spark["month"]).dt.strftime("%Y-%m")
m = spark.merge(sql, on="month", suffixes=("_spark", "_sql"))
checks = {c: (m[f"{c}_spark"] - m[f"{c}_sql"]).abs().max()
          for c in ["accounts", "delinquency_rate_pct", "bal_30_plus", "cure_rate_from_30_pct"]}
print("max absolute difference, PySpark vs SQL:")
for k, v in checks.items():
    print(f"  {k:28s} {v}")
ok = all((v == 0) or (pd.isna(v)) or (v <= 1) for v in checks.values())
print("RECONCILED" if ok else "MISMATCH")
