-- Same monthly KPIs as the PySpark job, written in SQL (DuckDB) to reconcile the two.
WITH pay AS (
    SELECT DISTINCT ON (account_id, month) *
    FROM read_csv_auto('payments.csv')
    WHERE amount_paid >= 0
),
seq AS (
    SELECT *,
           LEAD(days_past_due) OVER (PARTITION BY account_id ORDER BY month) AS next_dpd
    FROM pay
)
SELECT month,
       COUNT(*)                                                         AS accounts,
       ROUND(AVG((days_past_due > 0)::INT) * 100, 2)                    AS delinquency_rate_pct,
       ROUND(SUM(CASE WHEN days_past_due >= 30 THEN balance ELSE 0 END)) AS bal_30_plus,
       ROUND(AVG(CASE WHEN days_past_due BETWEEN 1 AND 30
                      THEN (next_dpd = 0)::INT END) * 100, 2)           AS cure_rate_from_30_pct
FROM seq
GROUP BY month
ORDER BY month;
