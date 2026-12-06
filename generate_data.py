"""Generate a synthetic, reproducible loan-collections dataset.

Creates two CSVs:
  accounts.csv  - one row per credit account (product, region, credit score band, limit, tenure)
  payments.csv  - one row per account per month (balance, minimum due, amount paid, days past due)

The data is synthetic (no real customers). Delinquency behaviour is driven by a few
simple, documented rules so the downstream analysis has realistic structure to find.
"""
import argparse
import numpy as np
import pandas as pd

PRODUCTS = ["Credit Card", "Personal Loan", "Line of Credit", "Auto Loan"]
REGIONS = ["GTA", "Ottawa", "Southwestern ON", "Northern ON", "Eastern ON"]


def make_accounts(n, rng):
    product = rng.choice(PRODUCTS, n, p=[0.45, 0.2, 0.2, 0.15])
    region = rng.choice(REGIONS, n, p=[0.45, 0.15, 0.2, 0.08, 0.12])
    score = np.clip(rng.normal(690, 70, n), 450, 850).round()
    tenure = rng.integers(1, 120, n)
    limit = np.where(product == "Auto Loan", rng.integers(15000, 45000, n), rng.integers(2000, 25000, n))
    return pd.DataFrame({
        "account_id": [f"A{i:06d}" for i in range(n)],
        "product": product,
        "region": region,
        "credit_score": score.astype(int),
        "tenure_months": tenure,
        "credit_limit": limit,
    })


def make_payments(acc, months, rng):
    rows = []
    start = pd.Period("2025-01", "M")
    for a in acc.itertuples(index=False):
        # baseline monthly probability of missing a payment, higher for low scores / short tenure
        base = 0.02 + max(0, (650 - a.credit_score)) / 2500 + (0.02 if a.tenure_months < 12 else 0)
        if a.product == "Credit Card":
            base += 0.01
        balance = a.credit_limit * rng.uniform(0.2, 0.8)
        dpd = 0
        last_paid_ratio = 1.0
        for m in range(months):
            period = start + m
            min_due = round(max(25, balance * 0.03), 2)
            # once behind, the chance of curing falls as days past due rise
            if dpd == 0:
                miss = rng.random() < base
            else:
                cure_p = {30: 0.40, 60: 0.25, 90: 0.15}.get(min(dpd, 90), 0.08)
                cure_p += (a.credit_score - 690) / 400          # stronger credit, more likely to cure
                cure_p += 0.10 if a.tenure_months > 36 else -0.05  # long-standing customers cure more
                cure_p -= 0.15 if balance / a.credit_limit > 0.8 else 0  # maxed-out accounts struggle
                cure_p += 0.15 if last_paid_ratio >= 0.5 else 0  # a partial payment signals intent
                miss = rng.random() > min(max(cure_p, 0.02), 0.95)
            if miss:
                paid = round(min_due * rng.choice([0, 0, 0.3, 0.5]), 2)
                dpd = min(dpd + 30, 180)
            else:
                paid = round(min_due * rng.uniform(1, 3) + (dpd / 30) * min_due, 2)
                dpd = 0
            last_paid_ratio = paid / min_due
            balance = max(0, balance * 1.015 - paid)
            # inject a small number of data-quality problems on purpose (handled in the pipeline)
            if rng.random() < 0.002:
                paid = -paid
            rows.append((a.account_id, str(period), round(balance, 2), min_due, paid, dpd))
    df = pd.DataFrame(rows, columns=["account_id", "month", "balance", "min_due", "amount_paid", "days_past_due"])
    dup = df.sample(frac=0.001, random_state=1)
    return pd.concat([df, dup], ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--accounts", type=int, default=20000)
    p.add_argument("--months", type=int, default=18)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    acc = make_accounts(args.accounts, rng)
    pay = make_payments(acc, args.months, rng)
    acc.to_csv("accounts.csv", index=False)
    pay.to_csv("payments.csv", index=False)
    print(f"accounts: {len(acc):,}  payment rows: {len(pay):,}")
