"""Data-quality and logic tests (run: pytest -q). Requires the pipeline to have been run first."""
import pandas as pd


def test_no_duplicate_account_months_in_model_base():
    mb = pd.read_csv("output/model_base.csv")
    assert not mb.duplicated(["account_id", "month"]).any()


def test_payments_non_negative_after_cleaning():
    mb = pd.read_csv("output/model_base.csv")
    assert (mb["amount_paid"] >= 0).all()


def test_roll_rate_rows_sum_to_100():
    roll = pd.read_csv("output/roll_rates.csv", index_col=0)
    assert ((roll.sum(axis=1) - 100).abs() < 0.1).all()


def test_dq_report_accounts_for_every_removed_row():
    dq = pd.read_csv("output/dq_report.csv")
    raw = dq.loc[dq.check == "raw rows", "rows_after"].iloc[0]
    assert raw - dq.rows_removed.sum() == dq.rows_after.iloc[-1]


def test_model_beats_random():
    m = pd.read_csv("output/model_metrics.csv")
    assert (m["roc_auc"] > 0.6).all()
