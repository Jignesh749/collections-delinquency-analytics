"""Build the stakeholder report: an interactive Plotly dashboard (dashboard.html) and static charts for the README."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

k = pd.read_csv("output/monthly_kpis.csv")
k["month"] = pd.to_datetime(k["month"]).dt.strftime("%Y-%m")
seg = pd.read_csv("output/segment_cure_rates.csv")
dec = pd.read_csv("output/cure_deciles.csv")
roll = pd.read_csv("output/roll_rates.csv", index_col=0)
order = ["Current", "30 DPD", "60 DPD", "90 DPD", "120+ DPD"]
roll = roll.reindex(index=order, columns=order).fillna(0)

fig = make_subplots(rows=2, cols=2, subplot_titles=(
    "Delinquency rate by month (%)", "Cure rate from 30 DPD by month (%)",
    "Roll-rate matrix (% of accounts moving next month)", "Actual cure rate by model decile"))
fig.add_trace(go.Scatter(x=k.month, y=k.delinquency_rate_pct, mode="lines+markers", name="Delinquency %"), 1, 1)
fig.add_trace(go.Scatter(x=k.month, y=k.cure_rate_from_30_pct, mode="lines+markers", name="Cure %"), 1, 2)
fig.add_trace(go.Heatmap(z=roll.values, x=roll.columns, y=roll.index, colorscale="Blues",
                         text=roll.values.round(1), texttemplate="%{text}", showscale=False), 2, 1)
fig.add_trace(go.Bar(x=dec.decile.astype(str), y=(dec.actual_cure_rate * 100).round(1), name="Cure % by decile"), 2, 2)
fig.update_layout(height=820, title="Collections delinquency & cure analytics (synthetic data)", showlegend=False)
fig.write_html("dashboard.html", include_plotlyjs="cdn")

fig2, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(k.month, k.delinquency_rate_pct, marker="o"); ax[0].set_title("Delinquency rate (%)")
ax[0].tick_params(axis="x", rotation=60)
pv = seg.pivot(index="score_band", columns="product", values="cure_rate_pct").reindex(["<600", "600-659", "660-719", "720+"])
pv.plot(kind="bar", ax=ax[1]); ax[1].set_title("Cure rate from 30 DPD by score band (%)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("fig_kpis.png", dpi=60)

fig3, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(dec.decile.astype(str), dec.actual_cure_rate * 100); ax.set_xlabel("model decile (1 = least likely to cure)")
ax.set_ylabel("actual cure rate %"); ax.set_title("Cure model: actual cure rate by predicted decile")
plt.tight_layout(); plt.savefig("fig_deciles.png", dpi=60)
print("wrote dashboard.html, fig_kpis.png, fig_deciles.png")
