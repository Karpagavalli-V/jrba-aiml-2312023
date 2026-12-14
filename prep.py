"""Clean Malligai Fibernet customer records and plot churn rates."""

# AI-assisted (ChatGPT): Task 1 imports and raw CSV loading.
import argparse
import sys
from pathlib import Path

import pandas as pd


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (ChatGPT): ordered cleaning rules R1–R8.
def clean_customers(raw):
    """Clean a separate frame, preserving the original column order."""
    df = raw.apply(lambda column: column.str.strip())  # R1
    for column in ("plan", "area_type"):  # R2
        df[column] = df[column].str.title()

    # R3: remove the currency prefix and thousands separators.
    fees = df["monthly_fee"].str.removeprefix("Rs").str.replace(",", "", regex=False)
    df["monthly_fee"] = fees.astype(int)

    # R4–R5: an unknown outcome must not displace a later known one.
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)
    df = df.drop_duplicates("customer_id", keep="first")

    # R6: reject fractional months before converting to integers.
    months = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid = (months >= 1) & (months % 1 == 0)
    df = df.loc[valid].copy()
    df["tenure_months"] = months.loc[valid].astype(int)

    # R7: retain missing speeds for training-only imputation.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")
    for column in ("outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"):
        df[column] = df[column].astype(int)  # R8
    return df.reset_index(drop=True)


def churn_rate_by(df, column):
    return df.groupby(column, sort=True)["churned"].mean().mul(100).round(1)


# AI-assisted (ChatGPT): churn charts for the EDA and report.
def _plot_rate(ax, df, column, title, color):
    rates = churn_rate_by(df, column)
    bars = ax.bar(rates.index.astype(str), rates, color=color, width=0.65)
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_title(title, loc="left", pad=14, weight="bold")
    ax.set_ylabel("Customers who churned (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe3eb")
    ax.spines[["top", "right"]].set_visible(False)


# AI-assisted (ChatGPT): create the two PNG outputs without a GUI.
def _save_charts(df, out):
    from matplotlib.figure import Figure

    eda = Figure(figsize=(11, 4.5), layout="constrained")
    left, right = eda.subplots(1, 2)
    _plot_rate(left, df, "payment_mode", "Churn by payment mode", "#23609a")
    _plot_rate(right, df, "support_calls_last_3m", "Support calls in the last 3 months", "#0b786e")
    eda.savefig(out / "eda.png", dpi=150)

    plan = Figure(figsize=(6, 4), layout="constrained")
    _plot_rate(plan.subplots(), df, "plan", "Churn by broadband plan", "#23609a")
    plan.savefig(out / "churn_by_plan.png", dpi=150)


# AI-assisted (ChatGPT): command-line interface and output files.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="data/customers.csv")
    raw = load_raw(parser.parse_args(argv).path)
    clean = clean_customers(raw)
    out = Path("out")
    out.mkdir(exist_ok=True)
    clean.to_csv(out / "customers_clean.csv", index=False)
    _save_charts(clean, out)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
