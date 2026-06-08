"""
Regional analysis: county-level COVID-19 segmentation across Texas.
Segments counties by risk tier and tracks trends over time.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_covid_data, clean_data, get_county_summary


def segment_counties(summary: pd.DataFrame) -> pd.DataFrame:
    """Assign risk tiers to counties based on infection rate and vaccination coverage."""
    inf_75 = summary["avg_infection_rate"].quantile(0.75)
    inf_25 = summary["avg_infection_rate"].quantile(0.25)

    def assign_tier(row):
        if row["avg_infection_rate"] >= inf_75 and row["avg_vaccination_rate"] < 0.55:
            return "High Risk"
        elif row["avg_infection_rate"] <= inf_25 and row["avg_vaccination_rate"] > 0.65:
            return "Low Risk"
        else:
            return "Moderate Risk"

    summary["risk_tier"] = summary.apply(assign_tier, axis=1)
    return summary


def compute_weekly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate weekly infection trends across all counties."""
    trends = df.groupby("week").agg(
        total_cases=("new_cases", "sum"),
        avg_infection_rate=("infection_rate_per_100k", "mean"),
        avg_vax_rate=("vaccination_rate", "mean"),
    ).reset_index()
    return trends


def plot_regional_heatmap(summary: pd.DataFrame, save_path: str = None):
    """Heatmap: counties vs. key metrics."""
    metrics = ["avg_vaccination_rate", "avg_infection_rate"]
    heatmap_data = summary.set_index("county")[metrics].sort_values("avg_infection_rate", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 12))
    sns.heatmap(
        heatmap_data,
        annot=True, fmt=".2f", cmap="RdYlGn_r",
        linewidths=0.5, ax=ax,
        cbar_kws={"label": "Value"}
    )
    ax.set_title("County-Level COVID-19 Metrics Heatmap — Texas", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()


def plot_weekly_trends(trends: pd.DataFrame, save_path: str = None):
    """Dual-axis chart: weekly cases and vaccination rate over time."""
    fig, ax1 = plt.subplots(figsize=(14, 5))

    color1 = "steelblue"
    ax1.set_xlabel("Week")
    ax1.set_ylabel("Avg Infection Rate per 100K", color=color1)
    ax1.plot(trends["week"], trends["avg_infection_rate"], color=color1, linewidth=2, label="Infection Rate")
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "forestgreen"
    ax2.set_ylabel("Avg Vaccination Rate", color=color2)
    ax2.plot(trends["week"], trends["avg_vax_rate"], color=color2, linewidth=2,
             linestyle="--", label="Vaccination Rate")
    ax2.tick_params(axis="y", labelcolor=color2)

    ax1.set_title("Weekly COVID-19 Infection Rate vs. Vaccination Progress — Texas", fontsize=13)
    fig.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    df = clean_data(load_covid_data())
    summary = get_county_summary(df)
    summary = segment_counties(summary)
    trends = compute_weekly_trends(df)

    print("County Risk Segmentation:")
    print(summary[["county", "risk_tier", "avg_vaccination_rate", "avg_infection_rate"]]
          .sort_values("risk_tier").to_string(index=False))

    print(f"\nRisk tier distribution:\n{summary['risk_tier'].value_counts()}")

    plot_regional_heatmap(summary)
    plot_weekly_trends(trends)
