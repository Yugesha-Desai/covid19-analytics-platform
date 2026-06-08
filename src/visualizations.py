"""
Visualization suite for COVID-19 analytics platform.
Generates all dashboard-ready charts and exports for Tableau integration.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
from data_loader import load_covid_data, clean_data, get_county_summary
from regional_analysis import segment_counties, compute_weekly_trends

plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = sns.color_palette("RdYlGn", 4)


def plot_vaccination_coverage_map(summary: pd.DataFrame, save_path: str = None):
    """Bar chart of vaccination coverage by county (proxy for map)."""
    summary_sorted = summary.sort_values("avg_vaccination_rate", ascending=True)
    colors = ["#d73027" if v < 0.55 else "#fee08b" if v < 0.70 else "#1a9850"
              for v in summary_sorted["avg_vaccination_rate"]]

    fig, ax = plt.subplots(figsize=(10, 10))
    bars = ax.barh(summary_sorted["county"], summary_sorted["avg_vaccination_rate"], color=colors)
    ax.axvline(x=0.70, color="red", linestyle="--", linewidth=1.5, label="70% threshold")
    ax.set_xlabel("Average Vaccination Rate")
    ax.set_title("Vaccination Coverage by Texas County", fontsize=13)
    ax.legend()

    for bar, val in zip(bars, summary_sorted["avg_vaccination_rate"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()


def plot_infection_trend_animation(df: pd.DataFrame, save_path: str = None):
    """Animated line chart showing infection rates evolving over weeks."""
    top_counties = (df.groupby("county")["new_cases"].sum()
                    .nlargest(8).index.tolist())
    df_top = df[df["county"].isin(top_counties)]

    fig, ax = plt.subplots(figsize=(12, 6))
    lines = {county: ax.plot([], [], lw=2, label=county)[0] for county in top_counties}
    ax.set_xlim(0, df["week"].max())
    ax.set_ylim(0, df_top["infection_rate_per_100k"].max() * 1.1)
    ax.set_xlabel("Week")
    ax.set_ylabel("Infection Rate per 100K")
    ax.set_title("COVID-19 Infection Rate Trends — Top Texas Counties (Animated)")
    ax.legend(loc="upper right", fontsize=8)

    def update(week):
        for county, line in lines.items():
            data = df_top[(df_top["county"] == county) & (df_top["week"] <= week)]
            line.set_data(data["week"], data["infection_rate_per_100k"])
        return list(lines.values())

    ani = animation.FuncAnimation(fig, update, frames=range(df["week"].max() + 1),
                                  interval=80, blit=True)
    if save_path:
        ani.save(save_path, writer="pillow", fps=15)
        print(f"Animation saved to {save_path}")
    else:
        plt.show()


def plot_demographic_correlation(df: pd.DataFrame, save_path: str = None):
    """Scatter matrix: demographics vs. infection rates."""
    county_avg = df.groupby("county").agg(
        infection_rate=("infection_rate_per_100k", "mean"),
        vax_rate=("vaccination_rate", "mean"),
        median_age=("median_age", "mean"),
        poverty_rate=("poverty_rate", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Demographic Correlations with COVID-19 Infection Rates", fontsize=13)

    for ax, (xcol, xlabel) in zip(axes, [
        ("vax_rate", "Vaccination Rate"),
        ("median_age", "Median Age"),
        ("poverty_rate", "Poverty Rate"),
    ]):
        ax.scatter(county_avg[xcol], county_avg["infection_rate"], alpha=0.7, c="steelblue")
        m, b = np.polyfit(county_avg[xcol], county_avg["infection_rate"], 1)
        x_line = np.linspace(county_avg[xcol].min(), county_avg[xcol].max(), 100)
        ax.plot(x_line, m * x_line + b, "r--", linewidth=1.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Avg Infection Rate per 100K")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()


def export_tableau_ready_csv(df: pd.DataFrame, summary: pd.DataFrame, output_dir: str = "../data"):
    """Export clean, aggregated CSVs for Tableau ingestion."""
    df.to_csv(f"{output_dir}/covid_weekly_records.csv", index=False)
    summary.to_csv(f"{output_dir}/covid_county_summary.csv", index=False)
    print(f"Exported Tableau-ready CSVs to {output_dir}/")


if __name__ == "__main__":
    df = clean_data(load_covid_data())
    summary = segment_counties(get_county_summary(df))

    plot_vaccination_coverage_map(summary)
    plot_demographic_correlation(df)
    export_tableau_ready_csv(df, summary)
    print("All visualizations generated.")
