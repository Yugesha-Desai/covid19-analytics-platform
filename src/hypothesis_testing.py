"""
Hypothesis testing: vaccination rate vs. COVID-19 infection rates across Texas counties.

Null Hypothesis (H0): No significant difference in infection rates between counties
    with vaccination rates above and below 70%.
Alternative Hypothesis (H1): Counties with vaccination rates >70% have significantly
    lower infection rates.
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_covid_data, clean_data, get_county_summary


def run_two_sample_ttest(df: pd.DataFrame) -> dict:
    """
    Two-sample independent t-test comparing infection rates between
    high-vaccination (>70%) and low-vaccination (<=70%) counties.
    """
    high_vax = df[df["vaccination_rate"] > 0.70]["infection_rate_per_100k"]
    low_vax = df[df["vaccination_rate"] <= 0.70]["infection_rate_per_100k"]

    t_stat, p_value = stats.ttest_ind(high_vax, low_vax, equal_var=False)

    mean_high = high_vax.mean()
    mean_low = low_vax.mean()
    pct_reduction = ((mean_low - mean_high) / mean_low) * 100

    result = {
        "test": "Two-sample Welch's t-test",
        "hypothesis": "Vaccination rate >70% associated with lower infection rates",
        "n_high_vax": len(high_vax),
        "n_low_vax": len(low_vax),
        "mean_infection_high_vax": round(mean_high, 2),
        "mean_infection_low_vax": round(mean_low, 2),
        "pct_reduction": round(pct_reduction, 1),
        "t_statistic": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "significant": p_value < 0.05,
        "alpha": 0.05,
    }
    return result


def run_chi_square_test(summary: pd.DataFrame) -> dict:
    """
    Chi-square test: association between high vaccination tier and
    being a low-infection county (below median).
    """
    median_rate = summary["avg_infection_rate"].median()
    summary = summary.copy()
    summary["low_infection"] = summary["avg_infection_rate"] < median_rate

    contingency = pd.crosstab(summary["high_vax"], summary["low_infection"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    return {
        "test": "Chi-square test of independence",
        "chi2_statistic": round(chi2, 4),
        "p_value": round(p_value, 6),
        "degrees_of_freedom": dof,
        "significant": p_value < 0.05,
        "contingency_table": contingency.to_dict(),
    }


def compute_correlation(df: pd.DataFrame) -> dict:
    """Pearson correlation between vaccination rate and infection rate."""
    county_avg = df.groupby("county").agg(
        avg_vax=("vaccination_rate", "mean"),
        avg_infection=("infection_rate_per_100k", "mean"),
    )
    r, p = stats.pearsonr(county_avg["avg_vax"], county_avg["avg_infection"])
    return {
        "pearson_r": round(r, 4),
        "p_value": round(p, 6),
        "interpretation": "Strong negative correlation" if r < -0.5 else
                          "Moderate negative correlation" if r < -0.3 else "Weak correlation",
    }


def plot_infection_by_vax_tier(df: pd.DataFrame, save_path: str = None):
    """Box plot of infection rates by vaccination tier."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("COVID-19 Infection Rates by Vaccination Tier — Texas Counties", fontsize=14)

    # Box plot
    order = ["Low (<40%)", "Moderate (40-55%)", "High (55-70%)", "Very High (>70%)"]
    sns.boxplot(data=df, x="vax_tier", y="infection_rate_per_100k",
                order=order, palette="RdYlGn", ax=axes[0])
    axes[0].set_title("Distribution of Infection Rates by Vaccination Tier")
    axes[0].set_xlabel("Vaccination Tier")
    axes[0].set_ylabel("Infection Rate per 100K")
    axes[0].tick_params(axis="x", rotation=20)

    # Scatter plot
    axes[1].scatter(df["vaccination_rate"], df["infection_rate_per_100k"],
                    alpha=0.3, c="steelblue", s=10)
    axes[1].axvline(x=0.70, color="red", linestyle="--", label="70% threshold")
    axes[1].set_title("Vaccination Rate vs. Infection Rate")
    axes[1].set_xlabel("Vaccination Rate")
    axes[1].set_ylabel("Infection Rate per 100K")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def print_results(ttest: dict, chi2: dict, corr: dict):
    print("\n" + "=" * 60)
    print("HYPOTHESIS TESTING RESULTS")
    print("=" * 60)

    print(f"\n[1] {ttest['test']}")
    print(f"    H0: No difference in infection rates by vaccination tier")
    print(f"    Mean infection rate — High Vax (>70%): {ttest['mean_infection_high_vax']:.2f} per 100K")
    print(f"    Mean infection rate — Low Vax (<=70%): {ttest['mean_infection_low_vax']:.2f} per 100K")
    print(f"    Reduction in high-vax counties: {ttest['pct_reduction']}%")
    print(f"    t-statistic: {ttest['t_statistic']}, p-value: {ttest['p_value']}")
    print(f"    Result: {'REJECT H0 ✓ — significant difference' if ttest['significant'] else 'FAIL TO REJECT H0'}")

    print(f"\n[2] {chi2['test']}")
    print(f"    chi2: {chi2['chi2_statistic']}, p-value: {chi2['p_value']}, dof: {chi2['degrees_of_freedom']}")
    print(f"    Result: {'Significant association ✓' if chi2['significant'] else 'No significant association'}")

    print(f"\n[3] Pearson Correlation (county-level averages)")
    print(f"    r = {corr['pearson_r']}, p = {corr['p_value']}")
    print(f"    Interpretation: {corr['interpretation']}")
    print("=" * 60)


if __name__ == "__main__":
    df = clean_data(load_covid_data())
    summary = get_county_summary(df)

    ttest_result = run_two_sample_ttest(df)
    chi2_result = run_chi_square_test(summary)
    corr_result = compute_correlation(df)

    print_results(ttest_result, chi2_result, corr_result)
    plot_infection_by_vax_tier(df)
