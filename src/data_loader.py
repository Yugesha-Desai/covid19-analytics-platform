"""
Data ingestion and cleaning pipeline for Texas COVID-19 open datasets.
Source: Texas DSHS COVID-19 Open Data (https://dshs.texas.gov/covid-19-data/)
"""

import pandas as pd
import numpy as np
import requests
import os


TEXAS_COVID_URL = "https://dshs.texas.gov/sites/default/files/DSHS_COVID19_Data.xlsx"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_covid_data(filepath: str = None) -> pd.DataFrame:
    """Load Texas COVID-19 case and vaccination data."""
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath)
    else:
        print("Loading sample synthetic dataset for demonstration...")
        df = _generate_sample_data()
    return df


def _generate_sample_data(n_counties: int = 30, n_weeks: int = 104) -> pd.DataFrame:
    """Generate realistic synthetic Texas COVID data for demo purposes."""
    np.random.seed(42)

    counties = [
        "Harris", "Dallas", "Tarrant", "Bexar", "Travis", "Collin", "Hidalgo",
        "El Paso", "Denton", "Fort Bend", "Montgomery", "Williamson", "Cameron",
        "Nueces", "Lubbock", "Webb", "Jefferson", "Bell", "Galveston", "McLennan",
        "Hays", "Smith", "Brazoria", "Gregg", "Tom Green", "Comal", "Bastrop",
        "Guadalupe", "Midland", "Ector"
    ]

    records = []
    for county in counties:
        base_vax_rate = np.random.uniform(0.35, 0.85)
        for week in range(n_weeks):
            vax_rate = min(base_vax_rate + week * 0.003 + np.random.normal(0, 0.01), 0.95)
            # Counties with higher vax rates have lower infection rates
            infection_base = 500 * (1 - 0.25 * (vax_rate > 0.70)) * np.random.lognormal(0, 0.3)
            population = np.random.randint(50_000, 4_500_000)
            records.append({
                "county": county,
                "week": week,
                "population": population,
                "new_cases": max(0, int(infection_base)),
                "vaccination_rate": round(vax_rate, 4),
                "cumulative_deaths": max(0, int(infection_base * 0.012 * week)),
                "icu_capacity_pct": round(np.random.uniform(0.4, 0.95), 3),
                "median_age": round(np.random.uniform(30, 45), 1),
                "poverty_rate": round(np.random.uniform(0.08, 0.32), 3),
            })

    return pd.DataFrame(records)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate the COVID dataset."""
    initial_rows = len(df)

    # Drop duplicates
    df = df.drop_duplicates()

    # Remove rows with null critical fields
    critical_cols = ["county", "new_cases", "vaccination_rate"]
    df = df.dropna(subset=critical_cols)

    # Clip vaccination rate to valid range
    df["vaccination_rate"] = df["vaccination_rate"].clip(0, 1)

    # Remove negative case counts
    df = df[df["new_cases"] >= 0]

    # Derive infection rate per 100k
    df["infection_rate_per_100k"] = (df["new_cases"] / df["population"]) * 100_000

    # Classify vaccination tier
    df["vax_tier"] = pd.cut(
        df["vaccination_rate"],
        bins=[0, 0.40, 0.55, 0.70, 1.0],
        labels=["Low (<40%)", "Moderate (40-55%)", "High (55-70%)", "Very High (>70%)"]
    )

    cleaned_rows = len(df)
    print(f"Data cleaning complete: {initial_rows} → {cleaned_rows} records "
          f"({initial_rows - cleaned_rows} removed)")
    return df


def get_county_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate data to county level for regional analysis."""
    summary = df.groupby("county").agg(
        total_cases=("new_cases", "sum"),
        avg_vaccination_rate=("vaccination_rate", "mean"),
        avg_infection_rate=("infection_rate_per_100k", "mean"),
        population=("population", "first"),
        weeks_tracked=("week", "count"),
    ).reset_index()

    summary["high_vax"] = summary["avg_vaccination_rate"] > 0.70
    return summary.sort_values("avg_infection_rate", ascending=False)


if __name__ == "__main__":
    df_raw = load_covid_data()
    df_clean = clean_data(df_raw)
    summary = get_county_summary(df_clean)

    print(f"\nDataset shape: {df_clean.shape}")
    print(f"Counties analyzed: {df_clean['county'].nunique()}")
    print(f"Weeks tracked: {df_clean['week'].nunique()}")
    print("\nTop 5 counties by infection rate:")
    print(summary[["county", "avg_vaccination_rate", "avg_infection_rate"]].head())
