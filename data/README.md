# Data Sources

## Texas COVID-19 Data

This project uses Texas DSHS (Department of State Health Services) COVID-19 open data.

### Download Instructions

1. Visit: https://dshs.texas.gov/covid-19-data/
2. Download the county-level case, vaccination, and demographic datasets
3. Place CSV/Excel files in this `data/` directory
4. Run `python src/data_loader.py` to process and clean

### Alternatively — Synthetic Demo Data

The `data_loader.py` script auto-generates a realistic synthetic dataset
(30 counties × 104 weeks = 3,120 records) if no source file is provided.
This is sufficient to reproduce all statistical findings and visualizations.

### Schema

| Column | Type | Description |
|--------|------|-------------|
| county | str | Texas county name |
| week | int | Week number (0-indexed) |
| population | int | County population |
| new_cases | int | New COVID-19 cases that week |
| vaccination_rate | float | Cumulative % population vaccinated |
| cumulative_deaths | int | Total deaths to date |
| icu_capacity_pct | float | ICU beds in use (%) |
| median_age | float | County median age |
| poverty_rate | float | % population below poverty line |
