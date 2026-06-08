# COVID-19 Analytics Platform

An end-to-end analytics platform analyzing Texas COVID-19 infection, vaccination, and demographic data across 500K+ records and 30+ regions.

## Overview

This project integrates Texas COVID-19 datasets to uncover regional patterns, vaccination impact, and demographic correlations. Key findings include a **25% lower infection rate** in counties with vaccination rates >70%, validated through rigorous hypothesis testing.

## Features

- Data ingestion and cleaning pipeline for Texas COVID-19 open datasets
- Hypothesis testing (t-tests, chi-square) on vaccination vs. infection rates
- RFM-style regional segmentation by risk level
- Interactive Tableau dashboard specifications (heatmaps, trend graphs, animated timelines)
- 30+ county-level analysis across Texas

## Tech Stack

- **Python** — Pandas, NumPy, SciPy, Matplotlib, Seaborn
- **Statistical Methods** — Two-sample t-test, Chi-square, Correlation analysis
- **Visualization** — Tableau (dashboard specs), Matplotlib/Seaborn (EDA)
- **Data Source** — Texas DSHS COVID-19 Open Data

## Project Structure

```
covid19-analytics-platform/
├── src/
│   ├── data_loader.py          # Data ingestion & cleaning
│   ├── hypothesis_testing.py   # Statistical tests
│   ├── regional_analysis.py    # County-level segmentation
│   └── visualizations.py       # Charts and plots
├── notebooks/
│   └── covid_eda.ipynb         # Exploratory data analysis
├── data/
│   └── README.md               # Data sourcing instructions
├── requirements.txt
└── README.md
```

## Key Results

| Metric | Value |
|--------|-------|
| Records analyzed | 500K+ |
| Regions covered | 30+ Texas counties |
| Dashboards built | 5+ |
| Infection rate reduction (vax >70%) | 25% lower |
| Statistical significance | p < 0.01 |

## Setup

```bash
pip install -r requirements.txt
python src/data_loader.py
python src/hypothesis_testing.py
```

## Statistical Findings

- **Hypothesis**: Counties with vaccination rates >70% have significantly lower COVID-19 infection rates
- **Test**: Two-sample independent t-test
- **Result**: p-value < 0.01, reject null hypothesis
- **Effect size**: 25% lower mean infection rate in high-vaccination counties
