# Weighted Funnel Analysis — CLAUDE.md

## Project Overview

This project is an empirical study measuring the accuracy of weighted sales funnel forecasting against actual deal outcomes. Using a real SaaS sales pipeline dataset, we calculate stage-based probabilities, generate weighted revenue forecasts, and validate those forecasts against what actually closed. The goal is to produce a reproducible, data-driven analysis that others can reference when evaluating the weighted funnel technique.

## Research Question

**How accurate is the weighted pipeline forecasting method when applied to real B2B SaaS sales data, and where does it succeed or fail?**

### Sub-questions

- What forecast accuracy (%) does the weighted funnel achieve compared to actual closed revenue?
- Which pipeline stages are most/least predictive of actual outcomes?
- How does accuracy vary by deal size, sales rep, or time period?
- How do data-derived stage probabilities compare to commonly used default probabilities?

## Dataset

- **Source**: Kaggle — "Sales Pipeline Conversion at a SaaS Startup" (or similar pipeline dataset with won/lost outcomes)
- **Location**: `data/` directory
- **Key requirement**: Dataset MUST include deal outcome (won/lost/open) so we can validate predictions against actuals

## Methodology

### Phase 1: Data Exploration & Cleaning

- Load and profile the dataset (row counts, column types, missing values, distributions)
- Identify key columns: deal ID, stage, amount, close date, outcome (won/lost), sales rep, product
- Clean and standardize stage names
- Document any data quality issues

### Phase 2: Historical Probability Calculation

- Split data into **training period** (earlier deals) and **validation period** (later deals)
- From training period, calculate:
  - Stage-to-stage conversion rates (transition matrix)
  - Overall win rate by stage (what % of deals at each stage eventually closed won)
  - Average deal value by stage
- These become the "weights" for the weighted funnel

### Phase 3: Weighted Funnel Forecast

- For each open deal in the validation period at a point-in-time snapshot:
  - Apply the stage probability from Phase 2
  - Calculate: `weighted_value = deal_amount × stage_probability`
  - Sum all weighted values = **predicted revenue**
- Compare predicted revenue to **actual closed-won revenue** in the validation period

### Phase 4: Accuracy Measurement

- Calculate forecast accuracy: `1 - |predicted - actual| / actual`
- Break down accuracy by:
  - Stage (which stages over/under-predict?)
  - Deal size bucket (small/medium/large)
  - Sales rep
  - Time period (monthly/quarterly)
- Compare against industry benchmarks (CSO Insights reports ~50-75% accuracy for weighted pipeline)

### Phase 5: Visualization & Reporting

- Funnel visualization with stage counts, conversion rates, and weighted values
- Predicted vs. actual revenue chart
- Accuracy heatmap by stage and deal size
- Stage transition (Sankey) diagram
- Summary statistics table

## Tech Stack

- **Language**: Python 3
- **Data**: pandas, numpy
- **Visualization**: matplotlib, seaborn, plotly (for interactive charts)
- **Output**: Jupyter notebook + standalone Python scripts + markdown report

## Project Structure

```
weighted-funnel-analysis/
├── CLAUDE.md              # This file — project context for Claude Code
├── README.md              # Public-facing project documentation
├── data/
│   └── raw/               # Original dataset (CSV from Kaggle)
├── notebooks/
│   └── analysis.ipynb     # Main analysis notebook
├── src/
│   ├── data_loader.py     # Load and clean dataset
│   ├── funnel.py          # Weighted funnel calculations
│   ├── validation.py      # Forecast vs. actual comparison
│   └── visualizations.py  # All chart/plot functions
├── outputs/
│   ├── figures/           # Generated charts and plots
│   └── report.md          # Final analysis report with findings
├── requirements.txt       # Python dependencies
└── .gitignore
```

## Workflow

Follow this sequence for each work session:

1. **Research** — Review data, check assumptions
2. **Plan** — Outline what to build before writing code
3. **Implement** — Write modular, tested code
4. **Verify** — Run and validate outputs make sense
5. **Commit** — Clear commit messages describing what changed

## Quality Checks

Before considering any phase complete:

- [ ] Code runs without errors
- [ ] Output values are sanity-checked (e.g., probabilities between 0-1, no negative revenue)
- [ ] Visualizations have proper labels, titles, and legends
- [ ] Methodology decisions are documented in the notebook/report
- [ ] Edge cases handled (missing data, zero-value deals, single-deal stages)

## Key References

- CSO Insights: 74% of sales orgs use weighted pipeline; fewer than 50% achieve >75% accuracy
- CSO Insights: Weighted pipeline forecasts are often ~50% accurate
- Companies reviewing weighted pipeline regularly improve accuracy by up to 28%
- McKinsey: AI forecasting can improve accuracy by up to 15% over weighted pipeline
- Industry benchmark for good forecast accuracy: 85%+ (best-in-class: 90-95%)

## Notes for Claude Code

- Start with Phase 1 before jumping to calculations — data quality drives everything
- If the dataset doesn't have explicit won/lost outcomes, we need to derive them or find a different dataset
- Keep functions modular so individual components can be reused or tested independently
- When generating visualizations, save to `outputs/figures/` AND display inline
- Write the final report as markdown in `outputs/report.md` summarizing findings
- Use descriptive variable names — this is meant to be read by others
