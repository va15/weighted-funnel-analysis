"""Forecast validation — compare weighted funnel predictions to actuals.

Provides breakdowns by product, sales rep, region, and monthly period,
plus comparison against naive benchmark forecasts.
"""
import pandas as pd
import numpy as np
from funnel import compute_accuracy


def overall_accuracy(forecast_df, val_actuals):
    """Compare total predicted revenue vs total actual won revenue."""
    actual = val_actuals[val_actuals["is_won"]]["close_value"].sum()

    return {
        "stage_weighted": compute_accuracy(
            forecast_df["weighted_value"].sum(), actual),
        "product_weighted": compute_accuracy(
            forecast_df["weighted_value_product"].sum(), actual),
        "stage_adjusted": compute_accuracy(
            forecast_df["weighted_value_adjusted"].sum(), actual),
        "product_adjusted": compute_accuracy(
            forecast_df["weighted_value_best"].sum(), actual),
    }


def accuracy_by_dimension(forecast_df, val_actuals, dimension, value_col="weighted_value_adjusted"):
    """Accuracy breakdown by a given column (product, sales_agent, etc.)."""
    predicted = forecast_df.groupby(dimension)[value_col].sum()
    actual = (
        val_actuals[val_actuals["is_won"]]
        .groupby(dimension)["close_value"]
        .sum()
        .reindex(predicted.index, fill_value=0)
    )

    rows = []
    for key in predicted.index:
        p, a = predicted[key], actual[key]
        acc = compute_accuracy(p, a)
        acc[dimension] = key
        rows.append(acc)

    return pd.DataFrame(rows).set_index(dimension)


def accuracy_by_month(forecast_df, val_actuals, value_col="weighted_value_adjusted"):
    """Accuracy breakdown by close month (for deals that did close)."""
    actuals_won = val_actuals[val_actuals["is_won"]].copy()
    actuals_won["close_month"] = actuals_won["close_date"].dt.to_period("M")

    monthly_actual = actuals_won.groupby("close_month")["close_value"].sum()

    rows = []
    for month in sorted(monthly_actual.index):
        a = monthly_actual[month]
        month_deals = actuals_won[actuals_won["close_month"] == month]
        month_ids = set(month_deals["opportunity_id"])
        month_pred = forecast_df[
            forecast_df["opportunity_id"].isin(month_ids)
        ][value_col].sum()

        acc = compute_accuracy(month_pred, a)
        acc["month"] = str(month)
        rows.append(acc)

    return pd.DataFrame(rows).set_index("month")


def naive_benchmarks(forecast_df, val_actuals):
    """Compare all forecast methods against naive approaches.

    Methods compared:
    1. Optimistic (100%) — full list price, every deal wins
    2. Flat 50% — list price × 50%
    3. Stage-weighted (list price) — standard weighted pipeline
    4. Stage-weighted (hist. value) — discount-adjusted
    5. Product-adjusted (hist. value) — best method
    """
    actual = val_actuals[val_actuals["is_won"]]["close_value"].sum()

    benchmarks = {
        "Optimistic (100%)": compute_accuracy(
            forecast_df["deal_amount_list"].sum(), actual),
        "Flat 50%": compute_accuracy(
            forecast_df["deal_amount_list"].sum() * 0.50, actual),
        "Stage-wtd (list price)": compute_accuracy(
            forecast_df["weighted_value"].sum(), actual),
        "Stage-wtd (hist. value)": compute_accuracy(
            forecast_df["weighted_value_adjusted"].sum(), actual),
        "Product-adj (hist. value)": compute_accuracy(
            forecast_df["weighted_value_best"].sum(), actual),
    }

    return pd.DataFrame(benchmarks).T
