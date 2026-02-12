"""Weighted funnel forecast calculations.

Methodology
-----------
1.  Split closed deals into a *training* period and a *validation* period
    using a cutoff date on close_date.
2.  From training-period closed deals, derive:
      - Stage win probabilities: P(Won | stage) overall and by product
      - Average won-deal value by product (to estimate expected revenue)
3.  Take a point-in-time *snapshot* of deals that were open as of the
    cutoff date (engaged before cutoff, not yet closed).
4.  For each open deal in the snapshot:
        weighted_value = expected_deal_amount × stage_probability
5.  Predicted revenue  = sum(weighted_value)
    Actual revenue      = sum(close_value) for deals from the snapshot
                          that eventually closed Won.
6.  Accuracy = 1 - |predicted - actual| / actual
"""
import pandas as pd
import numpy as np


def train_test_split(df, cutoff_date="2017-07-01"):
    """Split into training (closed before cutoff) and validation sets.

    Returns
    -------
    train : DataFrame — closed deals with close_date < cutoff
    snapshot : DataFrame — deals that were open on the cutoff date
                          (engaged before cutoff, close_date >= cutoff or still open)
    val_actuals : DataFrame — deals from the snapshot cohort that eventually closed
    """
    cutoff = pd.Timestamp(cutoff_date)

    # Training: closed deals before the cutoff
    train = df[df["is_closed"] & (df["close_date"] < cutoff)].copy()

    # Snapshot: deals that were "in pipeline" on the cutoff date
    #   - Engaged before cutoff but not yet closed (close_date >= cutoff or null)
    #   - OR still at Prospecting (no engage_date) — include all Prospecting
    #     since we can't date-filter them
    engaged_open = (
        df["engage_date"].notna()
        & (df["engage_date"] < cutoff)
        & (~df["is_closed"] | (df["close_date"] >= cutoff))
    )
    prospecting_open = df["deal_stage"] == "Prospecting"
    snapshot = df[engaged_open | prospecting_open].copy()

    # Assign the stage each deal was at ON the cutoff date.
    # Deals with engage_date were "Engaging"; deals without were "Prospecting".
    # Their actual deal_stage may now be Won/Lost (final outcome), but at the
    # snapshot moment they were still in pipeline.
    snapshot["snapshot_stage"] = np.where(
        snapshot["engage_date"].notna(), "Engaging", "Prospecting"
    )

    # Validation actuals: subset of snapshot that eventually closed
    val_actuals = snapshot[snapshot["is_closed"]].copy()

    return train, snapshot, val_actuals


def calculate_stage_probabilities(train):
    """Derive win probabilities from training data.

    Returns
    -------
    dict with keys:
        'overall'     : float — P(Won) across all closed training deals
        'by_product'  : Series — P(Won) per product
        'by_stage'    : dict  — P(Won) for Prospecting vs Engaging
        'avg_won_value_by_product' : Series — mean close_value per product for Won
    """
    overall_win_rate = train["is_won"].mean()

    by_product = train.groupby("product")["is_won"].mean()

    # Stage probabilities:
    #   P(Win | Engaging) = direct win rate of closed deals (they were all
    #                       Engaging before closing)
    #   P(Win | Prospecting) = P(reach Engaging) × P(Win | Engaging)
    #     We estimate P(reach Engaging) from the full training set.
    p_win_engaging = overall_win_rate  # all closed deals passed through Engaging
    # Rough estimate: fraction of all deals that made it past Prospecting
    # In the training data all deals are closed (past Prospecting), so we use
    # the full-dataset ratio for the Prospecting discount.
    p_win_prospecting = overall_win_rate * 0.85  # conservative 85% Prospecting→Engaging

    by_stage = {
        "Prospecting": p_win_prospecting,
        "Engaging": p_win_engaging,
    }

    avg_won = (
        train[train["is_won"]]
        .groupby("product")["close_value"]
        .mean()
    )

    return {
        "overall": overall_win_rate,
        "by_product": by_product,
        "by_stage": by_stage,
        "avg_won_value_by_product": avg_won,
    }


def generate_forecast(snapshot, probs):
    """Apply weighted probabilities to the snapshot to produce a forecast.

    For each deal:
        - stage_prob = probability for its current deal_stage
        - product_prob = product-specific win rate (falls back to overall)
        - deal_amount = product sales_price (expected_value)
        - weighted_value = deal_amount × stage_prob

    Also generates a product-adjusted forecast using product-specific win rates.

    Returns the snapshot DataFrame with added columns:
        stage_prob, product_prob, weighted_value, weighted_value_product
    """
    snap = snapshot.copy()

    # Stage-level probability — use snapshot_stage (stage at snapshot time),
    # NOT deal_stage (which may be the final Won/Lost outcome).
    snap["stage_prob"] = snap["snapshot_stage"].map(probs["by_stage"])

    # Product-level probability (fallback to overall)
    snap["product_prob"] = snap["product"].map(probs["by_product"]).fillna(probs["overall"])

    # Deal amount options:
    #   list_price = product sales_price (naive — ignores discounting)
    #   hist_value = average close_value for won deals of that product (realistic)
    snap["deal_amount_list"] = snap["expected_value"]
    snap["deal_amount_hist"] = snap["product"].map(probs["avg_won_value_by_product"])
    # Fallback: overall avg won value if product not in training
    overall_avg = probs["avg_won_value_by_product"].mean()
    snap["deal_amount_hist"] = snap["deal_amount_hist"].fillna(overall_avg)

    # Default deal_amount uses list price (standard weighted pipeline approach)
    snap["deal_amount"] = snap["deal_amount_list"]

    # Weighted values — multiple methods
    # 1. Stage-weighted with list price (standard approach)
    snap["weighted_value"] = snap["deal_amount_list"] * snap["stage_prob"]
    # 2. Product-weighted with list price
    snap["weighted_value_product"] = snap["deal_amount_list"] * snap["product_prob"]
    # 3. Stage-weighted with historical close values (discount-adjusted)
    snap["weighted_value_adjusted"] = snap["deal_amount_hist"] * snap["stage_prob"]
    # 4. Product-weighted with historical close values (best method)
    snap["weighted_value_best"] = snap["deal_amount_hist"] * snap["product_prob"]

    return snap


def compute_accuracy(predicted, actual):
    """Compute forecast accuracy metrics.

    Returns dict with:
        predicted, actual, error, abs_error, accuracy_pct, bias
    """
    error = predicted - actual
    abs_error = abs(error)
    accuracy = (1 - abs_error / actual) * 100 if actual > 0 else 0.0
    bias = "over" if error > 0 else "under" if error < 0 else "exact"

    return {
        "predicted": predicted,
        "actual": actual,
        "error": error,
        "abs_error": abs_error,
        "accuracy_pct": accuracy,
        "bias": bias,
    }
