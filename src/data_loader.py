"""Load and prepare datasets for analysis."""
import os
import pandas as pd

_RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

# ── Deal-size analysis (original SaaS startup dataset) ───────────────────────

SIZE_BINS = [0, 5_000, 15_000, 30_000, 50_000, 75_000, 150_000]
SIZE_LABELS = ["<$5K", "$5K-$15K", "$15K-$30K", "$30K-$50K", "$50K-$75K", "$75K+"]


def load_pipeline_data(include_zero_value=False):
    """Load the SaaS startup pipeline CSV for deal-size analysis."""
    df = pd.read_csv(os.path.join(_RAW, "Sales_Pipeline_SaaS_Startup.csv"))
    df.columns = [c.replace("\n", " ") for c in df.columns]
    df["is_won"] = df["Opportunity Status"] == "Won"
    df["Deal Size Bucket"] = pd.cut(
        df["Opportunity Size (USD)"], bins=SIZE_BINS,
        labels=SIZE_LABELS, include_lowest=True,
    )
    if not include_zero_value:
        df = df[df["Opportunity Size (USD)"] > 0].copy()
    return df


# ── Weighted funnel analysis (Maven CRM dataset) ─────────────────────────────

STAGE_ORDER = ["Prospecting", "Engaging", "Won", "Lost"]


def load_crm_data():
    """Load and join the Maven CRM dataset. Returns a single merged DataFrame.

    Joins sales_pipeline with products (for sales_price), sales_teams
    (for manager/region), and accounts (for sector).

    Derived columns
    ---------------
    - engage_date, close_date : datetime
    - is_won, is_closed : bool
    - expected_value : product sales_price (used for open deals)
    - cycle_days : days from engage to close (closed deals only)
    """
    pipe = pd.read_csv(os.path.join(_RAW, "sales_pipeline.csv"))
    prod = pd.read_csv(os.path.join(_RAW, "products.csv"))
    teams = pd.read_csv(os.path.join(_RAW, "sales_teams.csv"))
    acct = pd.read_csv(os.path.join(_RAW, "accounts.csv"))

    # Normalise product names for join (dataset has "GTXPro" vs "GTX Pro")
    prod_map = {p: p for p in prod["product"]}
    prod_map["GTXPro"] = "GTX Pro"
    pipe["product_clean"] = pipe["product"].map(lambda x: prod_map.get(x, x))

    # Merge
    df = pipe.merge(
        prod.rename(columns={"product": "product_clean"}),
        on="product_clean", how="left",
    )
    df = df.merge(teams, on="sales_agent", how="left")
    df = df.merge(acct, left_on="account", right_on="account", how="left")

    # Parse dates
    df["engage_date"] = pd.to_datetime(df["engage_date"])
    df["close_date"] = pd.to_datetime(df["close_date"])

    # Derived flags
    df["is_won"] = df["deal_stage"] == "Won"
    df["is_closed"] = df["deal_stage"].isin(["Won", "Lost"])

    # Expected value for open deals = product list price
    df["expected_value"] = df["sales_price"]

    # Cycle time (closed deals only)
    mask = df["is_closed"] & df["engage_date"].notna() & df["close_date"].notna()
    df.loc[mask, "cycle_days"] = (df.loc[mask, "close_date"] - df.loc[mask, "engage_date"]).dt.days

    return df
