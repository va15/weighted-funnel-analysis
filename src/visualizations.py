"""Visualization functions for deal-size impact analysis."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Consistent style
PALETTE = sns.color_palette("muted")
COLOR_WON = PALETTE[2]   # green
COLOR_LOST = PALETTE[3]  # red
COLOR_BAR = PALETTE[0]   # blue
sns.set_theme(style="whitegrid", font_scale=1.1)

SIZE_ORDER = ["<$5K", "$5K-$15K", "$15K-$30K", "$30K-$50K", "$50K-$75K", "$75K+"]


def _save(fig, filename):
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ── 1. Win Rate by Deal Size ────────────────────────────────────────────────

def plot_win_rate_by_size(df):
    """Horizontal bar chart of win rate per deal-size bucket."""
    rates = (
        df.groupby("Deal Size Bucket", observed=False)["is_won"]
        .mean()
        .reindex(SIZE_ORDER) * 100
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(rates.index, rates.values, color=COLOR_BAR, edgecolor="white")
    for bar, val in zip(bars, rates.values):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontweight="bold")
    ax.set_xlabel("Win Rate (%)")
    ax.set_title("Conversion Rate by Deal Size")
    ax.invert_yaxis()
    ax.set_xlim(0, rates.max() * 1.18)
    fig.tight_layout()
    _save(fig, "01_win_rate_by_size.png")
    return fig


# ── 2. Sales Velocity Box Plots ─────────────────────────────────────────────

def plot_velocity_boxplots(df):
    """Box plots of Sales Velocity by deal size, split by outcome."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(
        data=df, x="Deal Size Bucket", y="Sales Velocity",
        hue="Opportunity Status", order=SIZE_ORDER,
        palette={"Won": COLOR_WON, "Loss": COLOR_LOST},
        fliersize=1.5, linewidth=0.8, ax=ax,
    )
    ax.set_title("Sales Velocity Distribution by Deal Size & Outcome")
    ax.set_xlabel("Deal Size")
    ax.set_ylabel("Sales Velocity (days)")
    ax.legend(title="Outcome")
    fig.tight_layout()
    _save(fig, "02_velocity_boxplots.png")
    return fig


# ── 3. Won vs Lost Median Velocity (Dumbbell) ───────────────────────────────

def plot_velocity_dumbbell(df):
    """Dumbbell chart comparing median velocity for Won vs Lost by size."""
    med = (
        df.groupby(["Deal Size Bucket", "Opportunity Status"], observed=False)["Sales Velocity"]
        .median()
        .unstack()
        .reindex(SIZE_ORDER)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    y_pos = range(len(SIZE_ORDER))

    for i, bucket in enumerate(SIZE_ORDER):
        w, l = med.loc[bucket, "Won"], med.loc[bucket, "Loss"]
        ax.plot([w, l], [i, i], color="grey", linewidth=2, zorder=1)
    ax.scatter(med["Won"], y_pos, color=COLOR_WON, s=90, zorder=2, label="Won")
    ax.scatter(med["Loss"], y_pos, color=COLOR_LOST, s=90, zorder=2, label="Lost")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(SIZE_ORDER)
    ax.invert_yaxis()
    ax.set_xlabel("Median Sales Velocity (days)")
    ax.set_title("Won Deals Close Faster for Small Deals — But Slower for Large Deals")
    ax.legend()
    fig.tight_layout()
    _save(fig, "03_velocity_dumbbell.png")
    return fig


# ── 4. Stage Iterations by Deal Size & Outcome ──────────────────────────────

def plot_iterations_by_size(df):
    """Grouped bar chart of mean stage iterations by size and outcome."""
    means = (
        df.groupby(["Deal Size Bucket", "Opportunity Status"], observed=False)["Sales Stage Iterations"]
        .mean()
        .unstack()
        .reindex(SIZE_ORDER)
    )

    x = np.arange(len(SIZE_ORDER))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, means["Won"], width, label="Won", color=COLOR_WON)
    ax.bar(x + width / 2, means["Loss"], width, label="Lost", color=COLOR_LOST)

    ax.set_xticks(x)
    ax.set_xticklabels(SIZE_ORDER)
    ax.set_ylabel("Mean Stage Iterations")
    ax.set_title("Larger Won Deals Require More Stage Iterations")
    ax.legend()
    fig.tight_layout()
    _save(fig, "04_iterations_by_size.png")
    return fig


# ── 5. Revenue Concentration ────────────────────────────────────────────────

def plot_revenue_concentration(df):
    """Bar chart showing won revenue and deal count by size bucket."""
    won = df[df["is_won"]]
    rev = (
        won.groupby("Deal Size Bucket", observed=False)["Opportunity Size (USD)"]
        .agg(["sum", "count"])
        .reindex(SIZE_ORDER)
    )
    total_rev = rev["sum"].sum()
    rev["pct"] = rev["sum"] / total_rev * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(rev.index, rev["sum"] / 1e6, color=COLOR_BAR, edgecolor="white")
    for bar, pct, cnt in zip(bars, rev["pct"], rev["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{pct:.1f}%\n({cnt:,} deals)", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Won Revenue ($M)")
    ax.set_xlabel("Deal Size")
    ax.set_title("Revenue Concentration by Deal Size")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:.0f}M"))
    fig.tight_layout()
    _save(fig, "05_revenue_concentration.png")
    return fig


# ── 6. Win Rate Heatmap: Deal Size x Channel ────────────────────────────────

def plot_channel_heatmap(df):
    """Annotated heatmap of win rate by deal size and sales channel."""
    ct = pd.crosstab(df["B2B Sales Medium"], df["Deal Size Bucket"])
    wins = pd.crosstab(df["B2B Sales Medium"], df["Deal Size Bucket"], values=df["is_won"], aggfunc="sum")
    rates = (wins / ct * 100).reindex(columns=SIZE_ORDER)

    # Only keep channels with enough data
    channel_order = ct.sum(axis=1).sort_values(ascending=False).index
    rates = rates.reindex(channel_order)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(rates, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5,
                cbar_kws={"label": "Win Rate (%)"}, ax=ax)
    ax.set_title("Win Rate (%) by Deal Size and Sales Channel")
    ax.set_ylabel("Sales Channel")
    ax.set_xlabel("Deal Size")
    fig.tight_layout()
    _save(fig, "06_channel_heatmap.png")
    return fig


# ── 7. Win Rate Heatmap: Deal Size x Product ────────────────────────────────

def plot_product_heatmap(df):
    """Annotated heatmap of win rate by deal size and product."""
    ct = pd.crosstab(df["Technology Primary"], df["Deal Size Bucket"])
    wins = pd.crosstab(df["Technology Primary"], df["Deal Size Bucket"], values=df["is_won"], aggfunc="sum")
    rates = (wins / ct * 100).reindex(columns=SIZE_ORDER)

    product_order = ct.sum(axis=1).sort_values(ascending=False).index
    rates = rates.reindex(product_order)

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(rates, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5,
                cbar_kws={"label": "Win Rate (%)"}, ax=ax)
    ax.set_title("Win Rate (%) by Deal Size and Product")
    ax.set_ylabel("Product")
    ax.set_xlabel("Deal Size")
    fig.tight_layout()
    _save(fig, "07_product_heatmap.png")
    return fig


# ── 8. Volume + Win Rate Combo ───────────────────────────────────────────────

def plot_volume_winrate_combo(df):
    """Dual-axis chart: deal volume (bars) and win rate (line) by size."""
    counts = df.groupby("Deal Size Bucket", observed=False).size().reindex(SIZE_ORDER)
    rates = df.groupby("Deal Size Bucket", observed=False)["is_won"].mean().reindex(SIZE_ORDER) * 100

    fig, ax1 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(SIZE_ORDER))

    ax1.bar(x, counts.values, color=COLOR_BAR, alpha=0.7, label="Deal Count")
    ax1.set_ylabel("Number of Deals", color=COLOR_BAR)
    ax1.set_xticks(x)
    ax1.set_xticklabels(SIZE_ORDER)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}K"))

    ax2 = ax1.twinx()
    ax2.plot(x, rates.values, color=COLOR_LOST, marker="o", linewidth=2.5, label="Win Rate")
    ax2.set_ylabel("Win Rate (%)", color=COLOR_LOST)
    for i, r in enumerate(rates.values):
        ax2.annotate(f"{r:.1f}%", (x[i], r), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontweight="bold", color=COLOR_LOST)

    ax1.set_xlabel("Deal Size")
    ax1.set_title("Deal Volume vs. Conversion Rate by Deal Size")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    _save(fig, "08_volume_winrate_combo.png")
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# WEIGHTED FUNNEL ANALYSIS CHARTS (Maven CRM dataset)
# ═══════════════════════════════════════════════════════════════════════════════

COLOR_PRED = PALETTE[1]   # orange
COLOR_ACT = PALETTE[0]    # blue
COLOR_BENCH = PALETTE[4]  # purple


# ── F1. Funnel Stage Counts & Win Rates ──────────────────────────────────────

def plot_funnel_overview(df):
    """Horizontal funnel showing deal counts and win rates by stage."""
    closed = df[df["is_closed"]]
    total = len(closed)
    won = closed["is_won"].sum()
    lost = total - won

    stages = ["All Closed Deals", "Won", "Lost"]
    counts = [total, int(won), int(lost)]
    colors = [COLOR_BAR, COLOR_WON, COLOR_LOST]

    fig, ax = plt.subplots(figsize=(9, 3.5))
    bars = ax.barh(stages, counts, color=colors, edgecolor="white")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
                f"{cnt:,}", va="center", fontweight="bold")
    ax.set_xlabel("Number of Deals")
    ax.set_title(f"Pipeline Outcomes  —  {won/total*100:.1f}% Win Rate")
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts) * 1.15)
    fig.tight_layout()
    _save(fig, "f01_funnel_overview.png")
    return fig


# ── F2. Win Rate by Product ──────────────────────────────────────────────────

def plot_win_rate_by_product(df):
    """Bar chart of win rate and deal count per product."""
    closed = df[df["is_closed"]]
    stats = closed.groupby("product").agg(
        win_rate=("is_won", "mean"),
        count=("is_won", "count"),
    ).sort_values("count", ascending=True)
    stats["win_rate"] *= 100

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(stats.index, stats["win_rate"], color=COLOR_BAR, edgecolor="white")
    for bar, (_, row) in zip(bars, stats.iterrows()):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{row['win_rate']:.1f}%  (n={int(row['count']):,})",
                va="center", fontsize=9)
    ax.set_xlabel("Win Rate (%)")
    ax.set_title("Win Rate by Product")
    ax.set_xlim(0, stats["win_rate"].max() * 1.25)
    fig.tight_layout()
    _save(fig, "f02_win_rate_by_product.png")
    return fig


# ── F3. Predicted vs Actual Revenue ──────────────────────────────────────────

def plot_predicted_vs_actual(benchmarks_df):
    """Grouped bar chart comparing forecast methods against actual revenue."""
    methods = benchmarks_df.index.tolist()
    predicted = benchmarks_df["predicted"].values
    actual_val = benchmarks_df["actual"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(methods))
    bars = ax.bar(x, predicted, color=[COLOR_BENCH, PALETTE[5], COLOR_PRED, COLOR_WON],
                  edgecolor="white", width=0.6)
    ax.axhline(actual_val, color=COLOR_LOST, linestyle="--", linewidth=2, label=f"Actual: ${actual_val:,.0f}")

    for bar, val in zip(bars, predicted):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + actual_val * 0.02,
                f"${val:,.0f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("Revenue ($)")
    ax.set_title("Forecast Methods vs. Actual Revenue")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}K"))
    fig.tight_layout()
    _save(fig, "f03_predicted_vs_actual.png")
    return fig


# ── F4. Accuracy Comparison Bar ──────────────────────────────────────────────

def plot_accuracy_comparison(benchmarks_df):
    """Horizontal bar chart of accuracy % for each method."""
    fig, ax = plt.subplots(figsize=(9, 4))
    methods = benchmarks_df.index.tolist()
    acc = benchmarks_df["accuracy_pct"].values
    colors = [COLOR_BENCH, PALETTE[5], COLOR_PRED, COLOR_WON]

    bars = ax.barh(methods, acc, color=colors, edgecolor="white")
    for bar, val in zip(bars, acc):
        label = f"{val:.1f}%" if val > 0 else f"{val:.1f}%"
        ax.text(max(bar.get_width(), 0) + 1, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontweight="bold")

    ax.axvline(75, color="grey", linestyle=":", label="75% benchmark")
    ax.axvline(85, color="grey", linestyle="--", label="85% best-practice")
    ax.set_xlabel("Forecast Accuracy (%)")
    ax.set_title("Forecast Accuracy by Method")
    ax.legend(fontsize=8)
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, "f04_accuracy_comparison.png")
    return fig


# ── F5. Accuracy by Product ─────────────────────────────────────────────────

def plot_accuracy_by_product(acc_by_product):
    """Bar chart of forecast accuracy per product."""
    acc = acc_by_product.sort_values("accuracy_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [COLOR_WON if v > 0 else COLOR_LOST for v in acc["accuracy_pct"]]
    bars = ax.barh(acc.index, acc["accuracy_pct"], color=colors, edgecolor="white")
    for bar, val in zip(bars, acc["accuracy_pct"]):
        x_pos = max(bar.get_width(), 0) + 1
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")

    ax.axvline(75, color="grey", linestyle=":", alpha=0.7)
    ax.set_xlabel("Forecast Accuracy (%)")
    ax.set_title("Weighted Funnel Accuracy by Product")
    fig.tight_layout()
    _save(fig, "f05_accuracy_by_product.png")
    return fig


# ── F6. Stage Probability Comparison ────────────────────────────────────────

def plot_stage_probabilities(probs):
    """Bar chart comparing data-derived vs common default probabilities."""
    stages = ["Prospecting", "Engaging"]
    derived = [probs["by_stage"]["Prospecting"] * 100, probs["by_stage"]["Engaging"] * 100]
    defaults = [20, 40]  # common industry defaults

    x = np.arange(len(stages))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, derived, width, label="Data-Derived", color=COLOR_PRED)
    ax.bar(x + width / 2, defaults, width, label="Industry Defaults", color=PALETTE[5])

    for i in range(len(stages)):
        ax.text(x[i] - width / 2, derived[i] + 1, f"{derived[i]:.1f}%", ha="center", fontsize=10, fontweight="bold")
        ax.text(x[i] + width / 2, defaults[i] + 1, f"{defaults[i]:.0f}%", ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Win Probability (%)")
    ax.set_title("Data-Derived vs. Industry Default Stage Probabilities")
    ax.legend()
    fig.tight_layout()
    _save(fig, "f06_stage_probabilities.png")
    return fig


# ── F7. Win Rate by Sales Rep (Top/Bottom) ──────────────────────────────────

def plot_win_rate_by_rep(df, top_n=10):
    """Bar chart of win rates for top and bottom reps (min 20 closed deals)."""
    closed = df[df["is_closed"]]
    stats = closed.groupby("sales_agent").agg(
        win_rate=("is_won", "mean"),
        count=("is_won", "count"),
    )
    stats = stats[stats["count"] >= 20].copy()
    stats["win_rate"] *= 100

    top = stats.nlargest(top_n // 2, "win_rate")
    bottom = stats.nsmallest(top_n // 2, "win_rate")
    show = pd.concat([bottom, top]).sort_values("win_rate")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [COLOR_WON if r >= stats["win_rate"].median() else COLOR_LOST
              for r in show["win_rate"]]
    bars = ax.barh(show.index, show["win_rate"], color=colors, edgecolor="white")
    for bar, (_, row) in zip(bars, show.iterrows()):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{row['win_rate']:.1f}%  (n={int(row['count'])})",
                va="center", fontsize=8)

    ax.axvline(stats["win_rate"].median(), color="grey", ls="--", label="Median")
    ax.set_xlabel("Win Rate (%)")
    ax.set_title("Win Rate by Sales Rep (Top & Bottom 5)")
    ax.legend()
    fig.tight_layout()
    _save(fig, "f07_win_rate_by_rep.png")
    return fig


# ── F8. Monthly Accuracy Trend ──────────────────────────────────────────────

def plot_monthly_accuracy(monthly_acc):
    """Line chart of forecast accuracy by month."""
    fig, ax = plt.subplots(figsize=(9, 4))
    months = monthly_acc.index.tolist()
    acc = monthly_acc["accuracy_pct"].values

    ax.plot(months, acc, marker="o", linewidth=2.5, color=COLOR_PRED)
    for i, (m, a) in enumerate(zip(months, acc)):
        ax.annotate(f"{a:.1f}%", (m, a), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontweight="bold")

    ax.axhline(75, color="grey", ls=":", alpha=0.7, label="75% benchmark")
    ax.axhline(85, color="grey", ls="--", alpha=0.7, label="85% best-practice")
    ax.set_ylabel("Forecast Accuracy (%)")
    ax.set_xlabel("Close Month")
    ax.set_title("Weighted Funnel Forecast Accuracy by Month")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "f08_monthly_accuracy.png")
    return fig
