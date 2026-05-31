"""
visualization.py — All plotting functions for Market Basket Analysis.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import networkx as nx
from matplotlib.colors import LinearSegmentedColormap

logger = logging.getLogger(__name__)

# ─── Style ───────────────────────────────────────────────────────────────────

PALETTE = {
    "bg":       "#0f1117",
    "card":     "#1a1d2e",
    "accent1":  "#6c63ff",
    "accent2":  "#f7c59f",
    "accent3":  "#43d9ad",
    "text":     "#e8e8f0",
    "muted":    "#6b7280",
}

CMAP_PURPLE = LinearSegmentedColormap.from_list(
    "purple_gold", ["#1a1d2e", "#6c63ff", "#f7c59f"]
)

def _apply_dark_style(fig, ax_list):
    """Apply unified dark theme to a figure."""
    fig.patch.set_facecolor(PALETTE["bg"])
    for ax in ax_list:
        ax.set_facecolor(PALETTE["card"])
        ax.tick_params(colors=PALETTE["text"], labelsize=9)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_color(PALETTE["muted"])


# ─── EDA Plots ───────────────────────────────────────────────────────────────

def plot_top_products(df: pd.DataFrame, top_n: int = 20, output_dir: str = None):
    """Horizontal bar chart of the most frequently purchased products."""
    counts = df["Product"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(counts.index[::-1], counts.values[::-1],
                   color=PALETTE["accent1"], edgecolor="none", height=0.7)

    # Gradient colour effect
    for i, bar in enumerate(bars):
        t = i / max(len(bars) - 1, 1)
        bar.set_color(plt.cm.cool(0.2 + 0.6 * t))

    for bar, val in zip(bars, counts.values[::-1]):
        ax.text(val + counts.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", color=PALETTE["text"], fontsize=8)

    ax.set_xlabel("Purchase Frequency", fontsize=10)
    ax.set_title(f"Top {top_n} Most Purchased Products", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlim(0, counts.max() * 1.12)
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    _save(fig, output_dir, "top_products.png")
    return fig


def plot_basket_size_distribution(basket_stats: pd.DataFrame, output_dir: str = None):
    """Distribution of basket sizes with KDE overlay."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax = axes[0]
    sizes = basket_stats["BasketSize"]
    bins = range(1, sizes.max() + 2)
    ax.hist(sizes, bins=bins, color=PALETTE["accent1"], edgecolor=PALETTE["bg"],
            linewidth=0.5, align="left", rwidth=0.8)
    ax.axvline(sizes.mean(), color=PALETTE["accent2"], linestyle="--", linewidth=1.5,
               label=f"Mean: {sizes.mean():.1f}")
    ax.axvline(sizes.median(), color=PALETTE["accent3"], linestyle="--", linewidth=1.5,
               label=f"Median: {sizes.median():.1f}")
    ax.set_xlabel("Items per Basket")
    ax.set_ylabel("Number of Transactions")
    ax.set_title("Basket Size Distribution")
    ax.legend(facecolor=PALETTE["card"], labelcolor=PALETTE["text"], fontsize=8)

    # Spend distribution
    ax2 = axes[1]
    spend = basket_stats["TotalSpend"]
    ax2.hist(spend, bins=40, color=PALETTE["accent3"], edgecolor=PALETTE["bg"], linewidth=0.5)
    ax2.axvline(spend.mean(), color=PALETTE["accent2"], linestyle="--", linewidth=1.5,
                label=f"Mean: ${spend.mean():.2f}")
    ax2.set_xlabel("Basket Spend ($)")
    ax2.set_ylabel("Number of Transactions")
    ax2.set_title("Total Basket Spend Distribution")
    ax2.legend(facecolor=PALETTE["card"], labelcolor=PALETTE["text"], fontsize=8)

    _apply_dark_style(fig, axes)
    fig.suptitle("Transaction Statistics", color=PALETTE["text"], fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, output_dir, "basket_distribution.png")
    return fig


def plot_category_breakdown(df: pd.DataFrame, output_dir: str = None):
    """Pie chart of sales by product category."""
    cat_counts = df["Category"].value_counts()
    colors = plt.cm.Set3(np.linspace(0, 1, len(cat_counts)))

    fig, ax = plt.subplots(figsize=(9, 9))
    wedges, texts, autotexts = ax.pie(
        cat_counts.values,
        labels=cat_counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        pctdistance=0.82,
        wedgeprops={"edgecolor": PALETTE["bg"], "linewidth": 2},
    )
    for t in texts:
        t.set_color(PALETTE["text"])
        t.set_fontsize(9)
    for at in autotexts:
        at.set_color(PALETTE["bg"])
        at.set_fontsize(8)
        at.set_fontweight("bold")

    ax.set_title("Transactions by Product Category", color=PALETTE["text"],
                 fontsize=13, fontweight="bold", pad=20)
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    _save(fig, output_dir, "category_breakdown.png")
    return fig


def plot_monthly_trends(df: pd.DataFrame, output_dir: str = None):
    """Line chart of monthly transaction volume and revenue."""
    df = df.copy()
    df["YearMonth"] = df["Date"].dt.to_period("M")
    monthly_txn = df.groupby("YearMonth")["TransactionID"].nunique()
    monthly_rev = df.groupby("YearMonth")["Price"].sum()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    x = range(len(monthly_txn))
    labels = [str(p) for p in monthly_txn.index]

    axes[0].fill_between(x, monthly_txn.values, alpha=0.3, color=PALETTE["accent1"])
    axes[0].plot(x, monthly_txn.values, color=PALETTE["accent1"], linewidth=2, marker="o", markersize=4)
    axes[0].set_ylabel("Transactions")
    axes[0].set_title("Monthly Transaction Volume")

    axes[1].fill_between(x, monthly_rev.values, alpha=0.3, color=PALETTE["accent3"])
    axes[1].plot(x, monthly_rev.values, color=PALETTE["accent3"], linewidth=2, marker="o", markersize=4)
    axes[1].set_ylabel("Revenue ($)")
    axes[1].set_title("Monthly Revenue")
    axes[1].set_xticks(x[::2])
    axes[1].set_xticklabels(labels[::2], rotation=45, ha="right", fontsize=8)

    _apply_dark_style(fig, axes)
    fig.suptitle("Seasonal Trends (2023–2024)", color=PALETTE["text"], fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_dir, "monthly_trends.png")
    return fig


# ─── Frequent Itemsets ───────────────────────────────────────────────────────

def plot_frequent_itemsets(frequent_itemsets: pd.DataFrame, top_n: int = 20, output_dir: str = None):
    """Bar chart of most frequent itemsets."""
    top = frequent_itemsets.sort_values("support", ascending=False).head(top_n).copy()
    top["label"] = top["itemsets"].apply(lambda x: ", ".join(sorted(x)))
    top = top.sort_values("support")

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = [PALETTE["accent1"] if row["length"] == 1 else
              PALETTE["accent3"] if row["length"] == 2 else
              PALETTE["accent2"]
              for _, row in top.iterrows()]

    ax.barh(top["label"], top["support"], color=colors, edgecolor="none", height=0.7)
    for val, label in zip(top["support"], top["label"]):
        ax.text(val + 0.001, top.index[top["label"] == label][0] if False else
                top["label"].tolist().index(label),
                f"{val:.3f}", va="center", color=PALETTE["text"], fontsize=7.5)

    legend_patches = [
        mpatches.Patch(color=PALETTE["accent1"], label="1-itemsets"),
        mpatches.Patch(color=PALETTE["accent3"], label="2-itemsets"),
        mpatches.Patch(color=PALETTE["accent2"], label="3+-itemsets"),
    ]
    ax.legend(handles=legend_patches, facecolor=PALETTE["card"],
              labelcolor=PALETTE["text"], fontsize=8)
    ax.set_xlabel("Support")
    ax.set_title(f"Top {top_n} Frequent Itemsets by Support", fontsize=13, fontweight="bold")
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    _save(fig, output_dir, "frequent_itemsets.png")
    return fig


def plot_cooccurrence_heatmap(df: pd.DataFrame, top_n: int = 20, output_dir: str = None):
    """Heatmap showing how often pairs of top products appear together."""
    top_products = df["Product"].value_counts().head(top_n).index.tolist()
    df_top = df[df["Product"].isin(top_products)]

    baskets = df_top.groupby("TransactionID")["Product"].apply(set)
    matrix = pd.DataFrame(0, index=top_products, columns=top_products)

    for basket in baskets:
        items = [p for p in top_products if p in basket]
        for i in range(len(items)):
            for j in range(len(items)):
                if i != j:
                    matrix.loc[items[i], items[j]] += 1

    # Normalize to co-occurrence rate
    totals = df_top["Product"].value_counts().reindex(top_products)
    matrix_norm = matrix.div(totals, axis=0)

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        matrix_norm,
        ax=ax,
        cmap=CMAP_PURPLE,
        linewidths=0.3,
        linecolor=PALETTE["bg"],
        annot=False,
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"shrink": 0.7, "label": "Co-occurrence Rate"},
    )
    ax.set_title(f"Product Co-occurrence Heatmap (Top {top_n} Products)",
                 fontsize=13, fontweight="bold", pad=15)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    _save(fig, output_dir, "cooccurrence_heatmap.png")
    return fig


# ─── Association Rules ────────────────────────────────────────────────────────

def plot_rules_scatter(rules: pd.DataFrame, output_dir: str = None):
    """Scatter plot: support vs confidence, coloured by lift."""
    fig, ax = plt.subplots(figsize=(11, 7))
    sc = ax.scatter(
        rules["support"],
        rules["confidence"],
        c=rules["lift"],
        cmap=CMAP_PURPLE,
        s=rules["lift"] * 20,
        alpha=0.75,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label("Lift", color=PALETTE["text"], fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=PALETTE["text"])

    ax.set_xlabel("Support", fontsize=10)
    ax.set_ylabel("Confidence", fontsize=10)
    ax.set_title("Association Rules: Support vs Confidence (size & colour = Lift)",
                 fontsize=12, fontweight="bold")
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    _save(fig, output_dir, "rules_scatter.png")
    return fig


def plot_rules_network(rules: pd.DataFrame, top_n: int = 40, output_dir: str = None):
    """Network graph where nodes = products and edges = association rules."""
    top_rules = rules.sort_values("lift", ascending=False).head(top_n)

    G = nx.DiGraph()
    for _, row in top_rules.iterrows():
        for ant in row["antecedents"]:
            for con in row["consequents"]:
                G.add_edge(ant, con, weight=row["lift"], confidence=row["confidence"])

    fig, ax = plt.subplots(figsize=(16, 12))
    ax.set_facecolor(PALETTE["bg"])
    fig.patch.set_facecolor(PALETTE["bg"])

    pos = nx.spring_layout(G, seed=42, k=2.5)

    # Edge width and colour by lift
    lifts = [G[u][v]["weight"] for u, v in G.edges()]
    max_lift = max(lifts) if lifts else 1
    edge_widths = [1 + 3 * (l / max_lift) for l in lifts]
    edge_colors = [plt.cm.plasma(0.3 + 0.6 * (l / max_lift)) for l in lifts]

    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths, edge_color=edge_colors,
                           arrows=True, arrowsize=15, alpha=0.7,
                           connectionstyle="arc3,rad=0.1")

    # Node size by degree
    degrees = dict(G.degree())
    node_sizes = [300 + 200 * degrees[n] for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color=PALETTE["accent1"], alpha=0.9, linewidths=0)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7.5, font_color=PALETTE["text"],
                            font_weight="bold")

    ax.set_title(f"Product Association Network (Top {top_n} Rules by Lift)",
                 color=PALETTE["text"], fontsize=13, fontweight="bold", pad=15)
    ax.axis("off")
    _save(fig, output_dir, "rules_network.png")
    return fig


def plot_algorithm_comparison(apriori_time, fpgrowth_time,
                               apriori_itemsets, fpgrowth_itemsets,
                               apriori_rules, fpgrowth_rules,
                               output_dir: str = None):
    """Side-by-side comparison of Apriori vs FP-Growth."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    categories = ["Apriori", "FP-Growth"]
    colors = [PALETTE["accent1"], PALETTE["accent3"]]

    for ax, values, title in zip(
        axes,
        [(apriori_time, fpgrowth_time), (apriori_itemsets, fpgrowth_itemsets), (apriori_rules, fpgrowth_rules)],
        ["Runtime (seconds)", "Frequent Itemsets Found", "Association Rules Generated"],
    ):
        bars = ax.bar(categories, values, color=colors, edgecolor="none", width=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                    f"{val:.3f}" if title.startswith("Runtime") else f"{val:,}",
                    ha="center", color=PALETTE["text"], fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(values) * 1.2)

    _apply_dark_style(fig, axes)
    fig.suptitle("Apriori vs FP-Growth: Algorithm Comparison", color=PALETTE["text"],
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_dir, "algorithm_comparison.png")
    return fig


def plot_top_rules_heatmap(rules: pd.DataFrame, top_n: int = 15, output_dir: str = None):
    """Heatmap of rule metrics for top rules by lift."""
    top = rules.sort_values("lift", ascending=False).head(top_n).copy()
    top["rule_str"] = top["antecedents"].apply(lambda x: ", ".join(sorted(x))) + \
                      " → " + top["consequents"].apply(lambda x: ", ".join(sorted(x)))

    metrics = top[["support", "confidence", "lift", "leverage", "conviction"]].copy()
    # Clip conviction at 10 for display
    metrics["conviction"] = metrics["conviction"].clip(upper=10)
    metrics_norm = (metrics - metrics.min()) / (metrics.max() - metrics.min() + 1e-9)
    metrics_norm.index = top["rule_str"].values

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(metrics_norm, ax=ax, cmap=CMAP_PURPLE, annot=metrics.values,
                fmt=".3f", linewidths=0.3, linecolor=PALETTE["bg"],
                cbar_kws={"shrink": 0.7, "label": "Normalized Value"})
    ax.set_title(f"Top {top_n} Rules — Rule Metrics Heatmap", fontsize=12, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelsize=9)
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    _save(fig, output_dir, "top_rules_heatmap.png")
    return fig


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _save(fig, output_dir, filename):
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Saved: {path}")
    plt.close(fig)
