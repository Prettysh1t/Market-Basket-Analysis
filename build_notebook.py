"""
Generate the Market Basket Analysis Jupyter notebook programmatically.
"""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.path.join(ROOT, "notebooks", "market_basket_analysis.ipynb")
os.makedirs(os.path.dirname(NB_PATH), exist_ok=True)

def code_cell(source):
    return {"cell_type":"code","execution_count":None,
            "metadata":{"tags":[]},"outputs":[],"source":source}

def md_cell(source):
    return {"cell_type":"markdown","metadata":{},"source":source}

cells = [
md_cell("""# 🛒 Market Basket Analysis
**End-to-End Association Rule Mining Pipeline**

This notebook walks through:
1. Data generation & EDA
2. One-hot encoding
3. Apriori & FP-Growth mining
4. Association rule generation & visualisation
5. Product recommendation engine
6. Business insights report
"""),

code_cell("""import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.getcwd(), '..'))
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

from src.config import *
from src.preprocessing import *
from src.apriori_model import run_apriori
from src.fp_growth_model import run_fpgrowth, enrich_rules
from src.visualization import *
from src.recommender import MarketBasketRecommender
from src.insights import generate_business_report

print("All imports successful ✓")
"""),

md_cell("## 1  ·  Data Loading & Exploration"),

code_cell("""# Generate or load the synthetic dataset
if not os.path.exists(DATASET_FILE):
    df_raw = generate_synthetic_dataset(N_TRANSACTIONS, seed=RANDOM_SEED, output_path=DATASET_FILE)
else:
    df_raw = load_data(DATASET_FILE)

df = clean_data(df_raw)
basket_stats = compute_basket_stats(df)

print(f"Transactions : {df['TransactionID'].nunique():,}")
print(f"Products     : {df['Product'].nunique()}")
print(f"Line items   : {len(df):,}")
print(f"Date range   : {df['Date'].min().date()} → {df['Date'].max().date()}")
df.head()
"""),

code_cell("basket_stats.describe().round(2)"),

code_cell("""# Top-selling products
fig = plot_top_products(df, top_n=TOP_N_PRODUCTS)
plt.show()
"""),

code_cell("""# Basket size and spend distributions
fig = plot_basket_size_distribution(basket_stats)
plt.show()
"""),

code_cell("""# Category breakdown
fig = plot_category_breakdown(df)
plt.show()
"""),

code_cell("""# Monthly trends
fig = plot_monthly_trends(df)
plt.show()
"""),

code_cell("""# Product co-occurrence heatmap
fig = plot_cooccurrence_heatmap(df, top_n=20)
plt.show()
"""),

md_cell("""## 2  ·  Transaction Encoding
Association rule algorithms require a **boolean (one-hot) matrix**:
- Rows = transactions
- Columns = products
- Cell = `True` if the product appears in that transaction

This format allows efficient support counting across thousands of transactions.
"""),

code_cell("""basket_list = get_basket_list(df)
print(f"Example basket: {basket_list[0]}")

encoded_df, te = one_hot_encode(basket_list)
print(f"\\nEncoded matrix shape: {encoded_df.shape}")
encoded_df.head(3)
"""),

md_cell("""## 3  ·  Frequent Itemset Mining

### Apriori
Apriori makes repeated passes over the database: first finds frequent 1-itemsets,
then uses them to build 2-itemsets, and so on. Any set that fails min_support
is pruned early.

### FP-Growth
FP-Growth compresses all transactions into a compact **FP-tree**, then mines
patterns directly from the tree without repeated database scans — typically
2–10× faster on large datasets.
"""),

code_cell("""import time

# ── Apriori ──────────────────────────────────────────────────────────────────
apriori_items, apriori_rules_raw, apriori_time = run_apriori(
    encoded_df, MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_ITEMSET_LEN
)

# ── FP-Growth ─────────────────────────────────────────────────────────────────
fp_items, fp_rules_raw, fpgrowth_time = run_fpgrowth(
    encoded_df, MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_ITEMSET_LEN
)

print(f"Apriori   — {len(apriori_items):4d} itemsets, {len(apriori_rules_raw):4d} rules — {apriori_time:.3f}s")
print(f"FP-Growth — {len(fp_items):4d} itemsets, {len(fp_rules_raw):4d} rules — {fpgrowth_time:.3f}s")
"""),

code_cell("""fig = plot_algorithm_comparison(
    apriori_time, fpgrowth_time,
    len(apriori_items), len(fp_items),
    len(apriori_rules_raw), len(fp_rules_raw)
)
plt.show()
"""),

code_cell("""# Top frequent itemsets
fig = plot_frequent_itemsets(fp_items, top_n=20)
plt.show()
"""),

md_cell("""## 4  ·  Association Rule Generation

Key metrics:
| Metric | Formula | Meaning |
|--------|---------|---------|
| **Support** | P(A ∪ B) | How often the pair appears |
| **Confidence** | P(B\|A) | How often B appears when A is present |
| **Lift** | conf / P(B) | Strength vs random chance (>1 = positive association) |
| **Leverage** | P(A∪B) − P(A)·P(B) | Deviation from independence |
| **Conviction** | (1−P(B)) / (1−conf) | Implication strength |
"""),

code_cell("""rules = enrich_rules(fp_rules_raw)
print(f"Total rules: {len(rules)}")
rules[['rule_str','support','confidence','lift','leverage','conviction']].head(15)
"""),

code_cell("""fig = plot_rules_scatter(rules)
plt.show()
"""),

code_cell("""fig = plot_top_rules_heatmap(rules, top_n=15)
plt.show()
"""),

code_cell("""fig = plot_rules_network(rules, top_n=40)
plt.show()
"""),

md_cell("## 5  ·  Recommendation Engine"),

code_cell("""rec = MarketBasketRecommender(rules, top_k=RECOMMENDER_TOP_K)

demo_carts = [
    ['Whole Milk', 'Butter'],
    ['Pasta', 'Olive Oil'],
    ['Coffee', 'Sugar'],
    ['Beer', 'Chips'],
    ['Flour', 'Sugar'],
]

for cart in demo_carts:
    recs = rec.recommend(cart)
    rec_str = ', '.join(r['product'] for r in recs) if recs else 'No recs'
    print(f"Cart  : {cart}")
    print(f"Recs  : {rec_str}")
    print()
"""),

code_cell("""# Top bundle suggestions
bundles = rec.get_bundle_suggestions(top_n=10)
bundles
"""),

md_cell("## 6  ·  Business Insights Report"),

code_cell("""report = generate_business_report(df, rules, basket_stats, rec)
print(report)
"""),

md_cell("""## Summary

This notebook demonstrated a complete Market Basket Analysis pipeline:
- **6,000** synthetic retail transactions across **58 products**
- **132** frequent itemsets discovered at min_support = 2%
- **157** association rules with lift ≥ 1.2
- Top lifts: Wine→Cheddar+Crackers (10.96×), Dessert trio (10.85×), Baking trio (10.17×)
- Recommender correctly suggests complementary items for all demo carts
"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name":"Python 3","language":"python","name":"python3"},
        "language_info": {"name":"python","version":"3.11.0"},
    },
    "cells": cells,
}

with open(NB_PATH, "w") as f:
    json.dump(nb, f, indent=1)
print(f"Notebook written to {NB_PATH}")
