# 🛒 Market Basket Analysis

> A production-quality, end-to-end data science project for discovering product associations
> and purchase patterns using Apriori and FP-Growth algorithms.

---

## Overview

Market Basket Analysis (MBA) identifies which products customers tend to buy together.
This project implements the full pipeline — from synthetic data generation through
association rule mining, rich visualisation, and an actionable recommendation engine —
in clean, modular Python.

**Key results on the synthetic dataset:**

| Metric | Value |
|--------|-------|
| Transactions | 6,000 |
| Unique products | 58 |
| Frequent itemsets | 132 |
| Association rules (lift ≥ 1.2) | 157 |
| Best rule lift | 10.96× (Wine → Cheddar Cheese + Crackers) |

---

## Project Structure

```
market_basket_analysis/
├── data/
│   └── transactions.csv          # Auto-generated synthetic dataset
├── notebooks/
│   └── market_basket_analysis.ipynb
├── src/
│   ├── config.py                 # All configurable parameters
│   ├── preprocessing.py          # Data generation, cleaning, encoding
│   ├── apriori_model.py          # Apriori algorithm wrapper
│   ├── fp_growth_model.py        # FP-Growth algorithm + rule enrichment
│   ├── visualization.py          # All plotting functions (dark theme)
│   ├── recommender.py            # Rule-based recommendation engine
│   └── insights.py               # Business report generator
├── outputs/                       # Generated charts (PNG)
├── reports/
│   └── business_report.txt       # Actionable business insights
├── main.py                        # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Clone or unzip the project
cd market_basket_analysis

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

```bash
# Run the full pipeline (generates data, plots, report)
python main.py
```

Output files land in `outputs/` and `reports/`.

To explore interactively:
```bash
jupyter lab notebooks/market_basket_analysis.ipynb
```

---

## Dataset

The project auto-generates a **realistic synthetic retail dataset** with:
- 6,000 transactions over 2 years (2023–2024)
- 58 products across 8 categories (Dairy, Bakery, Produce, Meat, Pantry, Beverages, Snacks, Frozen)
- Seasonal transaction volume (Nov–Dec peaks, Jan–Feb troughs)
- Affinity groups that create real associations (e.g., Pasta + Olive Oil + Canned Tomatoes)
- ~40% returning customers

To use your own data, replace `data/transactions.csv` with a CSV containing at minimum:
```
TransactionID, Product
```
Optional columns: `CustomerID`, `Date`, `Category`, `Price`.

---

## Methodology

### 1. EDA
- Top products by frequency
- Basket size and spend distribution
- Category breakdown
- Monthly revenue and transaction trends
- Product co-occurrence heatmap

### 2. One-Hot Encoding
Transactions are converted to a boolean matrix (rows = transactions, columns = products).
This is required by both Apriori and FP-Growth.

### 3. Frequent Itemset Mining

**Apriori**  
Iteratively extends frequent itemsets level-by-level, pruning candidates below `min_support`.
Simple but requires multiple database passes.

**FP-Growth**  
Compresses the transaction database into an FP-tree then mines patterns from the tree.
Avoids repeated scans — generally 2–10× faster than Apriori on large datasets.

### 4. Association Rules
Generated from frequent itemsets using five metrics:

| Metric | Formula |
|--------|---------|
| Support | P(A ∪ B) |
| Confidence | P(B\|A) |
| Lift | P(A∪B) / (P(A)·P(B)) |
| Leverage | P(A∪B) − P(A)·P(B) |
| Conviction | (1−P(B)) / (1−conf) |

Rules with `lift ≥ 1.2` and `confidence ≥ 0.2` are retained.

### 5. Recommendation Engine
Given a cart of items, scans all rules whose antecedents are a subset of the cart and returns the top-k consequents ranked by lift.

---

## Configuration

Edit `src/config.py` to tune the pipeline:

```python
MIN_SUPPORT    = 0.02   # Minimum support threshold
MIN_CONFIDENCE = 0.20   # Minimum confidence threshold
MIN_LIFT       = 1.2    # Minimum lift threshold
N_TRANSACTIONS = 6000   # Transactions to generate
TOP_N_PRODUCTS = 20     # Products shown in EDA charts
```

---

## Visualisations

| File | Description |
|------|-------------|
| `top_products.png` | Horizontal bar chart of top-selling products |
| `basket_distribution.png` | Basket size and spend histograms |
| `category_breakdown.png` | Pie chart by product category |
| `monthly_trends.png` | Seasonal transaction and revenue trends |
| `cooccurrence_heatmap.png` | Product pair co-occurrence rates |
| `frequent_itemsets.png` | Top itemsets by support |
| `rules_scatter.png` | Support vs confidence scatter, coloured by lift |
| `rules_network.png` | Directed network graph of associations |
| `top_rules_heatmap.png` | Metric heatmap for top rules |
| `algorithm_comparison.png` | Apriori vs FP-Growth runtime & counts |

---

## Business Recommendations

Top actionable insights from the analysis:

1. **Wine + Cheese + Crackers bundle** (lift 10.96×) — highest priority promotion
2. **Dessert trio** — Chocolate + Ice Cream + Cookies (lift 10.85×)
3. **Baking kit** — Flour + Butter + Sugar (lift 10.17×) — especially relevant in Q4
4. **PB&J basket** — Peanut Butter + Jam + Bread + Milk (lift 7.26×)
5. **Pasta night** — Pasta + Olive Oil + Canned Tomatoes + Ground Beef

**Shelf placement:** Co-locate Dairy/Bakery; Beer/Chips/Popcorn/Frozen Pizza together.

---

## Future Improvements

- Real-time POS data integration
- Customer demographic segmentation (RFM analysis)
- Collaborative filtering overlay
- REST API endpoint for the recommender
- Streamlit dashboard with dynamic threshold controls
- Docker containerisation
- A/B test framework for shelf changes

---

## Dependencies

```
pandas, numpy, matplotlib, seaborn, mlxtend, networkx, plotly, scikit-learn, faker
```

---

## License

MIT — free to use for personal, academic, and commercial projects.
