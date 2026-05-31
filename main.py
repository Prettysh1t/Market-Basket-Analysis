"""
main.py — End-to-end Market Basket Analysis pipeline.

Run:
    python main.py

All outputs (plots, CSV files, report) are saved to the outputs/ directory.
"""

import os
import sys
import logging
import warnings

warnings.filterwarnings("ignore")

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Project root on path ────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import pandas as pd
from src.config import (
    DATASET_FILE, OUTPUT_DIR, REPORTS_DIR,
    N_TRANSACTIONS, RANDOM_SEED,
    MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_ITEMSET_LEN,
    TOP_N_PRODUCTS, TOP_N_RULES, RECOMMENDER_TOP_K,
)
from src.preprocessing import (
    generate_synthetic_dataset, load_data, clean_data,
    get_basket_list, one_hot_encode, compute_basket_stats,
)
from src.apriori_model  import run_apriori
from src.fp_growth_model import run_fpgrowth, enrich_rules
from src.visualization   import (
    plot_top_products, plot_basket_size_distribution, plot_category_breakdown,
    plot_monthly_trends, plot_frequent_itemsets, plot_cooccurrence_heatmap,
    plot_rules_scatter, plot_rules_network, plot_algorithm_comparison,
    plot_top_rules_heatmap,
)
from src.recommender import MarketBasketRecommender
from src.insights    import generate_business_report


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ── 1. Data Loading ───────────────────────────────────────────────────────
    logger.info("━━━  STEP 1: Data Loading  ━━━")
    if not os.path.exists(DATASET_FILE):
        logger.info("No dataset found — generating synthetic data …")
        df_raw = generate_synthetic_dataset(
            n_transactions=N_TRANSACTIONS,
            seed=RANDOM_SEED,
            output_path=DATASET_FILE,
        )
    else:
        df_raw = load_data(DATASET_FILE)

    df = clean_data(df_raw)
    basket_stats = compute_basket_stats(df)
    logger.info(f"Dataset: {df['TransactionID'].nunique():,} transactions, "
                f"{df['Product'].nunique()} products, {len(df):,} line items")

    # ── 2. EDA Visualisations ─────────────────────────────────────────────────
    logger.info("━━━  STEP 2: EDA Visualisations  ━━━")
    plot_top_products(df, top_n=TOP_N_PRODUCTS, output_dir=OUTPUT_DIR)
    plot_basket_size_distribution(basket_stats, output_dir=OUTPUT_DIR)
    plot_category_breakdown(df, output_dir=OUTPUT_DIR)
    plot_monthly_trends(df, output_dir=OUTPUT_DIR)
    plot_cooccurrence_heatmap(df, top_n=20, output_dir=OUTPUT_DIR)
    logger.info("EDA plots saved.")

    # ── 3. Transaction Encoding ───────────────────────────────────────────────
    logger.info("━━━  STEP 3: Transaction Encoding  ━━━")
    basket_list = get_basket_list(df)
    encoded_df, te = one_hot_encode(basket_list)
    logger.info(f"Encoded matrix: {encoded_df.shape}")

    # ── 4. Frequent Itemset Mining ────────────────────────────────────────────
    logger.info("━━━  STEP 4: Frequent Itemset Mining  ━━━")
    apriori_items, apriori_rules_raw, apriori_time = run_apriori(
        encoded_df, MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_ITEMSET_LEN
    )
    fp_items, fp_rules_raw, fpgrowth_time = run_fpgrowth(
        encoded_df, MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_ITEMSET_LEN
    )
    logger.info(f"Apriori  — {len(apriori_items)} itemsets, {len(apriori_rules_raw)} rules, {apriori_time:.3f}s")
    logger.info(f"FP-Growth— {len(fp_items)} itemsets, {len(fp_rules_raw)} rules, {fpgrowth_time:.3f}s")

    # Use FP-Growth rules (typically richer / faster)
    rules = enrich_rules(fp_rules_raw)

    # Save rule tables
    rules.to_csv(os.path.join(OUTPUT_DIR, "association_rules.csv"), index=False)
    apriori_items.to_csv(os.path.join(OUTPUT_DIR, "apriori_itemsets.csv"), index=False)
    fp_items.to_csv(os.path.join(OUTPUT_DIR, "fpgrowth_itemsets.csv"), index=False)

    # ── 5. Rule Visualisations ────────────────────────────────────────────────
    logger.info("━━━  STEP 5: Rule Visualisations  ━━━")
    plot_frequent_itemsets(fp_items, top_n=20, output_dir=OUTPUT_DIR)
    plot_rules_scatter(rules, output_dir=OUTPUT_DIR)
    plot_rules_network(rules, top_n=40, output_dir=OUTPUT_DIR)
    plot_top_rules_heatmap(rules, top_n=15, output_dir=OUTPUT_DIR)
    plot_algorithm_comparison(
        apriori_time, fpgrowth_time,
        len(apriori_items), len(fp_items),
        len(apriori_rules_raw), len(fp_rules_raw),
        output_dir=OUTPUT_DIR,
    )
    logger.info("Rule plots saved.")

    # ── 6. Recommender ────────────────────────────────────────────────────────
    logger.info("━━━  STEP 6: Recommendation Engine  ━━━")
    rec = MarketBasketRecommender(rules, top_k=RECOMMENDER_TOP_K)

    demo_carts = [
        ["Whole Milk", "Butter"],
        ["Pasta", "Olive Oil"],
        ["Coffee", "Sugar"],
        ["Beer", "Chips"],
    ]
    print("\n" + "─" * 60)
    print("  PRODUCT RECOMMENDATIONS (Demo)")
    print("─" * 60)
    for cart in demo_carts:
        recs = rec.recommend(cart)
        rec_str = ", ".join(r["product"] for r in recs) if recs else "No recommendations"
        print(f"  Cart: {cart}")
        print(f"  Recs: {rec_str}\n")

    # ── 7. Business Report ────────────────────────────────────────────────────
    logger.info("━━━  STEP 7: Business Report  ━━━")
    report = generate_business_report(df, rules, basket_stats, rec)
    report_path = os.path.join(REPORTS_DIR, "business_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print("\n" + report)
    logger.info(f"Report saved to {report_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("━━━  PIPELINE COMPLETE  ━━━")
    logger.info(f"All outputs saved to: {OUTPUT_DIR}")
    logger.info(f"Report saved to     : {report_path}")

    return {
        "df": df,
        "rules": rules,
        "fp_items": fp_items,
        "apriori_items": apriori_items,
        "recommender": rec,
        "basket_stats": basket_stats,
    }


if __name__ == "__main__":
    results = main()
