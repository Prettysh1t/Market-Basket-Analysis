"""
apriori_model.py — Apriori algorithm wrapper with timing and metrics.
"""

import time
import logging
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

logger = logging.getLogger(__name__)


def run_apriori(
    encoded_df: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.2,
    min_lift: float = 1.2,
    max_len: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """
    Run the Apriori algorithm.

    The Apriori algorithm works bottom-up: it first finds all frequent
    individual items, then extends them one item at a time, pruning any
    candidate whose support falls below min_support.

    Returns:
        frequent_itemsets  — DataFrame with support column
        rules              — DataFrame with support, confidence, lift, etc.
        elapsed_seconds    — Wall-clock time for the full run
    """
    logger.info(f"Running Apriori (min_support={min_support}, min_confidence={min_confidence})")
    t0 = time.perf_counter()

    frequent_itemsets = apriori(
        encoded_df,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    rules = rules[rules["lift"] >= min_lift].copy()

    elapsed = time.perf_counter() - t0
    logger.info(
        f"Apriori: {len(frequent_itemsets)} itemsets, {len(rules)} rules — {elapsed:.3f}s"
    )
    return frequent_itemsets, rules, elapsed
