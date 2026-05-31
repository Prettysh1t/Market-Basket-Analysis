"""
fp_growth_model.py — FP-Growth algorithm wrapper with timing and metrics.
"""

import time
import logging
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules

logger = logging.getLogger(__name__)


def run_fpgrowth(
    encoded_df: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.2,
    min_lift: float = 1.2,
    max_len: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """
    Run the FP-Growth algorithm.

    FP-Growth avoids repeated database scans by compressing transactions
    into a compact FP-tree, then mining patterns directly from the tree.
    It is generally faster than Apriori on dense datasets.

    Returns:
        frequent_itemsets  — DataFrame with support column
        rules              — DataFrame with support, confidence, lift, etc.
        elapsed_seconds    — Wall-clock time for the full run
    """
    logger.info(f"Running FP-Growth (min_support={min_support}, min_confidence={min_confidence})")
    t0 = time.perf_counter()

    frequent_itemsets = fpgrowth(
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
        f"FP-Growth: {len(frequent_itemsets)} itemsets, {len(rules)} rules — {elapsed:.3f}s"
    )
    return frequent_itemsets, rules, elapsed


def enrich_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """
    Add human-readable columns and sort rules by lift descending.

    Added columns:
        antecedents_str  — comma-joined antecedent items
        consequents_str  — comma-joined consequent items
        rule_str         — "A, B → C" formatted rule
    """
    rules = rules.copy()
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    rules["rule_str"] = rules["antecedents_str"] + "  →  " + rules["consequents_str"]
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
    return rules
