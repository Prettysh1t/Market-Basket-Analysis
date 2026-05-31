"""
recommender.py — Rule-based product recommendation engine.
"""

import logging
import pandas as pd
from itertools import combinations

logger = logging.getLogger(__name__)


class MarketBasketRecommender:
    """
    A simple association-rule recommendation engine.

    Given a set of items already in a cart, the recommender scans all
    association rules whose antecedents are a *subset* of the cart and
    returns the top-k consequents ranked by lift (then confidence).

    Usage
    -----
    >>> rec = MarketBasketRecommender(rules_df)
    >>> rec.recommend(["Whole Milk", "Butter"])
    ['White Bread', 'Jam', 'Coffee']
    """

    def __init__(self, rules: pd.DataFrame, top_k: int = 5):
        self.top_k = top_k
        self._rules = rules.copy()
        # Precompute frozen sets for fast subset checking
        self._rules["_ant_frozen"] = self._rules["antecedents"].apply(frozenset)
        self._rules["_con_frozen"] = self._rules["consequents"].apply(frozenset)
        logger.info(f"Recommender initialized with {len(rules)} rules")

    def recommend(self, cart: list[str]) -> list[dict]:
        """
        Recommend products based on current cart contents.

        Parameters
        ----------
        cart : list of product names already selected

        Returns
        -------
        List of dicts with keys: product, lift, confidence, support
        """
        cart_set = frozenset(cart)
        scores: dict[str, dict] = {}

        for _, row in self._rules.iterrows():
            ant = row["_ant_frozen"]
            # Rule fires when all antecedent items are in the cart
            if ant.issubset(cart_set):
                for product in row["_con_frozen"]:
                    if product not in cart_set:
                        if product not in scores or row["lift"] > scores[product]["lift"]:
                            scores[product] = {
                                "product": product,
                                "lift": round(row["lift"], 4),
                                "confidence": round(row["confidence"], 4),
                                "support": round(row["support"], 4),
                            }

        recommendations = sorted(scores.values(), key=lambda x: (-x["lift"], -x["confidence"]))
        return recommendations[: self.top_k]

    def batch_recommend(self, carts: list[list[str]]) -> list[list[dict]]:
        """Run recommend() for a list of carts."""
        return [self.recommend(cart) for cart in carts]

    def get_bundle_suggestions(self, top_n: int = 10) -> pd.DataFrame:
        """
        Return the top product bundles (2-itemset rules) sorted by lift.
        These are prime candidates for promotional bundling.
        """
        bundle_rules = self._rules[
            self._rules["antecedents"].apply(len) == 1
        ].copy()
        bundle_rules["bundle"] = (
            bundle_rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
            + " + "
            + bundle_rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
        )
        return (
            bundle_rules[["bundle", "support", "confidence", "lift"]]
            .sort_values("lift", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
