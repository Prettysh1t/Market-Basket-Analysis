"""
preprocessing.py — Data generation, loading, cleaning, and encoding.
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from mlxtend.preprocessing import TransactionEncoder

logger = logging.getLogger(__name__)


# ─── Product Catalog ─────────────────────────────────────────────────────────

PRODUCT_CATALOG = {
    "Dairy": ["Whole Milk", "Skim Milk", "Butter", "Cheddar Cheese", "Yogurt",
              "Cream Cheese", "Heavy Cream", "Sour Cream"],
    "Bakery": ["White Bread", "Whole Wheat Bread", "Bagels", "Croissants",
               "Muffins", "Sourdough Bread", "English Muffins"],
    "Produce": ["Bananas", "Apples", "Strawberries", "Avocados", "Tomatoes",
                "Lettuce", "Spinach", "Broccoli", "Carrots", "Onions"],
    "Meat": ["Chicken Breast", "Ground Beef", "Bacon", "Salmon", "Turkey",
             "Pork Chops"],
    "Pantry": ["Pasta", "Rice", "Olive Oil", "Canned Tomatoes", "Peanut Butter",
               "Jam", "Honey", "Cereal", "Oatmeal", "Flour", "Sugar"],
    "Beverages": ["Orange Juice", "Coffee", "Tea", "Sparkling Water",
                  "Apple Juice", "Beer", "Wine"],
    "Snacks": ["Chips", "Crackers", "Chocolate", "Granola Bars", "Cookies",
               "Popcorn"],
    "Frozen": ["Frozen Pizza", "Ice Cream", "Frozen Vegetables"],
}

# Affinity groups — products that tend to be bought together
AFFINITY_GROUPS = [
    ["Whole Milk", "White Bread", "Butter", "Jam"],           # Breakfast basics
    ["Coffee", "Whole Milk", "Sugar", "Croissants"],          # Coffee morning
    ["Pasta", "Canned Tomatoes", "Olive Oil", "Ground Beef"], # Pasta night
    ["Chicken Breast", "Olive Oil", "Lettuce", "Tomatoes"],   # Healthy dinner
    ["Beer", "Chips", "Popcorn", "Crackers"],                  # Snack/party
    ["Bananas", "Oatmeal", "Honey", "Yogurt"],                 # Healthy breakfast
    ["Bacon", "White Bread", "Butter", "Orange Juice"],        # Full breakfast
    ["Wine", "Cheddar Cheese", "Crackers", "Grapes"],          # Wine night (grapes removed—not in catalog)
    ["Salmon", "Spinach", "Avocados", "Olive Oil"],            # Healthy dinner 2
    ["Ice Cream", "Chocolate", "Cookies"],                     # Dessert
    ["Frozen Pizza", "Beer", "Chips"],                         # Lazy night
    ["Peanut Butter", "Jam", "White Bread", "Whole Milk"],    # PB&J
    ["Flour", "Sugar", "Butter", "Whole Milk"],                # Baking
    ["Rice", "Chicken Breast", "Broccoli", "Carrots"],         # Meal prep
    ["Tea", "Honey", "Lemon"],                                  # Tea time (lemon not in catalog)
]


def generate_synthetic_dataset(
    n_transactions: int = 6000,
    n_products: int = 60,
    seed: int = 42,
    output_path: str = None,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic retail transaction dataset.

    Each transaction has a basket of 1–10 items drawn from the product
    catalog, with affinity-group biases to create meaningful associations.

    Returns a long-format DataFrame with columns:
        TransactionID, CustomerID, Date, Product, Category, Price
    """
    rng = np.random.default_rng(seed)

    # Build flat product list with categories and base prices
    all_products = []
    for cat, items in PRODUCT_CATALOG.items():
        for item in items:
            price = rng.uniform(1.5, 15.0)
            all_products.append({"Product": item, "Category": cat, "BasePrice": round(price, 2)})
    product_df = pd.DataFrame(all_products)
    products = product_df["Product"].tolist()

    # Date range: 2 years of data
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)
    date_range = (end_date - start_date).days

    # Seasonality weights by month (higher in Nov-Dec, lower in Jan-Feb)
    month_weights = {1: 0.7, 2: 0.7, 3: 0.85, 4: 0.9, 5: 0.95,
                     6: 0.9, 7: 0.95, 8: 0.95, 9: 0.9, 10: 1.0,
                     11: 1.2, 12: 1.4}

    rows = []
    n_customers = int(n_transactions * 0.6)  # some customers repeat

    for txn_id in range(1, n_transactions + 1):
        # Random date with seasonal weighting
        day_offset = int(rng.integers(0, date_range))
        txn_date = start_date + timedelta(days=day_offset)
        month_w = month_weights[txn_date.month]

        customer_id = f"C{rng.integers(1, n_customers + 1):05d}"

        # Basket size: Poisson distributed, mean varies by season
        basket_size = max(1, int(rng.poisson(3.5 * month_w)))
        basket_size = min(basket_size, 12)

        basket = set()

        # With 60% probability, use an affinity group as seed
        if rng.random() < 0.60:
            group = AFFINITY_GROUPS[int(rng.integers(0, len(AFFINITY_GROUPS)))]
            valid_group = [p for p in group if p in products]
            # Take a random subset of the group
            take = min(len(valid_group), rng.integers(2, len(valid_group) + 1))
            basket.update(rng.choice(valid_group, size=int(take), replace=False))

        # Fill remaining slots with random products
        remaining = basket_size - len(basket)
        if remaining > 0:
            candidates = [p for p in products if p not in basket]
            extra = rng.choice(candidates, size=min(remaining, len(candidates)), replace=False)
            basket.update(extra)

        for product in basket:
            cat = product_df.loc[product_df["Product"] == product, "Category"].values[0]
            base_price = product_df.loc[product_df["Product"] == product, "BasePrice"].values[0]
            # Small price jitter
            price = round(base_price * rng.uniform(0.95, 1.05), 2)
            rows.append({
                "TransactionID": f"T{txn_id:06d}",
                "CustomerID": customer_id,
                "Date": txn_date.strftime("%Y-%m-%d"),
                "Product": product,
                "Category": cat,
                "Price": price,
            })

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "TransactionID"]).reset_index(drop=True)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Dataset saved to {output_path}")

    logger.info(f"Generated {n_transactions} transactions, {df['Product'].nunique()} unique products")
    return df


def load_data(path: str) -> pd.DataFrame:
    """Load transaction CSV from disk."""
    df = pd.read_csv(path, parse_dates=["Date"])
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate the transaction DataFrame.

    Steps:
    - Drop rows missing TransactionID or Product
    - Strip whitespace from string columns
    - Remove exact duplicate rows
    - Ensure Price > 0
    """
    original_len = len(df)

    df = df.dropna(subset=["TransactionID", "Product"])
    df["Product"] = df["Product"].str.strip()
    df["TransactionID"] = df["TransactionID"].astype(str).str.strip()
    df = df.drop_duplicates()

    if "Price" in df.columns:
        df = df[df["Price"] > 0]

    removed = original_len - len(df)
    if removed:
        logger.warning(f"Removed {removed} invalid/duplicate rows during cleaning")

    return df.reset_index(drop=True)


def get_basket_list(df: pd.DataFrame) -> list[list[str]]:
    """
    Convert long-format DataFrame to a list of baskets (list of lists).

    Each inner list contains the products in one transaction.
    """
    baskets = (
        df.groupby("TransactionID")["Product"]
        .apply(list)
        .tolist()
    )
    return baskets


def one_hot_encode(basket_list: list[list[str]]) -> tuple[pd.DataFrame, TransactionEncoder]:
    """
    One-hot encode basket data for association rule mining.

    Association rule algorithms (Apriori, FP-Growth) require a boolean
    matrix where rows = transactions and columns = products.  A cell is
    True if the product appeared in that transaction.

    Returns:
        encoded_df  — boolean DataFrame (transactions × products)
        te          — fitted TransactionEncoder (useful for inverse transform)
    """
    te = TransactionEncoder()
    te_array = te.fit_transform(basket_list)
    encoded_df = pd.DataFrame(te_array, columns=te.columns_)
    logger.info(f"Encoded shape: {encoded_df.shape} (transactions × products)")
    return encoded_df, te


def compute_basket_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-transaction stats: basket size, total spend, unique categories."""
    stats = df.groupby("TransactionID").agg(
        BasketSize=("Product", "count"),
        TotalSpend=("Price", "sum"),
        UniqueCategories=("Category", "nunique"),
    ).reset_index()
    return stats
