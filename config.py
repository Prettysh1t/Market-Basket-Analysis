# config.py — Central configuration for Market Basket Analysis project

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# ─── Dataset ─────────────────────────────────────────────────────────────────
DATASET_FILE = os.path.join(DATA_DIR, "transactions.csv")
N_TRANSACTIONS = 6000
N_PRODUCTS = 60
RANDOM_SEED = 42

# ─── Algorithm Thresholds ────────────────────────────────────────────────────
MIN_SUPPORT = 0.02          # 2% minimum support
MIN_CONFIDENCE = 0.2        # 20% minimum confidence
MIN_LIFT = 1.2              # Lift > 1 means positive association
MAX_ITEMSET_LEN = 4         # Max items per frequent itemset

# ─── Visualization ───────────────────────────────────────────────────────────
TOP_N_PRODUCTS = 20         # Top products to display in charts
TOP_N_RULES = 25            # Top rules to display
FIGURE_DPI = 150
FIGURE_SIZE = (14, 8)

# ─── Recommender ─────────────────────────────────────────────────────────────
RECOMMENDER_TOP_K = 5       # Number of recommendations to return
