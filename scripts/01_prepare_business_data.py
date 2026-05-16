import json
import pandas as pd
from pathlib import Path

# =========================
# 1. Paths
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "raw_data"
PROCESSED_DIR = BASE_DIR / "processed"

DATA_PATH = RAW_DATA_DIR / "yelp_academic_dataset_business.json"
output_file = PROCESSED_DIR / "restaurant_businesses.csv"

PROCESSED_DIR.mkdir(exist_ok=True)
# =========================
# 2. Load JSON lines file
# =========================
records = []

with DATA_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

df = pd.DataFrame(records)

print("Initial shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# =========================
# 3. Keep useful columns
# =========================
columns_to_keep = [
    "business_id",
    "name",
    "city",
    "state",
    "latitude",
    "longitude",
    "stars",
    "review_count",
    "is_open",
    "categories",
    "attributes",
    "hours"
]

df = df[columns_to_keep].copy()

print("\nShape after column selection:", df.shape)

# =========================
# 4. Remove rows with missing categories
# =========================
df = df[df["categories"].notna()].copy()

print("Shape after removing missing categories:", df.shape)

# =========================
# 5. Filter restaurant-related businesses
# =========================
restaurant_keywords = [
    "Restaurants",
    "Food",
    "Bars",
    "Coffee & Tea",
    "Cafes",
    "Bakeries",
    "Desserts",
    "Fast Food",
    "Pizza",
    "Sandwiches"
]

pattern = "|".join(restaurant_keywords)

restaurant_df = df[
    df["categories"].str.contains(pattern, case=False, na=False)
].copy()

print("Shape after restaurant filtering:", restaurant_df.shape)

# =========================
# 6. Basic inspection
# =========================
print("\nBasic statistics:")
print(restaurant_df[["stars", "review_count", "is_open"]].describe())

print("\nTop 10 cities:")
print(restaurant_df["city"].value_counts().head(10))

print("\nTop 10 states:")
print(restaurant_df["state"].value_counts().head(10))

# =========================
# 7. Count individual categories
# =========================
all_categories = (
    restaurant_df["categories"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

print("\nTop 20 categories:")
print(all_categories.value_counts().head(20))

# =========================
# 8. Save processed dataset
# =========================
output_file = PROCESSED_DIR / "restaurant_businesses.csv"
restaurant_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"\nSaved filtered dataset to: {output_file}")