import ast
import pandas as pd
import numpy as np
from pathlib import Path

# =========================
# 1. Paths
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed"

INPUT_PATH = PROCESSED_DIR / "restaurant_businesses.csv"
output_file = PROCESSED_DIR / "restaurant_businesses_cleaned.csv"

PROCESSED_DIR.mkdir(exist_ok=True)
# =========================
# 2. Load filtered restaurant dataset
# =========================
df = pd.read_csv(INPUT_PATH)

print("Initial shape:", df.shape)

# =========================
# 3. Convert attributes column from string to dict
# =========================
def parse_dict(value):
    if pd.isna(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        return ast.literal_eval(value)
    except Exception:
        return {}

df["attributes_dict"] = df["attributes"].apply(parse_dict)

# =========================
# 4. Helper functions
# =========================
def parse_value(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return np.nan

    if isinstance(value, (dict, bool, int, float)):
        return value

    if isinstance(value, str):
        value = value.strip()
        try:
            parsed = ast.literal_eval(value)
            return parsed
        except Exception:
            return value

    return value

def to_binary(value):
    value = parse_value(value)

    if value is True:
        return 1
    if value is False:
        return 0

    if isinstance(value, str):
        v = value.strip().lower()
        if v == "true":
            return 1
        if v == "false":
            return 0

    return np.nan

def clean_string_value(value):
    value = parse_value(value)

    if isinstance(value, str):
        return value.strip().lower()

    return np.nan

def extract_attr(attr_dict, key):
    if isinstance(attr_dict, dict):
        return attr_dict.get(key, np.nan)
    return np.nan

# =========================
# 5. Extract useful attributes
# =========================
binary_attributes = [
    "RestaurantsDelivery",
    "RestaurantsTakeOut",
    "RestaurantsReservations",
    "OutdoorSeating",
    "HasTV",
    "GoodForKids",
    "BikeParking",
    "BusinessAcceptsCreditCards"
]

for attr in binary_attributes:
    df[attr] = df["attributes_dict"].apply(lambda x: to_binary(extract_attr(x, attr)))

# Price range
df["RestaurantsPriceRange2"] = df["attributes_dict"].apply(
    lambda x: parse_value(extract_attr(x, "RestaurantsPriceRange2"))
)

df["RestaurantsPriceRange2"] = pd.to_numeric(df["RestaurantsPriceRange2"], errors="coerce")

# WiFi and Alcohol
df["WiFi"] = df["attributes_dict"].apply(lambda x: clean_string_value(extract_attr(x, "WiFi")))
df["Alcohol"] = df["attributes_dict"].apply(lambda x: clean_string_value(extract_attr(x, "Alcohol")))

# =========================
# 6. Clean WiFi / Alcohol text values
# =========================
def normalize_wifi(value):
    if pd.isna(value):
        return "unknown"
    if "free" in value:
        return "free"
    if "paid" in value:
        return "paid"
    if "no" in value:
        return "no"
    return "unknown"

def normalize_alcohol(value):
    if pd.isna(value):
        return "unknown"
    if "beer_and_wine" in value:
        return "beer_and_wine"
    if "full_bar" in value:
        return "full_bar"
    if "none" in value:
        return "none"
    return "unknown"

df["WiFi"] = df["WiFi"].apply(normalize_wifi)
df["Alcohol"] = df["Alcohol"].apply(normalize_alcohol)

# =========================
# 7. Basic category-based features
# =========================
df["category_count"] = df["categories"].fillna("").apply(
    lambda x: len([c.strip() for c in x.split(",") if c.strip()])
)

selected_categories = [
    "Bars",
    "Coffee & Tea",
    "Fast Food",
    "Pizza",
    "Sandwiches",
    "Breakfast & Brunch",
    "Burgers",
    "Mexican",
    "Italian",
    "Seafood",
    "Desserts",
    "Chinese",
    "American (Traditional)",
    "American (New)"
]

for cat in selected_categories:
    col_name = (
        "cat_" + cat.lower()
        .replace(" ", "_")
        .replace("&", "and")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace(",", "")
    )
    df[col_name] = df["categories"].fillna("").str.contains(cat, case=False, na=False, regex=False).astype(int)

# =========================
# 8. Create target for classification
# =========================
df["high_rating"] = (df["stars"] >= 4.0).astype(int)

# =========================
# 9. Keep final columns
# =========================
final_columns = [
    "business_id",
    "name",
    "city",
    "state",
    "stars",
    "review_count",
    "is_open",
    "categories",
    "category_count",
    "RestaurantsDelivery",
    "RestaurantsTakeOut",
    "RestaurantsReservations",
    "OutdoorSeating",
    "HasTV",
    "GoodForKids",
    "BikeParking",
    "BusinessAcceptsCreditCards",
    "RestaurantsPriceRange2",
    "WiFi",
    "Alcohol",
    "high_rating"
]

category_flag_columns = [col for col in df.columns if col.startswith("cat_")]
final_columns.extend(category_flag_columns)

clean_df = df[final_columns].copy()

# =========================
# 10. Quick inspection
# =========================
print("\nCleaned dataset shape:", clean_df.shape)

print("\nMissing values:")
print(clean_df.isna().sum().sort_values(ascending=False).head(15))

print("\nHigh rating distribution:")
print(clean_df["high_rating"].value_counts())

print("\nWiFi distribution:")
print(clean_df["WiFi"].value_counts())

print("\nAlcohol distribution:")
print(clean_df["Alcohol"].value_counts())

# =========================
# 11. Save cleaned dataset
# =========================
output_file = PROCESSED_DIR / "restaurant_businesses_cleaned.csv"
clean_df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"\nSaved cleaned dataset to: {output_file}")