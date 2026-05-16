import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# =========================
# 1. Paths
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

INPUT_PATH = PROCESSED_DIR / "restaurant_businesses_cleaned.csv"

OUTPUT_DIR.mkdir(exist_ok=True)
# =========================
# 2. Load cleaned dataset
# =========================
df = pd.read_csv(INPUT_PATH)

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# =========================
# 3. Basic descriptive statistics
# =========================
numeric_summary = df[["stars", "review_count", "is_open", "category_count"]].describe()
print("\nNumeric summary:")
print(numeric_summary)

print("\nHigh rating distribution:")
print(df["high_rating"].value_counts())

print("\nIs_open distribution:")
print(df["is_open"].value_counts())

print("\nWiFi distribution:")
print(df["WiFi"].value_counts())

print("\nAlcohol distribution:")
print(df["Alcohol"].value_counts())

# =========================
# 4. Top cities / states
# =========================
top_cities = df["city"].value_counts().head(15)
top_states = df["state"].value_counts().head(15)

print("\nTop 15 cities:")
print(top_cities)

print("\nTop 15 states:")
print(top_states)

# =========================
# 5. Top category flags
# =========================
category_flag_columns = [col for col in df.columns if col.startswith("cat_")]
category_counts = df[category_flag_columns].sum().sort_values(ascending=False)

print("\nTop 15 category flags:")
print(category_counts.head(15))

# =========================
# 6. Grouped summaries
# =========================
state_counts = df["state"].value_counts()
valid_states = state_counts[state_counts >= 100].index

mean_stars_by_state = (
    df[df["state"].isin(valid_states)]
    .groupby("state")["stars"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

mean_reviews_by_state = (
    df[df["state"].isin(valid_states)]
    .groupby("state")["review_count"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

print("\nTop 15 states by average stars:")
print(mean_stars_by_state)

print("\nTop 15 states by average review count:")
print(mean_reviews_by_state)

wifi_vs_stars = df.groupby("WiFi")["stars"].mean().sort_values(ascending=False)
alcohol_vs_stars = df.groupby("Alcohol")["stars"].mean().sort_values(ascending=False)

print("\nAverage stars by WiFi:")
print(wifi_vs_stars)

print("\nAverage stars by Alcohol:")
print(alcohol_vs_stars)

# =========================
# 7. Save text summaries
# =========================
with open(OUTPUT_DIR / "descriptive_summary.txt", "w", encoding="utf-8") as f:
    f.write("NUMERIC SUMMARY\n")
    f.write(numeric_summary.to_string())
    f.write("\n\nHIGH RATING DISTRIBUTION\n")
    f.write(df["high_rating"].value_counts().to_string())
    f.write("\n\nIS_OPEN DISTRIBUTION\n")
    f.write(df["is_open"].value_counts().to_string())
    f.write("\n\nWIFI DISTRIBUTION\n")
    f.write(df["WiFi"].value_counts().to_string())
    f.write("\n\nALCOHOL DISTRIBUTION\n")
    f.write(df["Alcohol"].value_counts().to_string())
    f.write("\n\nTOP 15 CITIES\n")
    f.write(top_cities.to_string())
    f.write("\n\nTOP 15 STATES\n")
    f.write(top_states.to_string())
    f.write("\n\nTOP 15 CATEGORY FLAGS\n")
    f.write(category_counts.head(15).to_string())
    f.write("\n\nTOP 15 STATES BY AVERAGE STARS\n")
    f.write(mean_stars_by_state.to_string())
    f.write("\n\nTOP 15 STATES BY AVERAGE REVIEW COUNT\n")
    f.write(mean_reviews_by_state.to_string())
    f.write("\n\nAVERAGE STARS BY WIFI\n")
    f.write(wifi_vs_stars.to_string())
    f.write("\n\nAVERAGE STARS BY ALCOHOL\n")
    f.write(alcohol_vs_stars.to_string())

# =========================
# 8. Plots
# =========================


plt.figure(figsize=(8, 5))
df["stars"].value_counts().sort_index().plot(kind="bar")
plt.title("Κατανομή αξιολογήσεων επιχειρήσεων")
plt.xlabel("Αστέρια")
plt.ylabel("Αριθμός επιχειρήσεων")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_stars_distribution.png")
plt.show()


plt.figure(figsize=(8, 5))
df["review_count"].plot(kind="hist", bins=50)
plt.title("Κατανομή πλήθους κριτικών")
plt.xlabel("Πλήθος κριτικών")
plt.ylabel("Συχνότητα")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_review_count_histogram.png")
plt.show()


plt.figure(figsize=(10, 5))
top_cities.head(10).plot(kind="bar")
plt.title("10 πόλεις με τις περισσότερες επιχειρήσεις")
plt.xlabel("Πόλη")
plt.ylabel("Αριθμός επιχειρήσεων")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_top_cities.png")
plt.show()


top_category_counts = category_counts.head(10).copy()
top_category_counts.index = (
    top_category_counts.index
    .str.replace("cat_", "", regex=False)
    .str.replace("_", " ", regex=False)
)

plt.figure(figsize=(10, 5))
top_category_counts.plot(kind="bar")
plt.title("10 συχνότερες κατηγορίες επιχειρήσεων")
plt.xlabel("Κατηγορία")
plt.ylabel("Πλήθος")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_top_categories.png")
plt.show()


plt.figure(figsize=(8, 5))
wifi_vs_stars.plot(kind="bar")
plt.title("Μέση αξιολόγηση ανά διαθεσιμότητα WiFi")
plt.xlabel("Κατηγορία WiFi")
plt.ylabel("Μέση αξιολόγηση")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_wifi_vs_stars.png")
plt.show()


plt.figure(figsize=(8, 5))
alcohol_vs_stars.plot(kind="bar")
plt.title("Μέση αξιολόγηση ανά επιλογή αλκοόλ")
plt.xlabel("Κατηγορία αλκοόλ")
plt.ylabel("Μέση αξιολόγηση")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_alcohol_vs_stars.png")
plt.show()

# =========================
# 9. Correlation Heatmap
# =========================
corr_cols = [
    "stars", "review_count", "is_open", "category_count",
    "RestaurantsPriceRange2", "RestaurantsDelivery", "RestaurantsTakeOut",
    "RestaurantsReservations", "OutdoorSeating", "HasTV",
    "GoodForKids", "BikeParking", "BusinessAcceptsCreditCards",
    "high_rating"
]

corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5
)
plt.title("Πίνακας συσχέτισης αριθμητικών μεταβλητών")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_correlation_heatmap.png")
plt.show()