import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# =========================
# 1. Paths
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

INPUT_PATH = PROCESSED_DIR / "restaurant_businesses_cleaned.csv"

OUTPUT_DIR.mkdir(exist_ok=True)
# =========================
# 2. Load dataset
# =========================
df = pd.read_csv(INPUT_PATH)

print("Dataset shape:", df.shape)

# =========================
# 3. Define target and features
# =========================
target = "high_rating"

feature_columns = [
    "review_count",
    "is_open",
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
    "city",
    "state"
]

category_flag_columns = [col for col in df.columns if col.startswith("cat_")]
feature_columns.extend(category_flag_columns)

X = df[feature_columns].copy()
y = df[target].copy()

print("\nTarget distribution:")
print(y.value_counts())

# =========================
# 4. Separate numeric and categorical columns
# =========================
numeric_features = [
    "review_count",
    "is_open",
    "category_count",
    "RestaurantsDelivery",
    "RestaurantsTakeOut",
    "RestaurantsReservations",
    "OutdoorSeating",
    "HasTV",
    "GoodForKids",
    "BikeParking",
    "BusinessAcceptsCreditCards",
    "RestaurantsPriceRange2"
] + category_flag_columns

categorical_features = [
    "WiFi",
    "Alcohol",
    "city",
    "state"
]

# =========================
# 5. Preprocessing
# =========================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# =========================
# 6. Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)

# =========================
# 7. Build model
# =========================
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# =========================
# 8. Train model
# =========================
model.fit(X_train, y_train)

# =========================
# 9. Predictions
# =========================
y_pred = model.predict(X_test)

# =========================
# 10. Evaluation
# =========================
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# =========================
# 11. Save text results
# =========================
with open(OUTPUT_DIR / "classification_results.txt", "w", encoding="utf-8") as f:
    f.write("CLASSIFICATION RESULTS\n\n")
    f.write(f"Accuracy: {accuracy}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm))
    f.write("\n\nClassification Report:\n")
    f.write(report)

# =========================
# 12. Plot confusion matrix
# =========================
plt.figure(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Πίνακας σύγχυσης ταξινόμησης")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_confusion_matrix.png")
plt.show()

print(f"\nClassification outputs saved in: {OUTPUT_DIR}")