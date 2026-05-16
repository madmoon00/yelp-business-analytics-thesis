import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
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
# 3. Feature engineering
# =========================
df["log_review_count"] = np.log1p(df["review_count"])

top_n_cities = 20
top_cities = df["city"].value_counts().head(top_n_cities).index
df["city_grouped"] = df["city"].where(df["city"].isin(top_cities), "Other")

top_n_states = 10
top_states = df["state"].value_counts().head(top_n_states).index
df["state_grouped"] = df["state"].where(df["state"].isin(top_states), "Other")

# =========================
# 4. Define target and features
# =========================
target = "high_rating"

feature_columns = [
    "log_review_count",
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
    "city_grouped",
    "state_grouped"
]

category_flag_columns = [col for col in df.columns if col.startswith("cat_")]
feature_columns.extend(category_flag_columns)

X = df[feature_columns].copy()
y = df[target].copy()

print("\nTarget distribution:")
print(y.value_counts())

# =========================
# 5. Separate numeric and categorical columns
# =========================
numeric_features = [
    "log_review_count",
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
    "city_grouped",
    "state_grouped"
]

# =========================
# 6. Preprocessing
# =========================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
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
# 7. Train-test split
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
# 8. Pipeline + Grid Search
# =========================
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42, n_jobs=-1))
])

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [10, 20, None],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

# =========================
# 9. Train model
# =========================
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nBest parameters:")
print(grid_search.best_params_)

print("\nBest cross-validation score:")
print(grid_search.best_score_)

# =========================
# 10. Predictions
# =========================
y_pred = best_model.predict(X_test)

# =========================
# 11. Evaluation
# =========================
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\nTest Accuracy:")
print(accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# =========================
# 12. Save results
# =========================
with open(OUTPUT_DIR / "classification_results_random_forest.txt", "w", encoding="utf-8") as f:
    f.write("RANDOM FOREST CLASSIFICATION RESULTS\n\n")
    f.write("Best parameters:\n")
    f.write(str(grid_search.best_params_))
    f.write("\n\nBest cross-validation score:\n")
    f.write(str(grid_search.best_score_))
    f.write("\n\nTest Accuracy:\n")
    f.write(str(accuracy))
    f.write("\n\nConfusion Matrix:\n")
    f.write(str(cm))
    f.write("\n\nClassification Report:\n")
    f.write(report)

# =========================
# 13. Plot confusion matrix
# =========================
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Χαμηλή αξιολόγηση", "Υψηλή αξιολόγηση"]
)

fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(cmap="Blues", ax=ax)
ax.set_title("Πίνακας σύγχυσης Random Forest")
ax.set_xlabel("Προβλεπόμενη κατηγορία")
ax.set_ylabel("Πραγματική κατηγορία")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_confusion_matrix_random_forest.png")
plt.show()

print(f"\nRandom Forest outputs saved in: {OUTPUT_DIR}")