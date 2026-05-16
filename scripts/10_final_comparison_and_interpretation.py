import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, silhouette_score
)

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

target = "high_rating"
category_flag_columns = [col for col in df.columns if col.startswith("cat_")]

# ==============================
# 3. DATASETS ΓΙΑ ΚΑΘΕ ΜΟΝΤΕΛΟ 
# ==============================

# ---------- Baseline Logistic Regression ----------
feature_columns_base = [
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
] + category_flag_columns

numeric_features_base = [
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

categorical_features_base = [
    "WiFi",
    "Alcohol",
    "city",
    "state"
]

X_base = df[feature_columns_base].copy()
y_base = df[target].copy()

X_train_base, X_test_base, y_train_base, y_test_base = train_test_split(
    X_base, y_base,
    test_size=0.2,
    random_state=42,
    stratify=y_base
)

# ---------- Improved Logistic Regression & Random Forest ----------
df_model = df.copy()
df_model["log_review_count"] = np.log1p(df_model["review_count"])

top_cities = df_model["city"].value_counts().head(20).index
df_model["city_grouped"] = df_model["city"].where(df_model["city"].isin(top_cities), "Other")

top_states = df_model["state"].value_counts().head(10).index
df_model["state_grouped"] = df_model["state"].where(df_model["state"].isin(top_states), "Other")

feature_columns_improved = [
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
] + category_flag_columns

numeric_features_improved = [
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

categorical_features_improved = [
    "WiFi",
    "Alcohol",
    "city_grouped",
    "state_grouped"
]

X_imp = df_model[feature_columns_improved].copy()
y_imp = df_model[target].copy()

X_train_imp, X_test_imp, y_train_imp, y_test_imp = train_test_split(
    X_imp, y_imp,
    test_size=0.2,
    random_state=42,
    stratify=y_imp
)

print("\nTarget distribution:")
print(y_imp.value_counts())

# =========================
# 4. Preprocessors
# =========================
def make_preprocessor(numeric_features, categorical_features, scale_numeric=True):
    if scale_numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
    else:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features)
    ])

preprocessor_base = make_preprocessor(
    numeric_features_base,
    categorical_features_base,
    scale_numeric=True
)

preprocessor_improved = make_preprocessor(
    numeric_features_improved,
    categorical_features_improved,
    scale_numeric=True
)

preprocessor_rf = make_preprocessor(
    numeric_features_improved,
    categorical_features_improved,
    scale_numeric=False
)

# =========================
# 5. Τα 3 μοντέλα ΑΚΡΙΒΩΣ όπως τα κρατήσαμε
# =========================
print("\nTraining Logistic Regression (Baseline)...")
lr_base = Pipeline([
    ("preprocessor", preprocessor_base),
    ("classifier", LogisticRegression(max_iter=1000))
])
lr_base.fit(X_train_base, y_train_base)

print("Training Logistic Regression (Improved)...")
lr_improved = Pipeline([
    ("preprocessor", preprocessor_improved),
    ("classifier", LogisticRegression(
        max_iter=2000,
        C=0.5,
        solver="lbfgs",
        class_weight=None
    ))
])
lr_improved.fit(X_train_imp, y_train_imp)

print("Training Random Forest...")
rf = Pipeline([
    ("preprocessor", preprocessor_rf),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])
rf.fit(X_train_imp, y_train_imp)

# =========================
# 6. Αξιολόγηση μοντέλων
# =========================
results = {}

# Baseline Logistic
y_pred_base = lr_base.predict(X_test_base)
y_prob_base = lr_base.predict_proba(X_test_base)[:, 1]
results["Logistic Regression (Baseline)"] = {
    "Accuracy": round(accuracy_score(y_test_base, y_pred_base), 4),
    "Precision": round(precision_score(y_test_base, y_pred_base, zero_division=0), 4),
    "Recall": round(recall_score(y_test_base, y_pred_base, zero_division=0), 4),
    "F1-Score": round(f1_score(y_test_base, y_pred_base, zero_division=0), 4),
    "AUC-ROC": round(roc_auc_score(y_test_base, y_prob_base), 4),
    "y_test": y_test_base,
    "y_prob": y_prob_base
}

# Improved Logistic
y_pred_imp = lr_improved.predict(X_test_imp)
y_prob_imp = lr_improved.predict_proba(X_test_imp)[:, 1]
results["Logistic Regression (Βελτιωμένη)"] = {
    "Accuracy": round(accuracy_score(y_test_imp, y_pred_imp), 4),
    "Precision": round(precision_score(y_test_imp, y_pred_imp, zero_division=0), 4),
    "Recall": round(recall_score(y_test_imp, y_pred_imp, zero_division=0), 4),
    "F1-Score": round(f1_score(y_test_imp, y_pred_imp, zero_division=0), 4),
    "AUC-ROC": round(roc_auc_score(y_test_imp, y_prob_imp), 4),
    "y_test": y_test_imp,
    "y_prob": y_prob_imp
}

# Random Forest
y_pred_rf = rf.predict(X_test_imp)
y_prob_rf = rf.predict_proba(X_test_imp)[:, 1]
results["Random Forest"] = {
    "Accuracy": round(accuracy_score(y_test_imp, y_pred_rf), 4),
    "Precision": round(precision_score(y_test_imp, y_pred_rf, zero_division=0), 4),
    "Recall": round(recall_score(y_test_imp, y_pred_rf, zero_division=0), 4),
    "F1-Score": round(f1_score(y_test_imp, y_pred_rf, zero_division=0), 4),
    "AUC-ROC": round(roc_auc_score(y_test_imp, y_prob_rf), 4),
    "y_test": y_test_imp,
    "y_prob": y_prob_rf
}

for name, metrics in results.items():
    print(f"\n{name}: Accuracy={metrics['Accuracy']} | AUC={metrics['AUC-ROC']}")

# =========================
# 7. Πίνακας σύγκρισης μοντέλων
# =========================
metric_keys = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
comparison_df = pd.DataFrame(
    {name: {k: v for k, v in metrics.items() if k in metric_keys} for name, metrics in results.items()}
).T

print("\nModel comparison table:")
print(comparison_df)

comparison_df.to_csv(
    OUTPUT_DIR / "model_comparison_table.csv",
    encoding="utf-8-sig"
)

with open(OUTPUT_DIR / "model_comparison_table.txt", "w", encoding="utf-8") as f:
    f.write("ΣΥΓΚΡΙΣΗ ΜΟΝΤΕΛΩΝ ΤΑΞΙΝΟΜΗΣΗΣ\n\n")
    f.write(comparison_df.to_string())

fig, ax = plt.subplots(figsize=(13, 2.8))
ax.axis("off")
tbl = ax.table(
    cellText=comparison_df.values,
    rowLabels=comparison_df.index,
    colLabels=comparison_df.columns,
    cellLoc="center",
    loc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 2.0)
plt.title("Σύγκριση μοντέλων ταξινόμησης", pad=15, fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_model_comparison_table.png", bbox_inches="tight")
plt.show()

print("Saved: plot_model_comparison_table.png")

# =========================
# 8. ROC Curves
# =========================
plt.figure(figsize=(8, 6))

for name, metrics in results.items():
    fpr, tpr, _ = roc_curve(metrics["y_test"], metrics["y_prob"])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {metrics['AUC-ROC']:.3f})")

plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Τυχαίο μοντέλο")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Καμπύλες ROC — σύγκριση μοντέλων ταξινόμησης")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_roc_curves.png")
plt.show()

print("Saved: plot_roc_curves.png")

# =========================
# 9. Feature Importance (Random Forest)
# =========================
rf_preprocessor = rf.named_steps["preprocessor"]
rf_classifier = rf.named_steps["classifier"]

feature_names_out = rf_preprocessor.get_feature_names_out()
importances = rf_classifier.feature_importances_

importance_df = (
    pd.DataFrame({"feature": feature_names_out, "importance": importances})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

importance_df["feature_clean"] = (
    importance_df["feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
    .str.replace("onehot__", "", regex=False)
)

top20 = importance_df.head(20).copy()

plt.figure(figsize=(10, 7))
plt.barh(top20["feature_clean"][::-1], top20["importance"][::-1])
plt.xlabel("Σπουδαιότητα χαρακτηριστικού")
plt.title("Top 20 σημαντικότερα χαρακτηριστικά (Random Forest)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_feature_importance_rf.png")
plt.show()

print("Saved: plot_feature_importance_rf.png")

importance_df[["feature_clean", "importance"]].to_csv(
    OUTPUT_DIR / "feature_importance_rf.csv",
    index=False,
    encoding="utf-8-sig"
)

# =========================
# 10. Refined clustering PCA with legend
# =========================
print("\nRunning refined clustering for PCA visualization...")

cluster_features = [
    "stars",
    "log_review_count",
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
]

X_clust = df_model[cluster_features].copy()

clust_imputer = SimpleImputer(strategy="median")
X_imputed = clust_imputer.fit_transform(X_clust)

clust_scaler = StandardScaler()
X_scaled = clust_scaler.fit_transform(X_imputed)

sample_size = min(5000, X_scaled.shape[0])
rng = np.random.RandomState(42)
sample_idx = rng.choice(X_scaled.shape[0], size=sample_size, replace=False)
X_sample = X_scaled[sample_idx]

k_values = list(range(2, 9))
silhouette_scores = []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    labels_sample = km.predict(X_sample)
    sil = silhouette_score(X_sample, labels_sample)
    silhouette_scores.append(sil)
    print(f"k={k} | silhouette={sil:.4f}")

best_k = k_values[np.argmax(silhouette_scores)]
print(f"\nBest k: {best_k}")

final_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
final_km.fit(X_scaled)
labels_sample = final_km.predict(X_sample)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_sample)

cmap = plt.get_cmap("tab10", best_k)
fig, ax = plt.subplots(figsize=(9, 6))
scatter = ax.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=labels_sample,
    cmap=cmap,
    vmin=-0.5,
    vmax=best_k - 0.5,
    s=15,
    alpha=0.7
)

cbar = plt.colorbar(scatter, ax=ax, ticks=range(best_k))
cbar.set_ticklabels([f"Cluster {i}" for i in range(best_k)])
cbar.set_label("Cluster")

ax.set_title(f"Οπτικοποίηση {best_k} refined clusters με PCA")
ax.set_xlabel("Πρώτη κύρια συνιστώσα")
ax.set_ylabel("Δεύτερη κύρια συνιστώσα")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_clusters_pca_with_legend.png")
plt.show()

print("Saved: plot_clusters_pca_with_legend.png")
print(f"\nΌλα τα αποτελέσματα αποθηκεύτηκαν στο: {OUTPUT_DIR}")