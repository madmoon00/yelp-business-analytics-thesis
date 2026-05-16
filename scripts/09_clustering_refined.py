import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# =========================
# 1. Paths
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

INPUT_PATH = PROCESSED_DIR / "restaurant_businesses_cleaned.csv"

OUTPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)
# =========================
# 2. Load dataset
# =========================
df = pd.read_csv(INPUT_PATH)

print("Dataset shape:", df.shape)

# =========================
# 3. Feature engineering
# =========================
df["log_review_count"] = np.log1p(df["review_count"])

# =========================
# 4. Refined clustering features
# =========================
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

X = df[cluster_features].copy()

print("\nRefined clustering features:")
print(cluster_features)

# =========================
# 5. Impute missing values
# =========================
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# =========================
# 6. Scale features
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# =========================
# 7. Find best k
# =========================
k_values = list(range(2, 9))
inertias = []
silhouette_scores = []

sample_size = min(5000, X_scaled.shape[0])
rng = np.random.RandomState(42)
sample_indices = rng.choice(X_scaled.shape[0], size=sample_size, replace=False)
X_sample = X_scaled[sample_indices]

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels_full = kmeans.fit_predict(X_scaled)
    cluster_labels_sample = kmeans.predict(X_sample)

    inertias.append(kmeans.inertia_)
    sil_score = silhouette_score(X_sample, cluster_labels_sample)
    silhouette_scores.append(sil_score)

    print(f"k={k} | inertia={kmeans.inertia_:.2f} | silhouette={sil_score:.4f}")

best_k = k_values[np.argmax(silhouette_scores)]
print("\nBest k based on silhouette score:", best_k)

# =========================
# 8. Final clustering model
# =========================
final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster_refined"] = final_kmeans.fit_predict(X_scaled)

print("\nCluster distribution:")
print(df["Cluster_refined"].value_counts().sort_index())

# =========================
# 9. Cluster profiles
# =========================
profile_columns = [
    "stars",
    "review_count",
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
]

cluster_profiles = df.groupby("Cluster_refined")[profile_columns].mean().round(3)

print("\nCluster profiles:")
print(cluster_profiles)

# =========================
# 10. Dominant categories per refined cluster
# =========================
category_flag_columns = [col for col in df.columns if col.startswith("cat_")]
category_profiles = df.groupby("Cluster_refined")[category_flag_columns].mean().round(3)

print("\nCategory profiles (mean presence by refined cluster):")
print(category_profiles)

# =========================
# 11. Save text results
# =========================
with open(OUTPUT_DIR / "clustering_results_refined.txt", "w", encoding="utf-8") as f:
    f.write("REFINED CLUSTERING RESULTS\n\n")
    f.write("Features used:\n")
    f.write(str(cluster_features))
    f.write("\n\nK values tested:\n")
    f.write(str(k_values))
    f.write("\n\nInertias:\n")
    f.write(str(inertias))
    f.write("\n\nSilhouette scores:\n")
    f.write(str(silhouette_scores))
    f.write(f"\n\nBest k: {best_k}\n\n")
    f.write("Cluster distribution:\n")
    f.write(df["Cluster_refined"].value_counts().sort_index().to_string())
    f.write("\n\nCluster profiles:\n")
    f.write(cluster_profiles.to_string())
    f.write("\n\nCategory profiles:\n")
    f.write(category_profiles.to_string())

# =========================
# 12. Save dataset with refined clusters
# =========================
output_clustered_file = PROCESSED_DIR / "restaurant_businesses_clustered_refined.csv"
df.to_csv(output_clustered_file, index=False, encoding="utf-8-sig")

# =========================
# 13. Plot inertia
# =========================
plt.figure(figsize=(8, 5))
plt.plot(k_values, inertias, marker="o")
plt.title("Elbow method για refined clustering")
plt.xlabel("Αριθμός clusters (k)")
plt.ylabel("Inertia")
plt.xticks(k_values)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_elbow_method_refined.png")
plt.show()

# =========================
# 14. Plot silhouette scores
# =========================
plt.figure(figsize=(8, 5))
plt.plot(k_values, silhouette_scores, marker="o")
plt.title("Silhouette score για refined clustering")
plt.xlabel("Αριθμός clusters (k)")
plt.ylabel("Silhouette score")
plt.xticks(k_values)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_silhouette_scores_refined.png")
plt.show()

# =========================
# 15. PCA visualization
# =========================
pca = PCA(n_components=2, random_state=42)
X_sample_pca = pca.fit_transform(X_sample)

sample_cluster_labels = final_kmeans.predict(X_sample)

plt.figure(figsize=(9, 6))
plt.scatter(
    X_sample_pca[:, 0],
    X_sample_pca[:, 1],
    c=sample_cluster_labels,
    s=15
)
plt.title("Οπτικοποίηση refined clusters με PCA")
plt.xlabel("Πρώτη κύρια συνιστώσα")
plt.ylabel("Δεύτερη κύρια συνιστώσα")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_clusters_pca_refined.png")
plt.show()

print(f"\nRefined clustering outputs saved in: {OUTPUT_DIR}")
print(f"Refined clustered dataset saved in: {output_clustered_file}")