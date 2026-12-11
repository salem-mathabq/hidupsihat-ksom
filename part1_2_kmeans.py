import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---------- Task 1: Data familiarisation ----------
df = pd.read_csv("STINK3014_Assignment02_Customer_Lifestyle.csv")
X = df.drop(columns="ID")          # ID is only a label, not a feature
print(X.describe().T)
print("Missing values:", X.isna().sum().sum(), "| Duplicates:", X.duplicated().sum())

plt.figure(figsize=(9, 7))
sns.heatmap(X.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=200)
plt.close()

# ---------- Task 2: K-Means ----------
scaler = StandardScaler()          # put all features on the same scale
X_scaled = scaler.fit_transform(X)

ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X_scaled)
    inertia.append(model.inertia_)
    sil.append(silhouette_score(X_scaled, model.labels_))
    print(f"K={k}  inertia={inertia[-1]:.0f}  silhouette={sil[-1]:.3f}")

plt.figure(figsize=(7, 4))
plt.plot(ks, inertia, marker="o")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method")
plt.tight_layout()
plt.savefig("elbow.png", dpi=200)
plt.close()

BEST_K = 4
kmeans = KMeans(n_clusters=BEST_K, n_init=20, random_state=42).fit(X_scaled)
df["KMeans_Cluster"] = kmeans.labels_

# centroids converted back to the original units
centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=X.columns)
centroids["Customers"] = df["KMeans_Cluster"].value_counts().sort_index().values
print("\nCentroids:\n", centroids.round(2).T)
centroids.round(2).to_csv("kmeans_centroids.csv", index_label="Cluster")
df.to_csv("customers_with_clusters.csv", index=False)
