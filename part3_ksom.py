import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from minisom import MiniSom
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

df = pd.read_csv("STINK3014_Assignment02_Customer_Lifestyle.csv")
X = df.drop(columns="ID")
scaler = StandardScaler()
Z = scaler.fit_transform(X)

# ---------- 5 experiments: (learning rate, epochs) on a 10x10 map ----------
experiments = [(0.01, 100), (0.1, 100), (0.5, 100), (0.1, 500), (0.9, 1000)]
results, models = [], []
for lr, ep in experiments:
    som = MiniSom(10, 10, Z.shape[1], sigma=2.0, learning_rate=lr, random_seed=42)
    som.random_weights_init(Z)
    som.train(Z, ep, use_epochs=True, random_order=True)
    results.append((lr, ep, som.quantization_error(Z), som.topographic_error(Z)))
    models.append(som)
res = pd.DataFrame(results, columns=["learning_rate", "epochs", "QE", "TE"])
res.to_csv("ksom_experiments.csv", index=False)
print(res.round(4))

best = int((res.QE.rank() + res.TE.rank()).idxmin())   # lowest combined rank
som = models[best]
print("Best experiment:", experiments[best])

# ---------- Cluster the neuron weight vectors ----------
weights = som.get_weights().reshape(100, -1)
for k in range(2, 11):
    km = KMeans(k, n_init=20, random_state=42).fit(weights)
    print("K", k, "neuron inertia", round(km.inertia_, 1))
neuron_km = KMeans(4, n_init=20, random_state=42).fit(weights)

def predict(Znew):
    bmu = np.argmin(((Znew[:, None, :] - weights[None]) ** 2).sum(axis=2), axis=1)
    return neuron_km.labels_[bmu]

df["KSOM_Cluster"] = predict(Z)
profile = X.groupby(df.KSOM_Cluster).mean()
profile["Customers"] = df.KSOM_Cluster.value_counts().sort_index()
profile.round(2).to_csv("ksom_profiles.csv")
print(profile.round(2).T)

# ---------- New customers A-D ----------
new = pd.DataFrame([[50,28,6,6638,60,3,7.9,5],[28,34.1,7,2000,87,3,7,6],
                    [44,23,5,8000,300,5,8,3],[25,21,8,10000,200,7,6,4]],
                   columns=X.columns, index=list("ABCD"))
print("A-D clusters:\n", pd.Series(predict(scaler.transform(new)), index=new.index))
d7 = new.loc[["D"]].assign(Workout_Freq=7)
print("D with 7 days:", predict(scaler.transform(d7)))

# ---------- Compare with K-Means ----------
km = KMeans(4, n_init=20, random_state=42).fit(Z)
print("ARI:", round(adjusted_rand_score(km.labels_, df.KSOM_Cluster), 3))
print(pd.crosstab(km.labels_, df.KSOM_Cluster, rownames=["KMeans"]))

# ---------- Plots ----------
plt.figure(figsize=(7, 6))
plt.imshow(som.distance_map().T, origin="lower", cmap="bone_r")
plt.colorbar(label="Mean distance to neighbours")
plt.title("U-Matrix")
plt.savefig("ksom_umatrix.png", dpi=200); plt.close()
plt.figure(figsize=(6, 6))
plt.imshow(neuron_km.labels_.reshape(10, 10).T, origin="lower", cmap="Set2")
for x in range(10):
    for y in range(10):
        plt.text(x, y, neuron_km.labels_[x * 10 + y], ha="center", va="center")
plt.title("Neuron clusters (K=4)")
plt.savefig("ksom_clusters.png", dpi=200); plt.close()

json.dump({"features": list(X.columns), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
           "weights": weights.tolist(), "neuron_cluster": neuron_km.labels_.tolist()},
          open("som_model.json", "w"))
