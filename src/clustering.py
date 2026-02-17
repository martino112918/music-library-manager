import os

import pandas as pd
from tqdm import tqdm


def find_cluster(n: int, file: str, folder: str):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    # Load feature csv
    df = pd.read_csv(os.path.join(folder, file))

    feature_cols = [col for col in df.columns if col != "file_name"]
    X = df[feature_cols].values

    kmeans = KMeans(n_clusters=n)
    df["cluster"] = kmeans.fit_predict(X)

    df.to_csv(os.path.join(folder, "clusters.csv"), index=False)

    # Get cluster centers
    cluster_centers = kmeans.cluster_centers_
    print("Cluster centers (normalized) :")
    print(cluster_centers)

    # Save them
    centers_df = pd.DataFrame(cluster_centers, columns=feature_cols)
    centers_df.to_csv(
        os.path.join(folder, "cluster_centers.csv"), index_label="cluster_id"
    )
    print("Center saved in 'cluster_centers.csv'")


def setup_feature_weight(folder: str):
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    weights = {
        "rhythm": 1.5,
        "energy": 1.0,
        "texture": 0.7,
        "harmony": 0.3,
    }

    df = pd.read_csv(os.path.join(folder, "music_features.csv"))
    file_names = df["file_name"]

    # --- Feature split ---
    rhythm_cols = ["tempo", "beat_strength", "beat_regularity"]
    energy_cols = ["rms"]
    texture_cols = ["spectral_centroid"] + [f"mfcc_{i}" for i in range(1, 9)]
    harmony_cols = [f"chroma_{i}" for i in range(1, 13)] + ["harmonic_ratio"]

    blocks = {
        "rhythm": df[rhythm_cols].values,
        "energy": df[energy_cols].values,
        "texture": df[texture_cols].values,
        "harmony": df[harmony_cols].values,
    }

    # --- Normalisation ---
    scaled_blocks = {}
    for name, X in blocks.items():
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled /= np.sqrt(X_scaled.shape[1])

        X_scaled *= weights[name]

        scaled_blocks[name] = X_scaled

    # --- final concatenation ---
    X_final = np.hstack(
        [
            scaled_blocks["rhythm"],
            scaled_blocks["energy"],
            scaled_blocks["texture"],
            scaled_blocks["harmony"],
        ]
    )

    # final columns
    final_feature_names = (
        [f"rhythm_{i}" for i in range(scaled_blocks["rhythm"].shape[1])]
        + [f"energy_{i}" for i in range(scaled_blocks["energy"].shape[1])]
        + [f"texture_{i}" for i in range(scaled_blocks["texture"].shape[1])]
        + [f"harmony_{i}" for i in range(scaled_blocks["harmony"].shape[1])]
    )

    df_out = pd.DataFrame(X_final, columns=final_feature_names)
    df_out.insert(0, "file_name", file_names)

    output_csv = os.path.join(folder, "processed_music_features.csv")

    df_out.to_csv(output_csv, index=False)
    print(f"✅ final CSV : {output_csv}")
    print(f"➡️ final shape : {X_final.shape}")


def setup_folders(folder: str):

    lib_path = "music_lib"
    df = pd.read_csv(os.path.join(folder, "clusters.csv"))
    clusters = df["cluster"].unique()
    os.makedirs(lib_path, exist_ok=True)

    for cluster in tqdm(clusters, desc="Processed clusters", unit="cluster"):
        file_path = os.path.join(lib_path, f"cluster_{cluster}.txt")
        musics = df[df["cluster"] == cluster]["file_name"]

        with open(file_path, "w") as file:
            for music in musics:
                file.write(f"{music}\n")


def display_cluster(csv_path: str):
    import matplotlib.pyplot as plt
    import mplcursors
    import pandas as pd
    from sklearn.decomposition import PCA

    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c not in ["file_name", "cluster"]]
    X = df[feature_cols].values
    labels = df["cluster"].values
    names = df["file_name"].values

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, s=30, alpha=0.7)

    ax.set_title("Musical centers (PCA)")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")

    centers = df.groupby("cluster")[feature_cols].mean().values
    centers_pca = pca.transform(centers)
    print("Variance explained :", pca.explained_variance_ratio_)

    plt.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        c="black",
        s=200,
        marker="X",
        label="Centers",
    )
    plt.legend()

    # 🎯 TOOLTIP
    cursor = mplcursors.cursor(scatter, hover=True)

    @cursor.connect("add")
    def on_add(sel):
        i = sel.index
        sel.annotation.set_text(f"{names[i]}\nCluster: {labels[i]}")

    plt.show()
