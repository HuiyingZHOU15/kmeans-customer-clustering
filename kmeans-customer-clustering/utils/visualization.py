import matplotlib.pyplot as plt

def plot_pca_clusters(df):

    plt.figure(figsize=(8,6))

    scatter = plt.scatter(
        df["PC1"],
        df["PC2"],
        c=df["cluster"],
        cmap="viridis",
        alpha=0.4
    )

    plt.xlabel("PC1 - Spending Intensity")
    plt.ylabel("PC2 - Price Preference")

    plt.title("Customer Segmentation (PCA + KMeans)")

    plt.colorbar(scatter, label="Cluster")

    plt.grid(True)

    plt.xlim(-5,30)
    plt.ylim(-5,10)

    plt.savefig("output/customer_segmentation.png", dpi=300, bbox_inches="tight")

    plt.close()

def plot_cluster_profile(df):

    profile = df.groupby("cluster").mean()

    profile = profile[
        ["purchase_frequency",
         "total_quantity",
         "total_spent",
         "avg_price",
         "product_variety"]
    ]

    profile.T.plot(kind="bar", figsize=(10,6))

    plt.title("Customer Profile by Cluster")
    plt.ylabel("Average Value")
    plt.xlabel("Customer Metrics")

    plt.xticks(rotation=45)
    plt.grid(axis="y")

    plt.savefig("output/customer_profile.png", dpi=300, bbox_inches="tight")

    plt.close()