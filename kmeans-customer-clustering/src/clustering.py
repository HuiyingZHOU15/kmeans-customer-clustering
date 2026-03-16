from sklearn.cluster import KMeans


def run_kmeans(customer_features):

    X = customer_features[["PC1","PC2"]]

    kmeans = KMeans(n_clusters=4, random_state=42)

    clusters = kmeans.fit_predict(X)

    customer_features["cluster"] = clusters

    return customer_features