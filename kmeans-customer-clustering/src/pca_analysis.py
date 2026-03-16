from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd


def run_pca(customer_features):

    features = customer_features.drop("CustomerID", axis=1)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(features)

    pca = PCA(n_components=2)

    X_pca = pca.fit_transform(X_scaled)

    customer_features["PC1"] = X_pca[:,0]
    customer_features["PC2"] = X_pca[:,1]

    loadings = pd.DataFrame(
        pca.components_.T,
        columns=["PC1","PC2"],
        index=features.columns
    )

    return customer_features, loadings