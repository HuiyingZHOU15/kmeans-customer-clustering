from src.data_cleaning import load_data, clean_data
from src.feature_engineering import build_customer_features
from src.pca_analysis import run_pca
from src.clustering import run_kmeans
from utils.visualization import plot_cluster_profile, plot_pca_clusters


def main():

    # 1 读取数据
    df = load_data("data/online_retail.xlsx")

    print("原始数据大小:", df.shape)

    # 2 数据清洗
    df = clean_data(df)

    print("清洗后数据:", df.shape)

    # 3 构建客户行为特征
    customer_features = build_customer_features(df)

    print("客户数量:", customer_features.shape[0])

    # 4 PCA分析
    customer_features, loadings = run_pca(customer_features)

    print("\nPCA特征贡献:")
    print(loadings)

    # 5 客户聚类
    customer_features = run_kmeans(customer_features)

    # 6 可视化
    plot_pca_clusters(customer_features)
    plot_cluster_profile(customer_features)

    # 7 保存结果
    customer_features.to_csv("customer_segmentation_result.csv", index=False)
    
    print("\n分析完成，结果已保存")


if __name__ == "__main__":
    main()