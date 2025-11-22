from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

def run_pca_step6(X, y):
    os.makedirs("results", exist_ok=True)

    pca2 = PCA(n_components=2)
    X2 = pca2.fit_transform(X)

    var2 = pca2.explained_variance_ratio_
    print(f"var2: {var2}", f"total: {np.sum(var2)}")

    plt.figure(figsize=(6,5))
    for digit in sorted(set(y)):
        idx = (y == digit)
        plt.scatter(X2[idx, 0], X2[idx, 1], s=12, label=str(digit), alpha=0.8)
    plt.legend()
    plt.title("pca 2d")
    plt.xlabel("pc1")
    plt.ylabel("pc2")
    plt.savefig("results/pca_2d.png", dpi=300)
    plt.close()

    pca3 = PCA(n_components=3)
    X3 = pca3.fit_transform(X)
    var3 = pca3.explained_variance_ratio_
    print(f"var3: {var3}", f"total: {np.sum(var3)}")

    fig = plt.figure(figsize=(7,6))
    ax = fig.add_subplot(111, projection='3d')
    for digit in sorted(set(y)):
        idx = (y == digit)
        ax.scatter(X3[idx, 0], X3[idx, 1], X3[idx, 2], s=20, label=str(digit), alpha=0.7)
    ax.set_title("pca 3d")
    ax.set_xlabel("pc1")
    ax.set_ylabel("pc2")
    ax.set_zlabel("pc3")
    ax.legend()
    plt.savefig("results/pca_3d.png", dpi=300)
    plt.close()

    return var2, var3
