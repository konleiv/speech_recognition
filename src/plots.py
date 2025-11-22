import matplotlib.pyplot as plt

def save_hist(values, title, filename, bins=40):
    plt.figure(figsize=(6,4))
    plt.hist(values, bins=bins, density=True, alpha=0.7)
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def scatter_plot_2d(data1, data2, title, filename):
    plt.figure(figsize=(6,4))
    plt.scatter(data1, data2, s=8, alpha=0.7)
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Compnent 2")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def scatter_first2_features(X, y, filename):
    plt.figure(figsize=(6,4))
    for digit in sorted(set(y)):
        idx = [i for i, d in enumerate(y) if d == digit]
        plt.scatter(X[idx, 0], X[idx, 1], s=12, alpha=0.8, label=str(digit))
    plt.legend()
    plt.title("Scatter plot of first two aggregated features")
    plt.savefig(filename, dpi=300)
    plt.close()
