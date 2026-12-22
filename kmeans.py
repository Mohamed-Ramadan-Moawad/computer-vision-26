import matplotlib.pyplot as plt
import numpy as np


def kmeans(points, k=3, max_iters=100, seed=42):
    rng = np.random.default_rng(seed)
    centroids = points[rng.choice(len(points), size=k, replace=False)]

    for _ in range(max_iters):
        distances = np.linalg.norm(points[:, None] - centroids[None, :], axis=2)
        labels = np.argmin(distances, axis=1)

        new_centroids = np.array([
            points[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])

        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

    return labels, centroids


def main():
    rng = np.random.default_rng(42)
    points = np.vstack([
        rng.normal(loc=[2.0, 2.0], scale=0.8, size=(50, 2)),
        rng.normal(loc=[7.0, 3.0], scale=0.8, size=(50, 2)),
        rng.normal(loc=[4.5, 8.0], scale=0.8, size=(50, 2)),
    ])

    k = 3
    labels, centroids = kmeans(points, k=k)

    plt.figure(figsize=(7, 5))
    for i in range(k):
        cluster = points[labels == i]
        plt.scatter(cluster[:, 0], cluster[:, 1], label=f"Cluster {i}")

    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="black",
        marker="X",
        s=180,
        label="Centroids",
    )
    plt.title("K-Means on Dummy Points")
    plt.legend()
    plt.tight_layout()
    plt.savefig("output.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()