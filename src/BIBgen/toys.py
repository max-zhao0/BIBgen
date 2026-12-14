import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from BIBgen.analysis import MaiaAxis

def gaussian_clusters_2d(nclusters : int, lambda_nhits : float, cluster_scale : float = 0.1):
    sigma_cluster = 1 / np.sqrt(1 + cluster_scale**2)
    sigma_hit = cluster_scale * sigma_cluster

    cluster_centers = np.random.normal(scale=sigma_cluster, size=(nclusters,2))
    cluster_sizes = np.random.poisson(lam=lambda_nhits, size=nclusters)
    relative_positions = np.random.normal(scale=sigma_hit, size=(np.sum(cluster_sizes), 2))
    return np.repeat(cluster_centers, cluster_sizes, axis=0) + relative_positions

def display_toy(event : np.typing.ArrayLike, outpath : str, fmt : str = "gen"):
    with MaiaAxis(outpath) as ax:
        ax.scatter(event[:,0], event[:,1], c="blue" if fmt == "gen" else "orange")
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_xlabel("{} generated".format("AI" if fmt == "gen" else "MC"))

def null_silhouette(nclusters : int, nhits : int, nevents : int = 1000):
    # The silhouette score needs 2 <= number of labels <= nsamples - 1
    if not 2 <= nclusters <= nhits - 1:
        return np.nan, np.nan
    events = np.random.normal(size=(nevents,nhits,2))
    scores = [silhouette_score(e, KMeans(n_clusters=nclusters, random_state=42).fit_predict(e)) for e in events]
    return np.mean(scores), np.std(scores)