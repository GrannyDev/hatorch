import numpy as np

def k_means(X, K, max_iters=400, tol=1e-4, seed=None):
    """
    Implémentation simple de l'algorithme K-means.

    Paramètres
    ----------
    X : ndarray de forme (n_samples, n_features)
        Jeu de données à clusteriser.
    K : int
        Nombre de clusters.
    max_iters : int, optionnel
        Nombre maximal d'itérations.
    tol : float, optionnel
        Seuil de convergence basé sur le déplacement moyen des centroïdes.
    seed : int, optionnel
        Graine pour la reproductibilité.

    Retourne
    -------
    centroids : ndarray de forme (K, n_features)
        Positions finales des centroïdes.
    labels : ndarray de forme (n_samples,)
        Index du cluster attribué à chaque point.
    """
    if seed is not None:
        np.random.seed(seed)

    n_samples, n_features = X.shape
    # Initialisation aléatoire des centroïdes parmi les points
    indices = np.random.choice(n_samples, K, replace=False)
    centroids = X[indices]

    for iteration in range(max_iters):
        # Étape d'assignation : calcul des distances et attribution des labels
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)

        # Étape de mise à jour : recalcul des centroïdes
        new_centroids = np.array([
            X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
            for k in range(K)
        ])

        # Vérification de la convergence
        shift = np.linalg.norm(new_centroids - centroids, axis=1).mean()
        centroids = new_centroids
        if shift < tol:
            print(f"Convergence atteinte après {iteration+1} itérations.")
            break

    return centroids, labels

# Paramètres
n_samples = 1000000  # Taille de l'échantillon
K = 8               # Nombre de clusters (niveaux de quantification)

# 1) Génération d'un échantillon de N(0,1) (centré réduite)
X = np.random.randn(n_samples, 1)
X = np.abs(X)

# 2) Application de l'algorithme k_means (déjà défini dans l'environnement)
centroids, labels = k_means(X, K=K, seed=42)

# 3) Tri des centroïdes pour obtenir les niveaux de quantification ordonnés
levels = np.sort(centroids.flatten())

# 4) Calcul des seuils comme points médians entre niveaux successifs
thresholds = (levels[:-1] + levels[1:]) / 2

# Affichage des résultats
print("Niveaux de quantification (centroïdes) :", levels)
print("Seuils de décision :", thresholds)