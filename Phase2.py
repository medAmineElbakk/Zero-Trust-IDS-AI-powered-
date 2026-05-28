import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Charger les données
print("📂 Chargement des données...")
df = pd.read_csv('donnees_utilisateurs.csv')

# Séparer uniquement les utilisateurs NORMAUX pour le clustering
df_normaux = df[df['type'] == 'normal'].copy()

print(f"✅ {len(df_normaux)} utilisateurs normaux chargés")

# Préparer les features (caractéristiques) pour K-Means
# On enlève les colonnes 'user_id' et 'type'
features = ['connexions_par_jour', 'heure_connexion', 'volume_data_mb', 
            'duree_session_min', 'requetes_echouees']

X = df_normaux[features].values

print(f"\n📊 Features utilisées : {features}")

# ÉTAPE IMPORTANTE : Normalisation des données
# Pourquoi ? K-Means est sensible aux échelles
# Ex: volume_data_mb (0-200) vs requetes_echouees (0-3)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("✅ Données normalisées")

# Trouver le nombre optimal de clusters avec la méthode du coude
print("\n🔍 Recherche du nombre optimal de clusters...")
inertias = []
K_range = range(2, 8)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Visualiser la méthode du coude
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Nombre de clusters (k)')
plt.ylabel('Inertie')
plt.title('Méthode du coude pour trouver k optimal')
plt.grid(True)
plt.savefig('methode_coude.png', dpi=300, bbox_inches='tight')
print("📊 Graphique sauvegardé : 'methode_coude.png'")

# Choisir k=3 (vous pouvez changer selon le graphique)
k_optimal = 3
print(f"\n🎯 Nombre de clusters choisi : {k_optimal}")

# Créer et entraîner le modèle K-Means
kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Ajouter les clusters au dataframe
df_normaux['cluster'] = clusters

print(f"✅ Clustering terminé !")

# Analyser les clusters
print("\n📋 Profils des clusters :")
for i in range(k_optimal):
    print(f"\n🔷 CLUSTER {i} ({np.sum(clusters == i)} utilisateurs):")
    cluster_data = df_normaux[df_normaux['cluster'] == i][features].mean()
    print(cluster_data.round(2))

# Visualisation 2D avec PCA (réduction de dimension)
print("\n📊 Création de la visualisation 2D...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(12, 8))
colors = ['red', 'blue', 'green', 'orange', 'purple']

for i in range(k_optimal):
    cluster_points = X_pca[clusters == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                c=colors[i], label=f'Cluster {i}', alpha=0.6, s=50)

# Afficher les centres des clusters
centers_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1], 
            c='black', marker='X', s=300, edgecolors='white', 
            linewidths=2, label='Centres')

plt.xlabel(f'Composante principale 1 ({pca.explained_variance_ratio_[0]:.1%})')
plt.ylabel(f'Composante principale 2 ({pca.explained_variance_ratio_[1]:.1%})')
plt.title('Visualisation des Clusters K-Means (Utilisateurs Normaux)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('clusters_kmeans.png', dpi=300, bbox_inches='tight')
print("📊 Graphique sauvegardé : 'clusters_kmeans.png'")
plt.show()

# Donner des noms aux clusters
cluster_names = {
    0: "Utilisateur Léger",
    1: "Utilisateur Moyen", 
    2: "Utilisateur Intensif"
}

print("\n🏷️ Interprétation des clusters :")
for i in range(k_optimal):
    print(f"Cluster {i} : {cluster_names.get(i, f'Profil {i}')}")

# Sauvegarder le modèle et le scaler
import pickle

with open('kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('pca_model.pkl', 'wb') as f:
    pickle.dump(pca, f)

df_normaux.to_csv('donnees_avec_clusters.csv', index=False)

print("\n💾 Modèles sauvegardés :")
print("   - kmeans_model.pkl")
print("   - scaler.pkl")
print("   - pca_model.pkl")
print("   - donnees_avec_clusters.csv")

print("\n✅ Phase 2 terminée avec succès !")