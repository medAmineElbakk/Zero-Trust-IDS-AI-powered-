import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# 1. INITIALISATION ET CHARGEMENT
# ==========================================
print("🔷 PHASE 4 : DÉCISION D'ACCÈS INTELLIGENTE (RANDOM FOREST)")
print("=" * 60)

# Chargement du dataset brut
df = pd.read_csv('donnees_utilisateurs.csv')

# Chargement des objets sauvegardés lors des phases précédentes
# Cela permet d'utiliser les mêmes échelles et modèles que lors de l'entraînement
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)         # Pour normaliser les données

with open('kmeans_model.pkl', 'rb') as f:
    kmeans = pickle.load(f)         # Pour calculer la distance aux clusters

with open('threshold.pkl', 'rb') as f:
    threshold = pickle.load(f)      # Seuil d'anomalie défini en Phase 3

# Chargement conditionnel de l'Autoencoder (TensorFlow/Keras)
try:
    from tensorflow import keras
    autoencoder = keras.models.load_model('autoencoder_model.h5')
    print("✅ Modèles (K-Means, Scaler, Autoencoder) chargés avec succès")
except ImportError:
    print("⚠️ TensorFlow non installé ou erreur de chargement. L'autoencoder sera ignoré.")
    autoencoder = None
except Exception as e:
    print(f"⚠️ Erreur : {e}")
    autoencoder = None

# ==========================================
# 2. PRÉPARATION DES FEATURES (ENRICHISSEMENT)
# ==========================================
# Sélection des features initiales (les mêmes qu'en Phase 1)
features_base = ['connexions_par_jour', 'heure_connexion', 'volume_data_mb', 
                 'duree_session_min', 'requetes_echouees']

# Normalisation des données brutes pour les passer aux modèles
X = df[features_base].values
X_scaled = scaler.transform(X)

print("\n🔧 Création des 'Meta-Features' (Enrichissement des données)...")

# --- A. Feature : Distance au cluster (K-Means) ---
# Plus un point est loin de son centre de cluster, plus il est atypique
distances = []
for point in X_scaled:
    # Calcule la distance entre le point et tous les centres, garde la plus petite
    dists = [np.linalg.norm(point - center) for center in kmeans.cluster_centers_]
    distances.append(min(dists))

# --- B. Feature : Erreur de reconstruction (Autoencoder) ---
# Mesure à quel point l'autoencoder a eu du mal à comprendre la donnée
if autoencoder:
    reconstructions = autoencoder.predict(X_scaled, verbose=0)
    # Erreur quadratique moyenne entre l'entrée et la sortie
    reconstruction_errors = np.mean(np.square(X_scaled - reconstructions), axis=1)
else:
    # Fallback si l'autoencoder n'est pas chargé
    reconstruction_errors = np.zeros(len(X_scaled))

# --- C. Feature : Score d'anomalie normalisé ---
# Ratio de l'erreur par rapport au seuil critique
anomaly_scores = reconstruction_errors / threshold

# --- D. Feature : Cluster ID ---
# À quel "groupe" appartient l'utilisateur (ex: admin, utilisateur nuit, etc.)
clusters = kmeans.predict(X_scaled)

# ==========================================
# 3. CRÉATION DU DATASET FINAL
# ==========================================
# On combine les données brutes ET les résultats des analyses précédentes
df_rf = pd.DataFrame({
    # --- Nouvelles features calculées (Meta-features) ---
    'distance_cluster': distances,
    'erreur_reconstruction': reconstruction_errors,
    'score_anomalie': anomaly_scores,
    'cluster': clusters,
    
    # --- Features originales (Contexte) ---
    'connexions_par_jour': df['connexions_par_jour'],
    'heure_connexion': df['heure_connexion'],
    'volume_data_mb': df['volume_data_mb'],
    'requetes_echouees': df['requetes_echouees']
})

# --- CRÉATION DE LA CIBLE (LABEL) ---
# Le Random Forest a besoin d'apprendre ce qui est "Bien" (1) ou "Mal" (0).
# On utilise la colonne 'type' de notre CSV simulé pour créer cette vérité terrain.
df_rf['autoriser'] = (df['type'] == 'normal').astype(int)

print(f"✅ Dataset enrichi créé : {df_rf.shape} lignes/colonnes")

# ==========================================
# 4. ENTRAÎNEMENT DU RANDOM FOREST
# ==========================================
# Séparation Features (X) / Target (y)
X_rf = df_rf.drop('autoriser', axis=1)
y_rf = df_rf['autoriser']

# Division Train / Test (80% apprentissage, 20% validation)
# stratify=y_rf assure qu'on a la même proportion de hackers dans le train et le test
X_train, X_test, y_train, y_test = train_test_split(
    X_rf, y_rf, test_size=0.2, random_state=42, stratify=y_rf
)

print("\n🌳 Entraînement du Random Forest en cours...")
rf_model = RandomForestClassifier(
    n_estimators=100,    # Utilise 100 arbres de décision (vote majoritaire)
    max_depth=10,        # Limite la profondeur pour éviter le sur-apprentissage
    random_state=42,     # Reproductibilité
    n_jobs=-1            # Utilise tous les cœurs du processeur
)

rf_model.fit(X_train, y_train)
print("✅ Modèle entraîné !")

# ==========================================
# 5. ÉVALUATION ET VISUALISATION
# ==========================================
y_pred = rf_model.predict(X_test)

print("\n📈 RÉSULTATS DE LA DÉCISION :")
print("=" * 60)
print(f"Précision globale : {accuracy_score(y_test, y_pred)*100:.2f}%")
print("\n📋 Rapport détaillé :")
print(classification_report(y_test, y_pred, target_names=['Refusé (Suspect)', 'Autorisé (Normal)']))

# Visualisation (Matrice et Importance)
plt.figure(figsize=(14, 6))

# Graphique 1 : Matrice de Confusion
plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Refusé', 'Autorisé'],
            yticklabels=['Refusé', 'Autorisé'])
plt.title('Matrice de Confusion : Réalité vs Prédiction')
plt.ylabel('Vrai statut')
plt.xlabel('Décision du modèle')

# Graphique 2 : Importance des Features
# Ce graphique nous dit QUOI a le plus influencé la décision (ex: est-ce l'heure ou l'erreur autoencoder ?)
feature_importance = pd.DataFrame({
    'feature': X_rf.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

plt.subplot(1, 2, 2)
sns.barplot(x='importance', y='feature', data=feature_importance, palette='viridis')
plt.title('Quels critères influencent la décision ?')
plt.tight_layout()

plt.savefig('resultats_decision.png', dpi=300)
print("\n📊 Graphique sauvegardé sous 'resultats_decision.png'")
# plt.show() # Décommenter si vous exécutez localement avec écran

# ==========================================
# 6. SAUVEGARDE ET TEST FINAL
# ==========================================

# Test sur 3 exemples concrets du jeu de test
print("\n🧪 SIMULATION DE DÉCISION EN TEMPS RÉEL :")
indices_test = X_test.head(3).index
for i in indices_test:
    data_point = X_test.loc[[i]]
    prediction = rf_model.predict(data_point)[0]
    confiance = rf_model.predict_proba(data_point).max()
    
    status = "✅ ACCÈS AUTORISÉ" if prediction == 1 else "❌ ACCÈS REFUSÉ (ALERTE SÉCURITÉ)"
    print(f"Utilisateur {i} -> {status} (Confiance: {confiance*100:.1f}%)")

# Sauvegarde du modèle final
with open('random_forest_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

print("\n💾 Le cerveau du système est sauvegardé : 'random_forest_model.pkl'")
print("🎉 SYSTÈME COMPLET TERMINÉ.")