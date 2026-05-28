import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Charger le dataset
print("Chargement du dataset...")
df = pd.read_csv('Zero Trust IDS/datasets.csv')

print("✓ Dataset chargé avec succès!")
print(f"Dimensions : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")

# Nettoyer les noms de colonnes
df.columns = df.columns.str.strip()

# Informations générales
print("=" * 60)
print("INFORMATIONS GÉNÉRALES")
print("=" * 60)
print(df.info())

# Statistiques descriptives
print("\n" + "=" * 60)
print("STATISTIQUES DES FEATURES NUMÉRIQUES")
print("=" * 60)
print(df.describe())

# Vérifier les valeurs manquantes
print("\n" + "=" * 60)
print("VALEURS MANQUANTES")
print("=" * 60)
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0].sort_values(ascending=False))
else:
    print("✓ Aucune valeur manquante!")

# Distribution des labels
print("=" * 60)
print("DISTRIBUTION DES LABELS")
print("=" * 60)

# La colonne peut avoir des espaces
label_col = [col for col in df.columns if 'label' in col.lower()][0]
print(f"Colonne de labels : '{label_col}'")

label_counts = df[label_col].value_counts()
print("\n", label_counts)

# Pourcentages
print("\nPourcentages :")
for label, count in label_counts.items():
    pct = (count / len(df)) * 100
    print(f"  {label}: {pct:.2f}%")

# Visualisation
plt.figure(figsize=(12, 6))
label_counts.plot(kind='bar', color=['green' if 'BENIGN' in str(x) else 'red' for x in label_counts.index])
plt.title('Distribution des types de trafic - Friday DDos', fontsize=14, fontweight='bold')
plt.xlabel('Type de trafic')
plt.ylabel('Nombre d\'occurrences')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# Nettoyage des données
print("=" * 60)
print("NETTOYAGE DES DONNÉES")
print("=" * 60)

# 1. Remplacer les valeurs infinies
print("\n1. Gestion des valeurs infinies...")
inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
print(f"   Valeurs infinies trouvées : {inf_count:,}")

df.replace([np.inf, -np.inf], np.nan, inplace=True)
print("   ✓ Valeurs infinies remplacées par NaN")

# 2. Supprimer les lignes avec NaN
print("\n2. Suppression des NaN...")
before = len(df)
df_clean = df.dropna()
after = len(df_clean)
print(f"   Avant : {before:,} lignes")
print(f"   Après : {after:,} lignes")
print(f"   Supprimé : {before - after:,} lignes ({(before-after)/before*100:.2f}%)")

# 3. Supprimer les colonnes avec variance nulle
print("\n3. Colonnes avec variance nulle...")
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
zero_var_cols = [col for col in numeric_cols if df_clean[col].nunique() <= 1]
if zero_var_cols:
    print(f"   Colonnes à supprimer : {len(zero_var_cols)}")
    df_clean = df_clean.drop(columns=zero_var_cols)
else:
    print("   ✓ Aucune colonne à supprimer")

# 4. Créer un label binaire
print("\n4. Création du label binaire...")
label_col = [col for col in df_clean.columns if 'label' in col.lower()][0]
df_clean['Label_Binary'] = (df_clean[label_col] != 'BENIGN').astype(int)
print("   0 = BENIGN (Autoriser)")
print("   1 = ATTAQUE (Bloquer)")
print(f"\n   Distribution :")
print(df_clean['Label_Binary'].value_counts())

print("\n✓ Nettoyage terminé!")
print(f"Dataset final : {df_clean.shape[0]:,} lignes × {df_clean.shape[1]} colonnes")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("PRÉPARATION POUR LES MODÈLES ML")
print("=" * 60)

# 1. Sélectionner les features numériques
label_col = [col for col in df_clean.columns if 'label' in col.lower()][0]
numeric_features = df_clean.select_dtypes(include=[np.number]).columns.tolist()
numeric_features = [col for col in numeric_features if 'label' not in col.lower()]

print(f"\n1. Features numériques : {len(numeric_features)}")

# 2. Préparer X et y
X = df_clean[numeric_features]
y = df_clean['Label_Binary']

print(f"\n2. Dimensions :")
print(f"   X : {X.shape}")
print(f"   y : {y.shape}")

# 3. Split Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n3. Split Train/Test (80/20) :")
print(f"   Train : {X_train.shape[0]:,} lignes")
print(f"   Test  : {X_test.shape[0]:,} lignes")

# 4. Normalisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n4. Normalisation StandardScaler :")
print(f"   ✓ Moyenne = 0, Écart-type = 1")

# 5. Séparer le trafic NORMAL (pour K-Means et Autoencoder)
X_train_normal = X_train_scaled[y_train == 0]
y_train_normal = y_train[y_train == 0]

X_train_attack = X_train_scaled[y_train == 1]
y_train_attack = y_train[y_train == 1]

print(f"\n5. Séparation Normal/Attaque :")
print(f"   Trafic NORMAL (train)  : {len(X_train_normal):,} lignes")
print(f"   Trafic ATTAQUE (train) : {len(X_train_attack):,} lignes")
print(f"   Trafic NORMAL (test)   : {(y_test == 0).sum():,} lignes")
print(f"   Trafic ATTAQUE (test)  : {(y_test == 1).sum():,} lignes")

print("\n✓ Données prêtes pour l'entraînement!")

# Sauvegarder pour utilisation ultérieure
import pickle

data_dict = {
    'X_train': X_train,
    'X_test': X_test,
    'y_train': y_train,
    'y_test': y_test,
    'X_train_scaled': X_train_scaled,
    'X_test_scaled': X_test_scaled,
    'X_train_normal': X_train_normal,
    'scaler': scaler,
    'feature_names': numeric_features
}

with open('cicids_prepared_data', 'wb') as f:
    pickle.dump(data_dict, f)
    
print("\n✓ Données sauvegardées dans 'cicids_prepared_data.pkl'")