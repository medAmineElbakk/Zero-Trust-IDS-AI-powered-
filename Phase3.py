import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split

# Si vous utilisez TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    USE_TF = True
except:
    USE_TF = False
    print("⚠️ TensorFlow non installé, utilisation de PyTorch")
    import torch
    import torch.nn as nn
    import torch.optim as optim

print("🔷 PHASE 3 : AUTOENCODER POUR DÉTECTION D'ANOMALIES")
print("=" * 60)

# Charger les données
df = pd.read_csv('donnees_utilisateurs.csv')

# Charger le scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Préparer les features
features = ['connexions_par_jour', 'heure_connexion', 'volume_data_mb', 
            'duree_session_min', 'requetes_echouees']

# IMPORTANT : Entraîner l'autoencoder UNIQUEMENT sur les données normales
df_normaux = df[df['type'] == 'normal'].copy()
X_train_normal = df_normaux[features].values
X_train_normal_scaled = scaler.transform(X_train_normal)

print(f"✅ Données d'entraînement : {len(X_train_normal_scaled)} utilisateurs normaux")

# Diviser en train/validation
X_train, X_val = train_test_split(X_train_normal_scaled, test_size=0.2, random_state=42)

print(f"   - Entraînement : {len(X_train)}")
print(f"   - Validation : {len(X_val)}")

# ============== OPTION TENSORFLOW ==============
if USE_TF:
    print("\n🔧 Construction de l'Autoencoder (TensorFlow)...")
    
    # Architecture de l'autoencoder
    input_dim = X_train.shape[1]  # 5 features
    
    # Créer le modèle
    encoder = keras.Sequential([
        layers.Dense(16, activation='relu', input_shape=(input_dim,)),
        layers.Dense(8, activation='relu'),
        layers.Dense(4, activation='relu')  # Bottleneck (compression)
    ])
    
    decoder = keras.Sequential([
        layers.Dense(8, activation='relu', input_shape=(4,)),
        layers.Dense(16, activation='relu'),
        layers.Dense(input_dim, activation='linear')  # Reconstruction
    ])
    
    autoencoder = keras.Sequential([encoder, decoder])
    
    # Compiler le modèle
    autoencoder.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    print("✅ Modèle créé")
    print(autoencoder.summary())
    
    # Entraîner l'autoencoder
    print("\n🚀 Entraînement en cours...")
    history = autoencoder.fit(
        X_train, X_train,  # Input = Output pour autoencoder
        epochs=50,
        batch_size=32,
        validation_data=(X_val, X_val),
        verbose=0
    )
    
    print("✅ Entraînement terminé !")
    
    # Visualiser la perte
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('Evolution de la perte pendant l\'entraînement')
    plt.legend()
    plt.grid(True)
    
    # Calculer les erreurs de reconstruction
    print("\n📊 Calcul des erreurs de reconstruction...")
    
    # Sur les données normales
    X_normal_scaled = scaler.transform(df_normaux[features].values)
    reconstructions_normal = autoencoder.predict(X_normal_scaled, verbose=0)
    errors_normal = np.mean(np.square(X_normal_scaled - reconstructions_normal), axis=1)
    
    # Sur les données suspectes
    df_suspects = df[df['type'] == 'suspect'].copy()
    X_suspect_scaled = scaler.transform(df_suspects[features].values)
    reconstructions_suspect = autoencoder.predict(X_suspect_scaled, verbose=0)
    errors_suspect = np.mean(np.square(X_suspect_scaled - reconstructions_suspect), axis=1)
    
    # Définir le seuil (95e percentile des erreurs normales)
    threshold = np.percentile(errors_normal, 95)
    
    print(f"✅ Seuil de détection : {threshold:.4f}")
    
    # Visualiser les erreurs
    plt.subplot(1, 2, 2)
    plt.hist(errors_normal, bins=50, alpha=0.7, label='Normaux', color='blue')
    plt.hist(errors_suspect, bins=50, alpha=0.7, label='Suspects', color='red')
    plt.axvline(threshold, color='green', linestyle='--', linewidth=2, label=f'Seuil = {threshold:.4f}')
    plt.xlabel('Erreur de reconstruction (MSE)')
    plt.ylabel('Fréquence')
    plt.title('Distribution des erreurs de reconstruction')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('autoencoder_results.png', dpi=300, bbox_inches='tight')
    print("📊 Graphique sauvegardé : 'autoencoder_results.png'")
    plt.show()
    
    # Évaluer la performance
    anomalies_normal = np.sum(errors_normal > threshold)
    anomalies_suspect = np.sum(errors_suspect > threshold)
    
    print(f"\n📈 Performance de détection :")
    print(f"   - Utilisateurs normaux détectés comme anomalies : {anomalies_normal}/{len(errors_normal)} ({100*anomalies_normal/len(errors_normal):.1f}%)")
    print(f"   - Utilisateurs suspects détectés comme anomalies : {anomalies_suspect}/{len(errors_suspect)} ({100*anomalies_suspect/len(errors_suspect):.1f}%)")
    
    # Sauvegarder le modèle
    autoencoder.save('autoencoder_model.h5')
    
    # Sauvegarder le seuil
    with open('threshold.pkl', 'wb') as f:
        pickle.dump(threshold, f)
    
    print("\n💾 Modèles sauvegardés :")
    print("   - autoencoder_model.h5")
    print("   - threshold.pkl")

else:
    print("⚠️ Veuillez installer TensorFlow : pip install tensorflow")

print("\n✅ Phase 3 terminée avec succès !")
print("\n💡 L'autoencoder a appris à reconstruire les comportements normaux.")
print("   Les comportements anormaux auront une grande erreur de reconstruction !")