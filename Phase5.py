import pandas as pd
import numpy as np
import pickle

# ==========================================
# 1. CHARGEMENT DU "CERVEAU" DU SYSTÈME
# ==========================================
print("🔄 Initialisation du système de sécurité...")

# On charge les outils statistiques (pour mettre les données à la même échelle)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# On charge l'expert en "Groupes" (K-Means)
with open('kmeans_model.pkl', 'rb') as f:
    kmeans = pickle.load(f)

# On charge le seuil critique défini statistiquement
with open('threshold.pkl', 'rb') as f:
    threshold = pickle.load(f)

# On charge le juge final (Random Forest)
with open('random_forest_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)

# On charge l'expert en "Anomalies subtiles" (Autoencoder)
# Bloc try/except pour éviter que tout plante si TensorFlow manque
try:
    from tensorflow import keras
    autoencoder = keras.models.load_model('autoencoder_model.h5')
except:
    autoencoder = None
    print("⚠️ Attention : Autoencoder non chargé (mode dégradé activé)")

print("✅ Système armé et prêt !")

# ==========================================
# 2. CŒUR DU SYSTÈME : LA FONCTION DE JUGEMENT
# ==========================================
def verifier_acces(connexions, heure, volume_mb, duree_min, requetes_echec):
    """
    Cette fonction est le point d'entrée unique.
    Elle prend les données brutes d'une connexion et rend un verdict.
    """
    
    # --- ÉTAPE A : Prétraitement ---
    # On transforme les données brutes (ex: 100 Mo) en données normalisées (ex: 0.5)
    # pour que les modèles puissent les comprendre.
    features = np.array([[connexions, heure, volume_mb, duree_min, requetes_echec]])
    features_scaled = scaler.transform(features)
    
    # --- ÉTAPE B : Interrogation du K-Means ---
    # "À quel profil type cet utilisateur ressemble-t-il ?"
    # On calcule la distance mathématique avec les centres connus.
    distances = [np.linalg.norm(features_scaled[0] - center) 
                 for center in kmeans.cluster_centers_]
    distance_min = min(distances) # Distance au profil le plus proche
    cluster = np.argmin(distances) # ID du profil (ex: Profil 0 = Admin)
    
    # --- ÉTAPE C : Interrogation de l'Autoencoder ---
    # "Est-ce que cette connexion semble bizarre ou corrompue ?"
    if autoencoder:
        reconstruction = autoencoder.predict(features_scaled, verbose=0)
        # Calcul de l'erreur quadratique (différence entre réalité et reconstruction)
        erreur = np.mean(np.square(features_scaled - reconstruction))
    else:
        erreur = 0
    
    # On normalise cette erreur par rapport au seuil appris
    score_anomalie = erreur / threshold if threshold > 0 else 0
    
    # --- ÉTAPE D : Assemblage des preuves ---
    # On crée un tableau qui contient TOUT ce qu'on sait pour le juge final
    X_rf = pd.DataFrame({
        'distance_cluster': [distance_min],      # Preuve 1 : Est-il loin de son groupe ?
        'erreur_reconstruction': [erreur],       # Preuve 2 : Est-ce une anomalie mathématique ?
        'score_anomalie': [score_anomalie],      # Preuve 3 : Gravité de l'anomalie
        'cluster': [cluster],                    # Preuve 4 : Qui est-ce ?
        'connexions_par_jour': [connexions],     # Contexte
        'heure_connexion': [heure],              # Contexte
        'volume_data_mb': [volume_mb],           # Contexte
        'requetes_echouees': [requetes_echec]    # Contexte
    })
    
    # --- ÉTAPE E : Verdict Final (Random Forest) ---
    # Le modèle décide : 1 (Autoriser) ou 0 (Refuser)
    prediction = rf_model.predict(X_rf)[0]
    
    # On récupère aussi la probabilité (indice de confiance)
    probabilite = rf_model.predict_proba(X_rf)[0]
    
    decision = "Autoriser" if prediction == 1 else "Refuser"
    # Si autorisé, confiance = proba de 1. Si refusé, confiance = proba de 0.
    confiance = probabilite[1] if prediction == 1 else probabilite[0]
    
    # On package tous les détails pour les logs ou le tableau de bord
    details = {
        'cluster': int(cluster),
        'distance_cluster': float(distance_min),
        'erreur_reconstruction': float(erreur),
        'score_anomalie': float(score_anomalie),
        'seuil_anomalie': float(threshold),
        'probabilite_autoriser': float(probabilite[1]),
        'probabilite_refuser': float(probabilite[0])
    }
    
    return decision, confiance * 100, details


# ==========================================
# 3. INTERFACE UTILISATEUR (CLI)
# ==========================================
def interface_cli():
    """Boucle interactive pour tester le système manuellement"""
    
    print("\n" + "="*70)
    print("🔐 CONTRÔLE D'ACCÈS ZERO TRUST - MODE INTERACTIF")
    print("="*70)
    
    while True:
        print("\n" + "-"*70)
        print("📝 Simulation d'une nouvelle demande de connexion")
        print("-" * 70)
        
        premier_input = input("\n🔢 Nombre de connexions par jour (ou 'q' pour quitter) : ")
        if premier_input.lower() == 'q':
            print("\n👋 Arrêt du système.")
            break
            
        try:
            # Saisie des données simulées
            connexions = int(premier_input)
            heure = int(input("🕐 Heure de connexion (0-23) : "))
            volume_mb = int(input("📊 Volume de données (MB) : "))
            duree_min = int(input("⏱️ Durée session (min) : "))
            requetes_echec = int(input("❌ Requêtes échouées : "))
            
            # APPEL DE LA FONCTION INTELLIGENTE
            print("\n🔍 Analyse des vecteurs de menace en cours...")
            decision, confiance, details = verifier_acces(
                connexions, heure, volume_mb, duree_min, requetes_echec
            )
            
            # --- AFFICHAGE DES RÉSULTATS ---
            print("\n" + "="*70)
            if decision == "Autoriser":
                print(f"✅ VERDICT : ACCÈS AUTORISÉ")
                couleur = "vert"
            else:
                print(f"⛔ VERDICT : ACCÈS REFUSÉ (MENACE DÉTECTÉE)")
                couleur = "rouge"
            print("="*70)
            
            print(f"📈 Indice de confiance IA : {confiance:.1f}%")
            
            print("\n🔬 Pourquoi cette décision ? (Métadonnées)")
            print(f"   • Profil détecté (Cluster) : {details['cluster']}")
            print(f"   • Score d'anomalie global  : {details['score_anomalie']:.2f} (Seuil: 1.0)")
            
            # Logique conditionnelle pour expliquer à l'humain
            print("\n💡 Analyse comportementale :")
            
            # Si le score d'anomalie est élevé (Autoencoder/Kmeans)
            if details['score_anomalie'] > 1.5:
                print("   ⚠️ ALERTE CRITIQUE : Comportement ne correspondant à aucun standard connu.")
            elif details['score_anomalie'] > 1.0:
                print("   ⚠️ AVERTISSEMENT : Comportement suspect détecté.")
            else:
                print("   ✅ RAS : Comportement conforme aux habitudes.")
            
            # Si des règles métier simples sont violées (pour l'explication)
            if heure < 6 or heure > 22:
                print("   ⏰ Note : Horaire atypique pour ce profil.")
            if requetes_echec > 5:
                print("   ❌ Note : Taux d'échec technique anormalement élevé (Brute force ?).")
            
        except ValueError:
            print("\n❌ Erreur de saisie : Merci d'entrer des nombres entiers.")
        except Exception as e:
            print(f"\n❌ Erreur système : {e}")


# ==========================================
# 4. SCÉNARIOS DE TEST AUTOMATISÉS
# ==========================================
def tester_exemples():
    """Lance une batterie de tests sur des profils types"""
    
    print("\n" + "="*70)
    print("🧪 BANC DE TEST AUTOMATISÉ")
    print("="*70)
    
    exemples = [
        {
            'nom': 'Employé Modèle (Standard)',
            'data': (10, 14, 100, 60, 1) # Tout est moyen
        },
        {
            'nom': 'Hacker (Attaque par force brute / Exfiltration)',
            'data': (35, 3, 800, 10, 25) # Beaucoup de data, nuit, beaucoup d'échecs
        },
        {
            'nom': 'Cas Limite (Travailleur de nuit)',
            'data': (20, 23, 300, 45, 8) # Un peu limite, mais peut-être légitime ?
        }
    ]
    
    for ex in exemples:
        print(f"\n🔹 Test du scénario : {ex['nom']}")
        connexions, heure, volume, duree, echecs = ex['data']
        
        # Appel de la fonction
        decision, confiance, _ = verifier_acces(connexions, heure, volume, duree, echecs)
        
        resultat = "✅ AUTORISÉ" if decision == "Autoriser" else "❌ REFUSÉ"
        print(f"   -> Résultat : {resultat} (Confiance: {confiance:.1f}%)")


# ==========================================
# 5. POINT D'ENTRÉE PRINCIPAL
# ==========================================
if __name__ == "__main__":
    # Petit menu pour choisir le mode
    print("\n🖥️ TERMINAL DE SÉCURITÉ IA")
    print("1. Lancer les scénarios de test prédéfinis")
    print("2. Mode interactif (Saisie manuelle)")
    
    choix = input("\nVotre choix : ")
    
    if choix == "2":
        interface_cli()
    else:
        tester_exemples()
    
    print("\n✅ Fin de session.")