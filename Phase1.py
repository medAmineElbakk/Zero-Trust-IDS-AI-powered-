import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Fixer le seed pour avoir toujours les mêmes résultats
np.random.seed(42)

# Fonction pour créer des utilisateurs NORMAUX
def creer_utilisateurs_normaux(n=800):
    """
    Crée des données pour des utilisateurs normaux
    n : nombre d'utilisateurs
    """
    data = []
    
    for i in range(n):
        # Utilisateur normal : connexions régulières
        connexions_par_jour = np.random.randint(5, 15)  # Entre 5 et 15 connexions
        heure_connexion = np.random.randint(8, 18)  # Entre 8h et 18h (heures de travail)
        volume_data_mb = np.random.randint(50, 200)  # Entre 50 et 200 MB
        duree_session_min = np.random.randint(30, 120)  # Entre 30 et 120 minutes
        requetes_echouees = np.random.randint(0, 3)  # Très peu d'échecs
        
        data.append({
            'user_id': f'user_{i}',
            'connexions_par_jour': connexions_par_jour,
            'heure_connexion': heure_connexion,
            'volume_data_mb': volume_data_mb,
            'duree_session_min': duree_session_min,
            'requetes_echouees': requetes_echouees,
            'type': 'normal'
        })
    
    return pd.DataFrame(data)

# Fonction pour créer des utilisateurs SUSPECTS
def creer_utilisateurs_suspects(n=200):
    """
    Crée des données pour des utilisateurs suspects (attaquants)
    n : nombre d'utilisateurs
    """
    data = []
    
    for i in range(n):
        # Utilisateur suspect : comportement anormal
        connexions_par_jour = np.random.randint(20, 50)  # BEAUCOUP de connexions
        heure_connexion = np.random.choice([2, 3, 4, 23])  # Heures bizarres (nuit)
        volume_data_mb = np.random.randint(300, 1000)  # BEAUCOUP de données
        duree_session_min = np.random.randint(5, 20)  # Sessions très courtes
        requetes_echouees = np.random.randint(10, 30)  # BEAUCOUP d'échecs
        
        data.append({
            'user_id': f'suspect_{i}',
            'connexions_par_jour': connexions_par_jour,
            'heure_connexion': heure_connexion,
            'volume_data_mb': volume_data_mb,
            'duree_session_min': duree_session_min,
            'requetes_echouees': requetes_echouees,
            'type': 'suspect'
        })
    
    return pd.DataFrame(data)

# Créer les datasets
print("📊 Création des données...")
df_normaux = creer_utilisateurs_normaux(800)
df_suspects = creer_utilisateurs_suspects(200)

# Combiner les deux
df_complet = pd.concat([df_normaux, df_suspects], ignore_index=True)

# Mélanger les données
df_complet = df_complet.sample(frac=1).reset_index(drop=True)

print(f"✅ Dataset créé : {len(df_complet)} utilisateurs")
print(f"   - Normaux : {len(df_normaux)}")
print(f"   - Suspects : {len(df_suspects)}")
print("\n📋 Aperçu des données :")
print(df_complet.head(10))

# Statistiques
print("\n📈 Statistiques :")
print(df_complet.groupby('type').mean())

# Sauvegarder les données
df_complet.to_csv('donnees_utilisateurs.csv', index=False)
print("\n💾 Données sauvegardées dans 'donnees_utilisateurs.csv'")

# Visualisation
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Graphique 1 : Connexions par jour
axes[0, 0].hist([df_normaux['connexions_par_jour'], df_suspects['connexions_par_jour']], 
                 label=['Normal', 'Suspect'], bins=20, alpha=0.7)
axes[0, 0].set_xlabel('Connexions par jour')
axes[0, 0].set_ylabel('Fréquence')
axes[0, 0].set_title('Distribution des connexions')
axes[0, 0].legend()

# Graphique 2 : Heure de connexion
axes[0, 1].hist([df_normaux['heure_connexion'], df_suspects['heure_connexion']], 
                 label=['Normal', 'Suspect'], bins=24, alpha=0.7)
axes[0, 1].set_xlabel('Heure de connexion')
axes[0, 1].set_ylabel('Fréquence')
axes[0, 1].set_title('Heures de connexion')
axes[0, 1].legend()

# Graphique 3 : Volume de données
axes[1, 0].hist([df_normaux['volume_data_mb'], df_suspects['volume_data_mb']], 
                 label=['Normal', 'Suspect'], bins=20, alpha=0.7)
axes[1, 0].set_xlabel('Volume données (MB)')
axes[1, 0].set_ylabel('Fréquence')
axes[1, 0].set_title('Volume de données transférées')
axes[1, 0].legend()

# Graphique 4 : Requêtes échouées
axes[1, 1].hist([df_normaux['requetes_echouees'], df_suspects['requetes_echouees']], 
                 label=['Normal', 'Suspect'], bins=20, alpha=0.7)
axes[1, 1].set_xlabel('Requêtes échouées')
axes[1, 1].set_ylabel('Fréquence')
axes[1, 1].set_title('Nombre de requêtes échouées')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('visualisation_donnees.png', dpi=300, bbox_inches='tight')
print("📊 Graphiques sauvegardés dans 'visualisation_donnees.png'")
plt.show()