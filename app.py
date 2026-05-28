"""
API FLASK - Connecte le moteur Zero Trust au Dashboard
"""
from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import time
from phase5_zero_trust_system import ZeroTrustIDS

app = Flask(__name__)
CORS(app)  # Autorise le Dashboard HTML à parler au serveur

# Initialisation globale
print("🚀 Démarrage du serveur de sécurité...")
zti = ZeroTrustIDS() # Charge vos modèles

# Chargement des données de test pour la simulation "Live"
try:
    with open('cicids_prepared_data', 'rb') as f:
        data = pickle.load(f)
    X_test = data['X_test']
    # Convertir en DataFrame si nécessaire
    if not isinstance(X_test, np.ndarray):
        X_test = X_test.values
    
    print(f"📦 Données chargées : {len(X_test)} paquets prêts à être analysés.")
except Exception as e:
    print(f"❌ Erreur chargement données: {e}")
    X_test = []

# Variable globale pour simuler le passage du temps
current_index = 0

@app.route('/api/next_packet', methods=['GET'])
def get_next_packet():
    global current_index
    
    # On boucle si on arrive à la fin des données
    if current_index >= len(X_test):
        current_index = 0
    
    # Prendre le prochain paquet (ligne de données)
    packet_features = X_test[current_index]
    
    # --- LE COEUR DU SYSTÈME : L'IA ANALYSE LE PAQUET ---
    result = zti.predict_single(packet_features, verbose=False)
    # ----------------------------------------------------
    
    current_index += 1
    
    # On ajoute une fausse IP pour le réalisme (car absente du dataset numérisé)
    fake_ip = f"192.168.1.{np.random.randint(2, 255)}"
    
    # Formater la réponse pour le HTML
    response = {
        'timestamp': result['timestamp'],
        'ip': fake_ip,
        'decision': result['decision'],
        'score': round(result['final_score'], 3),
        'risk': result['risk_level'],
        'details': {
            'attack_prob': f"{result['details']['attack_probability']*100:.1f}%",
            'anomaly': result['details']['anomaly_detected']
        }
    }
    
    return jsonify(response)

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Renvoie les stats globales du système"""
    stats = zti.get_statistics()
    return jsonify(stats)

if __name__ == '__main__':
    print("\n🟢 SERVEUR EN LIGNE : http://127.0.0.1:5000")
    print("   Ouvrez votre fichier Dashboard_Pro.html maintenant !")
    app.run(debug=True, port=5000)