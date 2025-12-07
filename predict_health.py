"""
Script Simple de Prédiction - Modèle 3 Capteurs
Permet de faire des prédictions de risque de santé avec 3 valeurs de capteurs
"""

import pickle
import pandas as pd
from pathlib import Path

# Chemins
MODEL_PATH = Path(__file__).parent / "03_Production_App" / "models" / "model_3sensors.pkl"
METADATA_PATH = Path(__file__).parent / "03_Production_App" / "models" / "model_3sensors_metadata.pkl"

def load_model():
    """Charge le modèle et ses métadonnées"""
    print("📂 Chargement du modèle 3 capteurs...\n")
    
    if not MODEL_PATH.exists():
        print("❌ ERREUR : Modèle non trouvé !")
        print(f"   Chemin attendu : {MODEL_PATH}")
        return None, None
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    with open(METADATA_PATH, 'rb') as f:
        metadata = pickle.load(f)
    
    print("✅ Modèle chargé avec succès !")
    print(f"   Accuracy : {metadata['accuracy']:.2%}")
    print(f"   Classes : {', '.join(metadata['classes'])}\n")
    
    return model, metadata

def calculate_features(humidity, heartrate, health_indicator):
    """
    Calcule toutes les features nécessaires à partir des 3 valeurs de capteurs
    
    Args:
        humidity: Température corporelle / Humidité (°F)
        heartrate: Fréquence cardiaque (BPM)
        health_indicator: Indicateur de santé (proxy SpO2)
    """
    features = {
        # Features de base
        'Humidity': humidity,
        'HeartRate': heartrate,
        'HealthIndicator': health_indicator,
        
        # Features dérivées - Déviations
        'HR_Deviation': abs(heartrate - 75),
        'Humidity_Deviation': abs(humidity - 98),
        'Health_Deviation': abs(health_indicator - 7),
        
        # Indicateurs binaires
        'High_HR': 1 if heartrate > 100 else 0,
        'Low_HR': 1 if heartrate < 60 else 0,
        'Fever': 1 if humidity > 99 else 0,
        'Health_Risk': 1 if health_indicator > 10 else 0,
        
        # Interactions
        'HR_Health_Interaction': heartrate * health_indicator,
        
        # Score de risque composite
        'RiskScore_3Sensors': (
            abs(heartrate - 75) / 10 +
            abs(humidity - 98) * 2 +
            abs(health_indicator - 7) * 1.5
        )
    }
    
    return features

def predict(model, metadata, humidity, heartrate, health_indicator):
    """
    Fait une prédiction avec les 3 valeurs de capteurs
    
    Args:
        model: Modèle entraîné
        metadata: Métadonnées du modèle
        humidity: Température corporelle (°F)
        heartrate: Fréquence cardiaque (BPM)
        health_indicator: Indicateur de santé
    """
    print("=" * 70)
    print("🔮 PRÉDICTION DE RISQUE DE SANTÉ")
    print("=" * 70 + "\n")
    
    print("📊 Valeurs des capteurs :")
    print(f"   🌡️  Humidité corporelle : {humidity}°F")
    print(f"   ❤️  Fréquence cardiaque : {heartrate} BPM")
    print(f"   🩺 Indicateur de santé : {health_indicator}")
    
    # Calculer toutes les features
    features_dict = calculate_features(humidity, heartrate, health_indicator)
    
    # Créer le DataFrame avec les features dans le bon ordre
    feature_names = metadata['features']
    X = pd.DataFrame([[features_dict[f] for f in feature_names]], columns=feature_names)
    
    # Prédiction
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    # Affichage du résultat
    print("\n" + "=" * 70)
    print("📋 RÉSULTAT")
    print("=" * 70 + "\n")
    
    # Emoji selon le risque
    risk_emoji = {
        'low risk': '✅',
        'mid risk': '⚠️',
        'high risk': '🚨'
    }
    
    emoji = risk_emoji.get(prediction, '❓')
    print(f"   {emoji} Niveau de risque prédit : {prediction.upper()}\n")
    
    print("📊 Confiance par classe :")
    for cls, prob in zip(model.classes_, probabilities):
        bar = "█" * int(prob * 40)
        emoji_cls = risk_emoji.get(cls, '❓')
        print(f"   {emoji_cls} {cls:12s} : {bar} {prob:.1%}")
    
    print("\n" + "=" * 70 + "\n")
    
    return prediction, probabilities

def interactive_mode(model, metadata):
    """Mode interactif pour entrer des valeurs"""
    print("\n" + "=" * 70)
    print("🎯 MODE INTERACTIF - Entrez vos valeurs")
    print("=" * 70 + "\n")
    
    print("Entrez les valeurs des 3 capteurs :\n")
    
    try:
        humidity = float(input("🌡️  Humidité corporelle (°F) [ex: 98] : "))
        heartrate = float(input("❤️  Fréquence cardiaque (BPM) [ex: 75] : "))
        health_indicator = float(input("🩺 Indicateur de santé [ex: 7] : "))
        
        print()
        predict(model, metadata, humidity, heartrate, health_indicator)
        
    except ValueError:
        print("\n❌ Erreur : Veuillez entrer des valeurs numériques valides.\n")
    except KeyboardInterrupt:
        print("\n\n⏭️  Annulé.\n")

def test_examples(model, metadata):
    """Teste avec des exemples prédéfinis"""
    print("\n" + "=" * 70)
    print("🧪 EXEMPLES DE PRÉDICTIONS")
    print("=" * 70 + "\n")
    
    examples = [
        {
            'name': '✅ Cas Normal',
            'humidity': 98,
            'heartrate': 75,
            'health': 7
        },
        {
            'name': '⚠️  Risque Moyen',
            'humidity': 99,
            'heartrate': 85,
            'health': 10
        },
        {
            'name': '🚨 Risque Élevé',
            'humidity': 100,
            'heartrate': 95,
            'health': 15
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n{'─' * 70}")
        print(f"Exemple {i} : {example['name']}")
        print('─' * 70)
        
        predict(model, metadata, 
                example['humidity'], 
                example['heartrate'], 
                example['health'])
        
        input("\nAppuyez sur Entrée pour continuer...")

def main():
    """Fonction principale"""
    print("\n" + "=" * 70)
    print("   🏥 SYSTÈME DE PRÉDICTION DE RISQUE DE SANTÉ")
    print("   Modèle : SVC 3 Capteurs")
    print("=" * 70 + "\n")
    
    # Charger le modèle
    model, metadata = load_model()
    if model is None:
        return
    
    # Menu
    while True:
        print("\n" + "─" * 70)
        print("MENU :")
        print("  1. Faire une prédiction (mode interactif)")
        print("  2. Voir des exemples de prédictions")
        print("  3. Prédiction rapide (valeurs par défaut)")
        print("  4. Quitter")
        print("─" * 70)
        
        choice = input("\nVotre choix (1-4) : ").strip()
        
        if choice == '1':
            interactive_mode(model, metadata)
        
        elif choice == '2':
            test_examples(model, metadata)
        
        elif choice == '3':
            # Prédiction rapide avec valeurs normales
            predict(model, metadata, 98, 75, 7)
        
        elif choice == '4':
            print("\n👋 Au revoir !\n")
            break
        
        else:
            print("\n❌ Choix invalide. Veuillez choisir entre 1 et 4.\n")

if __name__ == "__main__":
    main()
