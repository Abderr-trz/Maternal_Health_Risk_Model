"""
Script Simple - Prédiction Rapide
Usage: python quick_predict.py <humidity> <heartrate> <health_indicator>
Exemple: python quick_predict.py 98 75 7
"""

import sys
import pickle
import pandas as pd
from pathlib import Path

def predict_quick(humidity, heartrate, health_indicator):
    """Fait une prédiction rapide"""
    
    # Charger le modèle
    model_path = Path(__file__).parent / "03_Production_App" / "models" / "model_3sensors.pkl"
    metadata_path = Path(__file__).parent / "03_Production_App" / "models" / "model_3sensors_metadata.pkl"
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    # Calculer features
    features_dict = {
        'Humidity': humidity,
        'HeartRate': heartrate,
        'HealthIndicator': health_indicator,
        'HR_Deviation': abs(heartrate - 75),
        'Humidity_Deviation': abs(humidity - 98),
        'Health_Deviation': abs(health_indicator - 7),
        'High_HR': 1 if heartrate > 100 else 0,
        'Low_HR': 1 if heartrate < 60 else 0,
        'Fever': 1 if humidity > 99 else 0,
        'Health_Risk': 1 if health_indicator > 10 else 0,
        'HR_Health_Interaction': heartrate * health_indicator,
        'RiskScore_3Sensors': (
            abs(heartrate - 75) / 10 +
            abs(humidity - 98) * 2 +
            abs(health_indicator - 7) * 1.5
        )
    }
    
    # Créer DataFrame
    feature_names = metadata['features']
    X = pd.DataFrame([[features_dict[f] for f in feature_names]], columns=feature_names)
    
    # Prédiction
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    # Affichage
    print("\n" + "=" * 60)
    print("🔮 PRÉDICTION RAPIDE")
    print("=" * 60)
    print(f"\n📊 Entrées :")
    print(f"   Humidité : {humidity}°F")
    print(f"   Fréquence cardiaque : {heartrate} BPM")
    print(f"   Indicateur santé : {health_indicator}")
    
    risk_emoji = {'low risk': '✅', 'mid risk': '⚠️', 'high risk': '🚨'}
    emoji = risk_emoji.get(prediction, '❓')
    
    print(f"\n{emoji} Résultat : {prediction.upper()}")
    print(f"\n📊 Probabilités :")
    for cls, prob in zip(model.classes_, probabilities):
        print(f"   {cls:12s} : {prob:.1%}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    if len(sys.argv) == 4:
        try:
            humidity = float(sys.argv[1])
            heartrate = float(sys.argv[2])
            health = float(sys.argv[3])
            predict_quick(humidity, heartrate, health)
        except ValueError:
            print("❌ Erreur : Les valeurs doivent être numériques")
            print("Usage: python quick_predict.py <humidity> <heartrate> <health_indicator>")
    else:
        print("Usage: python quick_predict.py <humidity> <heartrate> <health_indicator>")
        print("\nExemple:")
        print("  python quick_predict.py 98 75 7")
        print("\nOu lancez sans arguments pour mode interactif:")
        
        try:
            print("\nEntrez les valeurs :")
            humidity = float(input("  Humidité (°F) : "))
            heartrate = float(input("  Fréquence cardiaque (BPM) : "))
            health = float(input("  Indicateur santé : "))
            predict_quick(humidity, heartrate, health)
        except (ValueError, KeyboardInterrupt):
            print("\n❌ Annulé ou valeur invalide\n")
