"""
Script de Test Interactif - Modèle SVC Amélioré
Teste le modèle avec vos propres valeurs
"""

import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# Chemins
MODEL_PATH = Path(__file__).parent.parent / "03_Production_App" / "models" / "improved_svc_model.pkl"
METADATA_PATH = Path(__file__).parent.parent / "03_Production_App" / "models" / "model_metadata.pkl"

def load_model():
    """Charge le modèle et ses métadonnées"""
    print("📂 Chargement du modèle...")
    
    if not MODEL_PATH.exists():
        print(f"❌ Modèle non trouvé : {MODEL_PATH}")
        print("Veuillez d'abord entraîner le modèle avec : python train_improved_svc.py")
        return None, None
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    with open(METADATA_PATH, 'rb') as f:
        metadata = pickle.load(f)
    
    print(f"✓ Modèle chargé")
    print(f"  Accuracy : {metadata['accuracy']:.2%}")
    print(f"  F1-Score : {metadata['f1']:.4f}")
    print(f"  Classes  : {metadata['classes']}")
    
    return model, metadata

def calculate_features(age, systolic, diastolic, bs, temp, hr):
    """Calcule toutes les features nécessaires"""
    features = {
        # Features de base
        'Age': age,
        'SystolicBP': systolic,
        'DiastolicBP': diastolic,
        'BS': bs,
        'BodyTemp': temp,
        'HeartRate': hr,
        
        # Features engineered
        'MAP': (systolic + 2 * diastolic) / 3,
        'PulsePressure': systolic - diastolic,
        'HighBP': 1 if (systolic >= 140 or diastolic >= 90) else 0,
        'HighBS': 1 if bs >= 10 else 0,
        'Fever': 1 if temp > 99 else 0,
        'Tachycardia': 1 if hr > 100 else 0,
        'Bradycardia': 1 if hr < 60 else 0,
        'AgeRisk': 1 if (age < 20 or age > 35) else 0,
        'BP_BS_Interaction': systolic * bs,
        'Age_BP_Interaction': age * systolic,
        'SystolicDiastolic_Ratio': systolic / (diastolic + 1),
        'RiskScore': ((systolic - 120) / 20 + (diastolic - 80) / 10 + 
                     (bs - 7) * 2 + (temp - 98) * 5 + abs(hr - 80) / 10)
    }
    
    return features

def predict(model, features_dict, feature_names):
    """Fait une prédiction"""
    # Créer le DataFrame dans le bon ordre
    X = pd.DataFrame([[features_dict[f] for f in feature_names]], columns=feature_names)
    
    # Prédiction
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    return prediction, probabilities

def display_result(prediction, probabilities, classes, features):
    """Affiche le résultat de manière claire"""
    print("\n" + "="*70)
    print("🔮 RÉSULTAT DE LA PRÉDICTION")
    print("="*70)
    
    # Symbole selon le risque
    if prediction == 'low risk':
        symbol = "✅"
        color = "FAIBLE"
    elif prediction == 'mid risk':
        symbol = "⚠️ "
        color = "MOYEN"
    else:
        symbol = "🚨"
        color = "ÉLEVÉ"
    
    print(f"\n{symbol} NIVEAU DE RISQUE : {color}")
    print(f"   Prédiction : {prediction}")
    
    print(f"\n📊 Confiance du modèle :")
    for cls, prob in zip(classes, probabilities):
        bar = "█" * int(prob * 40)
        print(f"   {cls:12s} : {bar} {prob:.1%}")
    
    # Recommandations
    print(f"\n💡 Recommandation :")
    if prediction == 'high risk':
        print("   🚨 ATTENTION : Risque élevé détecté !")
        print("   → Consultation médicale urgente recommandée")
    elif prediction == 'mid risk':
        print("   ⚠️  Surveillance accrue nécessaire")
        print("   → Suivi médical régulier conseillé")
    else:
        print("   ✅ Situation normale")
        print("   → Continuer le suivi de routine")
    
    print("\n" + "="*70 + "\n")

def test_with_input():
    """Test interactif avec saisie utilisateur"""
    print("\n" + "="*70)
    print("  📝 TEST INTERACTIF DU MODÈLE")
    print("="*70 + "\n")
    
    print("Entrez les valeurs de la patiente :\n")
    
    try:
        age = float(input("  Âge (années) : "))
        systolic = float(input("  Pression systolique (mmHg) : "))
        diastolic = float(input("  Pression diastolique (mmHg) : "))
        bs = float(input("  Taux de sucre - BS (mmol/L) : "))
        temp = float(input("  Température corporelle (°F) : "))
        hr = float(input("  Fréquence cardiaque (BPM) : "))
        
        return age, systolic, diastolic, bs, temp, hr
    
    except ValueError:
        print("\n❌ Erreur : Veuillez entrer des valeurs numériques valides")
        return None

def test_predefined_cases(model, metadata):
    """Teste avec des cas prédéfinis"""
    print("\n" + "="*70)
    print("  🧪 TEST AVEC CAS PRÉDÉFINIS")
    print("="*70 + "\n")
    
    test_cases = [
        {
            'name': '✅ Cas 1 : Grossesse normale (25 ans)',
            'values': (25, 110, 70, 7.0, 98, 75)
        },
        {
            'name': '⚠️  Cas 2 : Risque moyen - Légère hypertension (32 ans)',
            'values': (32, 135, 88, 8.0, 98, 82)
        },
        {
            'name': '🚨 Cas 3 : Risque élevé - Hypertension sévère (40 ans)',
            'values': (40, 165, 105, 15, 99, 95)
        },
        {
            'name': '🚨 Cas 4 : Risque élevé - Jeune âge + complications (18 ans)',
            'values': (18, 150, 95, 12, 99, 90)
        },
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n{'─'*70}")
        print(f"{case['name']}")
        print(f"{'─'*70}")
        
        age, sys, dia, bs, temp, hr = case['values']
        
        print(f"\n📋 Données :")
        print(f"   Age={age} ans, BP={sys}/{dia} mmHg, BS={bs} mmol/L")
        print(f"   Temp={temp}°F, HR={hr} BPM")
        
        # Calculer features
        features = calculate_features(age, sys, dia, bs, temp, hr)
        
        # Prédire
        prediction, probabilities = predict(model, features, metadata['features'])
        
        # Afficher
        display_result(prediction, probabilities, metadata['classes'], features)
        
        if i < len(test_cases):
            input("Appuyez sur Entrée pour le cas suivant...")

def main():
    """Fonction principale"""
    print("\n" + "="*70)
    print("  🏥 TEST DU MODÈLE - MATERNAL HEALTH RISK")
    print("="*70 + "\n")
    
    # Charger le modèle
    model, metadata = load_model()
    if model is None:
        return
    
    while True:
        print("\n" + "="*70)
        print("  MENU PRINCIPAL")
        print("="*70)
        print("\n  1. 🧪 Tester avec des cas prédéfinis")
        print("  2. 📝 Tester avec mes propres valeurs")
        print("  3. ❌ Quitter")
        
        choice = input("\n  Votre choix (1-3) : ").strip()
        
        if choice == '1':
            test_predefined_cases(model, metadata)
        
        elif choice == '2':
            values = test_with_input()
            if values:
                age, sys, dia, bs, temp, hr = values
                
                print(f"\n📋 Récapitulatif :")
                print(f"   Age={age} ans, BP={sys}/{dia} mmHg, BS={bs} mmol/L")
                print(f"   Temp={temp}°F, HR={hr} BPM")
                
                # Calculer features
                features = calculate_features(age, sys, dia, bs, temp, hr)
                
                # Prédire
                prediction, probabilities = predict(model, features, metadata['features'])
                
                # Afficher
                display_result(prediction, probabilities, metadata['classes'], features)
        
        elif choice == '3':
            print("\n👋 Au revoir !\n")
            break
        
        else:
            print("\n❌ Choix invalide. Veuillez choisir 1, 2 ou 3.")

if __name__ == "__main__":
    main()
