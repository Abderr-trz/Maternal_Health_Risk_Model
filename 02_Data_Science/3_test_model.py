"""
Script de test du modèle entraîné
Permet de tester le modèle avec des données et de visualiser ses performances
"""

import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Chemins
PROCESSED_DATA_PATH = Path(__file__).parent / "data" / "processed"
MODEL_PATH = Path(__file__).parent.parent / "03_Production_App" / "models" / "health_model.pkl"

def load_model():
    """Charge le modèle entraîné"""
    print(f"Chargement du modèle depuis {MODEL_PATH}...")
    
    if not MODEL_PATH.exists():
        print("❌ ERREUR : Modèle non trouvé !")
        print("Veuillez d'abord entraîner le modèle avec 2_train_model.py")
        return None
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    print("✓ Modèle chargé avec succès !\n")
    return model

def load_test_data():
    """Charge les données de test"""
    filepath = PROCESSED_DATA_PATH / "processed_data.csv"
    print(f"Chargement des données depuis {filepath}...")
    
    df = pd.read_csv(filepath)
    
    # Séparer features et target
    feature_columns = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
    target_column = 'RiskLevel'
    
    X = df[feature_columns]
    y = df[target_column]
    
    print(f"✓ Données chargées : {len(df)} échantillons\n")
    
    return X, y, df

def test_model_accuracy(model, X, y):
    """Teste la précision du modèle"""
    print("="*60)
    print("TEST DE PRÉCISION DU MODÈLE")
    print("="*60 + "\n")
    
    # Prédictions
    y_pred = model.predict(X)
    
    # Accuracy
    accuracy = accuracy_score(y, y_pred)
    print(f"📊 Accuracy globale : {accuracy:.2%}\n")
    
    # Rapport détaillé
    print("📋 Rapport de classification détaillé :")
    print("-" * 60)
    print(classification_report(y, y_pred))
    
    return y_pred

def plot_confusion_matrix(y_true, y_pred):
    """Affiche la matrice de confusion"""
    print("\n" + "="*60)
    print("MATRICE DE CONFUSION")
    print("="*60 + "\n")
    
    # Calculer la matrice de confusion
    cm = confusion_matrix(y_true, y_pred, labels=['low risk', 'mid risk', 'high risk'])
    
    # Créer la figure
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Low Risk', 'Mid Risk', 'High Risk'],
                yticklabels=['Low Risk', 'Mid Risk', 'High Risk'])
    plt.title('Matrice de Confusion - Modèle de Risque Maternel', fontsize=16, fontweight='bold')
    plt.ylabel('Vraie Classe', fontsize=12)
    plt.xlabel('Classe Prédite', fontsize=12)
    plt.tight_layout()
    
    # Sauvegarder
    output_path = Path(__file__).parent / "confusion_matrix.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Matrice de confusion sauvegardée : {output_path}")
    
    plt.show()

def test_single_prediction(model):
    """Teste une prédiction individuelle"""
    print("\n" + "="*60)
    print("TEST DE PRÉDICTION INDIVIDUELLE")
    print("="*60 + "\n")
    
    # Exemples de test
    test_cases = [
        {
            'name': 'Cas 1 - Risque Faible',
            'data': [25, 110, 70, 7.0, 98, 75],  # Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate
            'expected': 'low risk'
        },
        {
            'name': 'Cas 2 - Risque Élevé',
            'data': [40, 160, 100, 18, 98, 90],
            'expected': 'high risk'
        },
        {
            'name': 'Cas 3 - Risque Moyen',
            'data': [30, 120, 80, 7, 98, 70],
            'expected': 'mid risk'
        }
    ]
    
    print("🧪 Test de 3 cas cliniques :\n")
    
    for i, case in enumerate(test_cases, 1):
        # Créer le DataFrame avec les noms de colonnes
        X_test = pd.DataFrame([case['data']], 
                             columns=['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate'])
        
        # Prédiction
        prediction = model.predict(X_test)[0]
        probabilities = model.predict_proba(X_test)[0]
        
        # Affichage
        print(f"  {case['name']}")
        print(f"  Données : Age={case['data'][0]}, BP={case['data'][1]}/{case['data'][2]}, "
              f"BS={case['data'][3]}, Temp={case['data'][4]}°F, HR={case['data'][5]}")
        print(f"  Attendu  : {case['expected']}")
        print(f"  Prédit   : {prediction}")
        
        # Probabilités
        classes = model.classes_
        print(f"  Confiance :")
        for cls, prob in zip(classes, probabilities):
            print(f"    - {cls:12s} : {prob:.1%}")
        
        # Résultat
        if prediction == case['expected']:
            print(f"  ✅ CORRECT\n")
        else:
            print(f"  ❌ INCORRECT\n")

def test_custom_input(model):
    """Permet de tester avec des valeurs personnalisées"""
    print("\n" + "="*60)
    print("TEST AVEC VOS PROPRES DONNÉES")
    print("="*60 + "\n")
    
    print("Entrez les valeurs suivantes (ou appuyez sur Entrée pour passer) :\n")
    
    try:
        age = input("  Age (années) : ").strip()
        if not age:
            print("\n⏭️  Test personnalisé ignoré.\n")
            return
        
        systolic = input("  Pression systolique (mmHg) : ").strip()
        diastolic = input("  Pression diastolique (mmHg) : ").strip()
        bs = input("  Taux de sucre (mmol/L) : ").strip()
        temp = input("  Température corporelle (°F) : ").strip()
        hr = input("  Fréquence cardiaque (bpm) : ").strip()
        
        # Convertir en nombres
        data = [float(age), float(systolic), float(diastolic), 
                float(bs), float(temp), float(hr)]
        
        # Créer le DataFrame
        X_test = pd.DataFrame([data], 
                             columns=['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate'])
        
        # Prédiction
        prediction = model.predict(X_test)[0]
        probabilities = model.predict_proba(X_test)[0]
        
        # Affichage
        print("\n" + "-"*60)
        print(f"🔮 RÉSULTAT DE LA PRÉDICTION")
        print("-"*60)
        print(f"\n  Niveau de risque prédit : {prediction.upper()}")
        print(f"\n  Détail des probabilités :")
        
        classes = model.classes_
        for cls, prob in zip(classes, probabilities):
            bar = "█" * int(prob * 40)
            print(f"    {cls:12s} : {bar} {prob:.1%}")
        
        print("\n" + "-"*60 + "\n")
        
    except ValueError:
        print("\n❌ Erreur : Veuillez entrer des valeurs numériques valides.\n")
    except KeyboardInterrupt:
        print("\n\n⏭️  Test annulé.\n")

def main():
    """Fonction principale"""
    print("\n" + "="*60)
    print("   SCRIPT DE TEST DU MODÈLE - SmartHealth Monitor")
    print("="*60 + "\n")
    
    # Charger le modèle
    model = load_model()
    if model is None:
        return
    
    # Charger les données
    X, y, df = load_test_data()
    
    # Test 1 : Précision globale
    y_pred = test_model_accuracy(model, X, y)
    
    # Test 2 : Matrice de confusion
    plot_confusion_matrix(y, y_pred)
    
    # Test 3 : Prédictions individuelles
    test_single_prediction(model)
    
    # Test 4 : Test personnalisé
    test_custom_input(model)
    
    print("="*60)
    print("✓ Tests terminés !")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
