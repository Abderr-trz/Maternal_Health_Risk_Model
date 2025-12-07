"""
Modèle SVC pour 3 Capteurs Seulement
Utilise uniquement : BodyTemp (Humidité), HeartRate, et BS (comme proxy pour SpO2)
Adapté du dataset Maternal Health Risk
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Chemins
RAW_DATA_PATH = Path(__file__).parent / "data" / "raw"
MODEL_OUTPUT_PATH = Path(__file__).parent.parent / "03_Production_App" / "models"

def load_and_adapt_data():
    """
    Charge le dataset et adapte pour 3 capteurs :
    - BodyTemp → Humidité corporelle (proxy)
    - HeartRate → Fréquence cardiaque
    - BS → SpO2 (proxy - taux de sucre comme indicateur de santé)
    """
    filepath = RAW_DATA_PATH / "Maternal Health Risk Data Set.csv"
    
    print("📂 Chargement du dataset Maternal Health...")
    df = pd.read_csv(filepath).dropna().drop_duplicates()
    
    print(f"✓ {len(df)} échantillons")
    
    # Sélectionner uniquement les 3 colonnes qui correspondent aux capteurs
    # On utilise BodyTemp, HeartRate, et BS comme proxy
    print("\n🔧 Adaptation pour 3 capteurs :")
    print("   1. BodyTemp    → Humidité corporelle")
    print("   2. HeartRate   → Fréquence cardiaque")
    print("   3. BS          → Indicateur de santé (proxy SpO2)")
    
    # Renommer pour clarté
    df_3sensors = df[['BodyTemp', 'HeartRate', 'BS', 'RiskLevel']].copy()
    df_3sensors.columns = ['Humidity', 'HeartRate', 'HealthIndicator', 'RiskLevel']
    
    print(f"\n📊 Distribution des classes :")
    print(df_3sensors['RiskLevel'].value_counts())
    
    return df_3sensors

def engineer_features_3sensors(df):
    """Crée des features dérivées pour les 3 capteurs"""
    print("\n🔧 Feature Engineering (3 capteurs)...")
    
    df = df.copy()
    
    # Features de base
    base_features = ['Humidity', 'HeartRate', 'HealthIndicator']
    
    # Features dérivées
    df['HR_Deviation'] = abs(df['HeartRate'] - 75)  # Écart par rapport à la normale
    df['Humidity_Deviation'] = abs(df['Humidity'] - 98)  # Écart température normale
    df['Health_Deviation'] = abs(df['HealthIndicator'] - 7)  # Écart santé normale
    
    # Indicateurs binaires
    df['High_HR'] = (df['HeartRate'] > 100).astype(int)
    df['Low_HR'] = (df['HeartRate'] < 60).astype(int)
    df['Fever'] = (df['Humidity'] > 99).astype(int)
    df['Health_Risk'] = (df['HealthIndicator'] > 10).astype(int)
    
    # Interactions
    df['HR_Health_Interaction'] = df['HeartRate'] * df['HealthIndicator']
    
    # Score de risque composite
    df['RiskScore_3Sensors'] = (
        df['HR_Deviation'] / 10 +
        df['Humidity_Deviation'] * 2 +
        df['Health_Deviation'] * 1.5
    )
    
    new_features = ['HR_Deviation', 'Humidity_Deviation', 'Health_Deviation',
                   'High_HR', 'Low_HR', 'Fever', 'Health_Risk',
                   'HR_Health_Interaction', 'RiskScore_3Sensors']
    
    all_features = base_features + new_features
    
    print(f"✓ {len(all_features)} features totales (3 de base + {len(new_features)} dérivées)")
    
    return df[all_features], df['RiskLevel'], all_features

def train_3sensor_model(X_train, y_train):
    """Entraîne le modèle SVC pour 3 capteurs"""
    print("\n🚀 Entraînement SVC (3 capteurs)...")
    print("   (2-3 minutes)\n")
    
    # Pipeline
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42, k_neighbors=3)),
        ('svc', SVC(probability=True, random_state=42))
    ])
    
    # Grille de paramètres
    param_grid = {
        'svc__C': [1, 10, 50],
        'svc__gamma': ['scale', 0.1],
        'svc__kernel': ['rbf']
    }
    
    # GridSearch
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    
    print(f"\n✓ Meilleurs paramètres :")
    for k, v in grid.best_params_.items():
        print(f"   {k:20s} : {v}")
    print(f"\n✓ Score F1 (CV) : {grid.best_score_:.4f}")
    
    return grid.best_estimator_

def evaluate(model, X_test, y_test):
    """Évalue le modèle"""
    print("\n" + "="*70)
    print("📊 ÉVALUATION - MODÈLE 3 CAPTEURS")
    print("="*70)
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n📈 Test Accuracy : {acc:.2%}")
    
    print(f"\n📋 Rapport de classification :")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred, labels=['low risk', 'mid risk', 'high risk'])
    
    # Visualisation
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low', 'Mid', 'High'],
                yticklabels=['Low', 'Mid', 'High'])
    plt.title('SVC 3 Capteurs - Maternal Health', fontsize=16, fontweight='bold')
    plt.ylabel('Vraie Classe')
    plt.xlabel('Prédite')
    plt.tight_layout()
    
    cm_path = Path(__file__).parent / "confusion_matrix_3sensors.png"
    plt.savefig(cm_path, dpi=300)
    print(f"\n✓ Matrice : {cm_path.name}")
    plt.close()
    
    return acc

def save_model(model, features, acc):
    """Sauvegarde le modèle 3 capteurs"""
    MODEL_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    model_path = MODEL_OUTPUT_PATH / "model_3sensors.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    meta = {
        'features': features,
        'accuracy': acc,
        'classes': list(model.classes_),
        'sensor_mapping': {
            'Humidity': 'BodyTemp (Humidité corporelle)',
            'HeartRate': 'Fréquence cardiaque (BPM)',
            'HealthIndicator': 'Indicateur de santé (proxy SpO2)'
        }
    }
    meta_path = MODEL_OUTPUT_PATH / "model_3sensors_metadata.pkl"
    with open(meta_path, 'wb') as f:
        pickle.dump(meta, f)
    
    print(f"\n💾 Modèle 3 capteurs sauvegardé :")
    print(f"   {model_path.name}")
    print(f"   {meta_path.name}")
    print(f"\n📊 Accuracy : {acc:.2%}")

def test_prediction_example(model, features):
    """Teste une prédiction avec 3 valeurs"""
    print("\n" + "="*70)
    print("🧪 EXEMPLE DE PRÉDICTION AVEC 3 CAPTEURS")
    print("="*70 + "\n")
    
    # Exemple : Humidité=98°F, HeartRate=75 BPM, HealthIndicator=7
    humidity = 98
    heartrate = 75
    health = 7
    
    print(f"📋 Valeurs des capteurs :")
    print(f"   Humidité corporelle : {humidity}°F")
    print(f"   Fréquence cardiaque : {heartrate} BPM")
    print(f"   Indicateur de santé : {health}")
    
    # Calculer features
    features_dict = {
        'Humidity': humidity,
        'HeartRate': heartrate,
        'HealthIndicator': health,
        'HR_Deviation': abs(heartrate - 75),
        'Humidity_Deviation': abs(humidity - 98),
        'Health_Deviation': abs(health - 7),
        'High_HR': 1 if heartrate > 100 else 0,
        'Low_HR': 1 if heartrate < 60 else 0,
        'Fever': 1 if humidity > 99 else 0,
        'Health_Risk': 1 if health > 10 else 0,
        'HR_Health_Interaction': heartrate * health,
        'RiskScore_3Sensors': (abs(heartrate - 75) / 10 + abs(humidity - 98) * 2 + abs(health - 7) * 1.5)
    }
    
    X = pd.DataFrame([[features_dict[f] for f in features]], columns=features)
    
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    print(f"\n🔮 Prédiction : {prediction}")
    print(f"\n📊 Confiance :")
    for cls, prob in zip(model.classes_, probabilities):
        bar = "█" * int(prob * 30)
        print(f"   {cls:12s} : {bar} {prob:.1%}")

def main():
    print("\n" + "="*70)
    print("  🚀 ENTRAÎNEMENT MODÈLE 3 CAPTEURS")
    print("="*70 + "\n")
    
    # Charger et adapter
    df = load_and_adapt_data()
    
    # Features
    X, y, features = engineer_features_3sensors(df)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Entraîner
    model = train_3sensor_model(X_train, y_train)
    
    # Évaluer
    acc = evaluate(model, X_test, y_test)
    
    # Sauvegarder
    save_model(model, features, acc)
    
    # Exemple de prédiction
    test_prediction_example(model, features)
    
    print("\n" + "="*70)
    print("✅ TERMINÉ !")
    print("="*70)
    print("\n💡 Utilisez maintenant : python test_3sensors.py")
    print("   pour tester avec vos propres valeurs !\n")

if __name__ == "__main__":
    main()
