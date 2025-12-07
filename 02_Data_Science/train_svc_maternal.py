"""
Entraînement avec SVC (Support Vector Classifier)
Dataset : Maternal Health Risk Data Set
Features : Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate
Cible : RiskLevel (low risk, mid risk, high risk)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Chemins
RAW_DATA_PATH = Path(__file__).parent / "data" / "raw"
PROCESSED_DATA_PATH = Path(__file__).parent / "data" / "processed"
MODEL_OUTPUT_PATH = Path(__file__).parent.parent / "03_Production_App" / "models"

def load_and_prepare_data():
    """Charge et prépare le dataset Maternal Health Risk"""
    filepath = RAW_DATA_PATH / "Maternal Health Risk Data Set.csv"
    
    print(f"Chargement des données depuis {filepath}...")
    df = pd.read_csv(filepath)
    
    print(f"✓ {len(df)} échantillons chargés")
    print(f"\nColonnes : {list(df.columns)}")
    
    # Nettoyer les données
    print("\nNettoyage des données...")
    initial_count = len(df)
    df = df.dropna()
    df = df.drop_duplicates()
    
    print(f"  Avant : {initial_count} lignes")
    print(f"  Après : {len(df)} lignes")
    
    # Afficher la distribution des classes
    print(f"\n📊 Distribution des classes :")
    print(df['RiskLevel'].value_counts())
    
    return df

def prepare_features(df):
    """Sépare les features et la cible"""
    feature_columns = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
    target_column = 'RiskLevel'
    
    X = df[feature_columns]
    y = df[target_column]
    
    print(f"\n📈 Features : {X.shape}")
    print(f"📈 Cible : {y.shape}")
    print(f"📈 Classes : {y.unique()}")
    
    return X, y, feature_columns

def scale_features(X_train, X_test):
    """Normalise les features (important pour SVC)"""
    print("\nNormalisation des features...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Features normalisées")
    
    return X_train_scaled, X_test_scaled, scaler

def train_svc_model(X_train, y_train, optimize=True):
    """Entraîne le modèle SVC"""
    print("\n" + "="*70)
    print("ENTRAÎNEMENT DU MODÈLE SVC")
    print("="*70 + "\n")
    
    if optimize:
        print("🔍 Recherche des meilleurs hyperparamètres (GridSearch)...")
        print("   Cela peut prendre quelques minutes...\n")
        
        # Grille de paramètres à tester
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'poly', 'sigmoid']
        }
        
        # GridSearch avec validation croisée
        svc = SVC(random_state=42, probability=True)
        grid_search = GridSearchCV(
            svc, 
            param_grid, 
            cv=5, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\n✓ Meilleurs paramètres trouvés :")
        for param, value in grid_search.best_params_.items():
            print(f"   {param:10s} : {value}")
        
        print(f"\n✓ Meilleur score (CV) : {grid_search.best_score_:.2%}")
        
        model = grid_search.best_estimator_
    
    else:
        print("Entraînement avec paramètres par défaut...")
        
        # SVC avec paramètres optimisés manuellement
        model = SVC(
            C=10,
            gamma='scale',
            kernel='rbf',
            random_state=42,
            probability=True  # Pour avoir les probabilités
        )
        
        model.fit(X_train, y_train)
        print("✓ Modèle entraîné !")
    
    return model

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Évalue les performances du modèle"""
    print("\n" + "="*70)
    print("ÉVALUATION DU MODÈLE")
    print("="*70 + "\n")
    
    # Prédictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Accuracy
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    print(f"📊 Accuracy sur le set d'entraînement : {train_acc:.2%}")
    print(f"📊 Accuracy sur le set de test : {test_acc:.2%}")
    
    # Validation croisée
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"📊 Validation croisée (5-fold) : {cv_scores.mean():.2%} (±{cv_scores.std():.2%})")
    
    # Rapport détaillé
    print("\n📋 Rapport de classification (Test Set) :")
    print("-"*70)
    print(classification_report(y_test, y_test_pred))
    
    # Matrice de confusion
    cm = confusion_matrix(y_test, y_test_pred, labels=['low risk', 'mid risk', 'high risk'])
    
    print("📊 Matrice de confusion :")
    print("        Prédit:")
    print("              low risk  mid risk  high risk")
    print(f"Réel:")
    for i, label in enumerate(['low risk', 'mid risk', 'high risk']):
        print(f"  {label:10s}  {cm[i][0]:6d}    {cm[i][1]:6d}    {cm[i][2]:6d}")
    
    return y_test_pred, cm

def plot_confusion_matrix(cm, output_path):
    """Affiche et sauvegarde la matrice de confusion"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low Risk', 'Mid Risk', 'High Risk'],
                yticklabels=['Low Risk', 'Mid Risk', 'High Risk'])
    plt.title('Matrice de Confusion - SVC Maternal Health Risk', fontsize=16, fontweight='bold')
    plt.ylabel('Vraie Classe', fontsize=12)
    plt.xlabel('Classe Prédite', fontsize=12)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Matrice de confusion sauvegardée : {output_path}")
    plt.close()

def test_predictions(model, scaler, feature_names):
    """Teste le modèle avec des cas réels"""
    print("\n" + "="*70)
    print("TEST DE PRÉDICTIONS")
    print("="*70 + "\n")
    
    test_cases = [
        {
            'name': '✅ Grossesse normale',
            'data': [28, 110, 70, 7.0, 98, 75],  # Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate
            'expected': 'low risk'
        },
        {
            'name': '⚠️  Risque moyen - Hypertension légère',
            'data': [32, 130, 85, 7.5, 98, 80],
            'expected': 'mid risk'
        },
        {
            'name': '🚨 Risque élevé - Hypertension sévère',
            'data': [40, 160, 100, 15, 98, 90],
            'expected': 'high risk'
        },
        {
            'name': '🚨 Risque élevé - Diabète gestationnel',
            'data': [35, 140, 90, 18, 98, 85],
            'expected': 'high risk'
        },
    ]
    
    for case in test_cases:
        X_test = pd.DataFrame([case['data']], columns=feature_names)
        X_test_scaled = scaler.transform(X_test)
        
        prediction = model.predict(X_test_scaled)[0]
        probabilities = model.predict_proba(X_test_scaled)[0]
        
        print(f"{case['name']}")
        print(f"  Données : Age={case['data'][0]}, BP={case['data'][1]}/{case['data'][2]}, "
              f"BS={case['data'][3]}, Temp={case['data'][4]}°F, HR={case['data'][5]}")
        print(f"  Attendu  : {case['expected']}")
        print(f"  🔮 Prédit : {prediction}")
        print(f"  Confiance :")
        
        for cls, prob in zip(model.classes_, probabilities):
            bar = "█" * int(prob * 30)
            print(f"    {cls:12s} : {bar} {prob:.1%}")
        
        if prediction == case['expected']:
            print(f"  ✅ CORRECT\n")
        else:
            print(f"  ❌ INCORRECT\n")

def save_model_and_scaler(model, scaler, model_filename="svc_maternal_model.pkl", scaler_filename="scaler.pkl"):
    """Sauvegarde le modèle et le scaler"""
    MODEL_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    # Sauvegarder le modèle
    model_path = MODEL_OUTPUT_PATH / model_filename
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Modèle sauvegardé : {model_path}")
    
    # Sauvegarder le scaler
    scaler_path = MODEL_OUTPUT_PATH / scaler_filename
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"✓ Scaler sauvegardé : {scaler_path}")

def main():
    """Fonction principale"""
    print("\n" + "="*70)
    print("  ENTRAÎNEMENT SVC - MATERNAL HEALTH RISK")
    print("="*70 + "\n")
    
    # Charger les données
    df = load_and_prepare_data()
    
    # Préparer les features
    X, y, feature_names = prepare_features(df)
    
    # Diviser en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Répartition des données :")
    print(f"  Entraînement : {len(X_train)} échantillons")
    print(f"  Test : {len(X_test)} échantillons")
    
    # Normaliser les features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Entraîner le modèle SVC
    # optimize=True pour GridSearch (plus lent mais meilleur)
    # optimize=False pour entraînement rapide
    model = train_svc_model(X_train_scaled, y_train, optimize=True)
    
    # Évaluer
    y_pred, cm = evaluate_model(model, X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Matrice de confusion
    cm_path = Path(__file__).parent / "confusion_matrix_svc.png"
    plot_confusion_matrix(cm, cm_path)
    
    # Tester des prédictions
    test_predictions(model, scaler, feature_names)
    
    # Sauvegarder
    save_model_and_scaler(model, scaler)
    
    print("\n" + "="*70)
    print("✓ ENTRAÎNEMENT TERMINÉ !")
    print("="*70 + "\n")
    
    print("📝 Le modèle SVC est maintenant prêt à être utilisé !")
    print("   Fichiers créés :")
    print("   - svc_maternal_model.pkl (modèle)")
    print("   - scaler.pkl (normalisation)")

if __name__ == "__main__":
    main()
