"""
Modèle SVC Amélioré - Maternal Health Risk
Amélioration avec Feature Engineering et SMOTE
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Chemins
RAW_DATA_PATH = Path(__file__).parent / "data" / "raw"
MODEL_OUTPUT_PATH = Path(__file__).parent.parent / "03_Production_App" / "models"

def load_data():
    """Charge le dataset Maternal Health Risk"""
    filepath = RAW_DATA_PATH / "Maternal Health Risk Data Set.csv"
    
    print(f"📂 Chargement : {filepath.name}")
    df = pd.read_csv(filepath).dropna().drop_duplicates()
    
    print(f"✓ {len(df)} échantillons")
    print(f"\n📊 Distribution :")
    print(df['RiskLevel'].value_counts())
    
    return df

def engineer_features(df):
    """Crée des features avancées"""
    print("\n🔧 Feature Engineering...")
    
    df = df.copy()
    
    # Features de base
    features = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
    
    # Features dérivées
    df['MAP'] = (df['SystolicBP'] + 2 * df['DiastolicBP']) / 3
    df['PulsePressure'] = df['SystolicBP'] - df['DiastolicBP']
    df['HighBP'] = ((df['SystolicBP'] >= 140) | (df['DiastolicBP'] >= 90)).astype(int)
    df['HighBS'] = (df['BS'] >= 10).astype(int)
    df['Fever'] = (df['BodyTemp'] > 99).astype(int)
    df['Tachycardia'] = (df['HeartRate'] > 100).astype(int)
    df['Bradycardia'] = (df['HeartRate'] < 60).astype(int)
    df['AgeRisk'] = ((df['Age'] < 20) | (df['Age'] > 35)).astype(int)
    df['BP_BS_Interaction'] = df['SystolicBP'] * df['BS']
    df['Age_BP_Interaction'] = df['Age'] * df['SystolicBP']
    df['SystolicDiastolic_Ratio'] = df['SystolicBP'] / (df['DiastolicBP'] + 1)
    df['RiskScore'] = ((df['SystolicBP'] - 120) / 20 + (df['DiastolicBP'] - 80) / 10 + 
                       (df['BS'] - 7) * 2 + (df['BodyTemp'] - 98) * 5 + abs(df['HeartRate'] - 80) / 10)
    
    new_features = ['MAP', 'PulsePressure', 'HighBP', 'HighBS', 'Fever', 
                   'Tachycardia', 'Bradycardia', 'AgeRisk', 
                   'BP_BS_Interaction', 'Age_BP_Interaction',
                   'SystolicDiastolic_Ratio', 'RiskScore']
    
    all_features = features + new_features
    
    print(f"✓ {len(all_features)} features totales")
    
    return df[all_features], df['RiskLevel'], all_features

def train_model(X_train, y_train):
    """Entraîne le modèle SVC avec SMOTE"""
    print("\n🚀 Entraînement SVC + SMOTE...")
    print("   (3-5 minutes)\n")
    
    # Pipeline
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42, k_neighbors=3)),
        ('svc', SVC(probability=True, random_state=42))
    ])
    
    # Grille de paramètres
    param_grid = {
        'svc__C': [1, 10, 50, 100],
        'svc__gamma': ['scale', 0.01, 0.1],
        'svc__kernel': ['rbf', 'poly']
    }
    
    # GridSearch
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    
    print(f"\n✓ Meilleurs paramètres :")
    for k, v in grid.best_params_.items():
        print(f"   {k:20s} : {v}")
    print(f"\n✓ Score F1 (CV) : {grid.best_score_:.4f}")
    
    return grid.best_estimator_

def evaluate(model, X_train, X_test, y_train, y_test):
    """Évalue le modèle"""
    print("\n" + "="*70)
    print("📊 ÉVALUATION")
    print("="*70)
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n📈 Test Accuracy : {acc:.2%}")
    print(f"📈 Test F1-Score : {f1:.4f}")
    
    print(f"\n📋 Rapport :")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred, labels=['low risk', 'mid risk', 'high risk'])
    
    # Visualisation
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=['Low', 'Mid', 'High'],
                yticklabels=['Low', 'Mid', 'High'])
    plt.title('SVC Amélioré - Maternal Health', fontsize=16, fontweight='bold')
    plt.ylabel('Vraie Classe')
    plt.xlabel('Prédite')
    plt.tight_layout()
    
    cm_path = Path(__file__).parent / "confusion_matrix_improved.png"
    plt.savefig(cm_path, dpi=300)
    print(f"\n✓ Matrice : {cm_path.name}")
    plt.close()
    
    return acc, f1

def save_model(model, features, acc, f1):
    """Sauvegarde le modèle"""
    MODEL_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    model_path = MODEL_OUTPUT_PATH / "improved_svc_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    meta = {'features': features, 'accuracy': acc, 'f1': f1, 'classes': list(model.classes_)}
    meta_path = MODEL_OUTPUT_PATH / "model_metadata.pkl"
    with open(meta_path, 'wb') as f:
        pickle.dump(meta, f)
    
    print(f"\n💾 Sauvegardé :")
    print(f"   {model_path.name}")
    print(f"   {meta_path.name}")
    print(f"\n📊 Performance : Accuracy={acc:.2%}, F1={f1:.4f}")

def main():
    print("\n" + "="*70)
    print("  🚀 SVC AMÉLIORÉ - MATERNAL HEALTH RISK")
    print("="*70 + "\n")
    
    # Charger
    df = load_data()
    
    # Features
    X, y, features = engineer_features(df)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Entraîner
    model = train_model(X_train, y_train)
    
    # Évaluer
    acc, f1 = evaluate(model, X_train, X_test, y_train, y_test)
    
    # Sauvegarder
    save_model(model, features, acc, f1)
    
    print("\n" + "="*70)
    print("✅ TERMINÉ !")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
