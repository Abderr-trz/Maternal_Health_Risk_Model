"""
Script d'entraînement du modèle de Machine Learning
Entraîne le modèle sur les données préparées et le sauvegarde
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Chemins
PROCESSED_DATA_PATH = Path(__file__).parent / "data" / "processed"
MODEL_OUTPUT_PATH = Path(__file__).parent.parent / "03_Production_App" / "models"

def load_processed_data(filename="processed_data.csv"):
    """Charge les données nettoyées"""
    filepath = PROCESSED_DATA_PATH / filename
    print(f"Chargement des données depuis {filepath}...")
    return pd.read_csv(filepath)

def prepare_features(df):
    """Sépare les features (X) et la cible (y)"""
    # Pour le Maternal Health Risk dataset
    # Features : Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate
    # Cible : RiskLevel
    
    feature_columns = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
    target_column = 'RiskLevel'
    
    X = df[feature_columns]
    y = df[target_column]
    
    print(f"Features : {X.shape}")
    print(f"Cible : {y.shape}")
    print(f"Classes : {y.unique()}")
    
    return X, y

def train_model(X_train, y_train):
    """Entraîne le modèle"""
    print("Entraînement du modèle...")
    
    # Vous pouvez changer le modèle selon vos besoins
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    print("✓ Modèle entraîné !")
    
    return model

def evaluate_model(model, X_test, y_test):
    """Évalue les performances du modèle"""
    print("\nÉvaluation du modèle...")
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy : {accuracy:.2%}")
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))
    
    return accuracy

def save_model(model, filename="health_model.pkl"):
    """Sauvegarde le modèle entraîné"""
    # Créer le dossier si nécessaire
    MODEL_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    
    filepath = MODEL_OUTPUT_PATH / filename
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\n✓ Modèle sauvegardé dans {filepath}")

def main():
    """Fonction principale"""
    # Charger les données
    df = load_processed_data()
    
    # Préparer les features
    X, y = prepare_features(df)
    
    # Diviser en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTaille du set d'entraînement : {len(X_train)}")
    print(f"Taille du set de test : {len(X_test)}")
    
    # Entraîner le modèle
    model = train_model(X_train, y_train)
    
    # Évaluer
    evaluate_model(model, X_test, y_test)
    
    # Sauvegarder
    save_model(model)
    
    print("\n✓ Entraînement terminé !")

if __name__ == "__main__":
    main()
