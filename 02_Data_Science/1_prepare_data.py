"""
Script de préparation et nettoyage des données
Transforme les données brutes en données prêtes pour l'entraînement
"""

import pandas as pd
import numpy as np
from pathlib import Path
import os

# Chemins des fichiers
RAW_DATA_PATH = Path(__file__).parent / "data" / "raw"
PROCESSED_DATA_PATH = Path(__file__).parent / "data" / "processed"

def load_raw_data(filename):
    """Charge les données brutes depuis le dossier raw/"""
    filepath = RAW_DATA_PATH / filename
    print(f"Chargement des données depuis {filepath}...")
    return pd.read_csv(filepath)

def clean_data(df):
    """Nettoie les données : supprime les valeurs manquantes, outliers, etc."""
    print("Nettoyage des données...")
    
    # Suppression des lignes avec valeurs manquantes
    df_cleaned = df.dropna()
    
    # Suppression des doublons
    df_cleaned = df_cleaned.drop_duplicates()
    
    print(f"Données avant nettoyage : {len(df)} lignes")
    print(f"Données après nettoyage : {len(df_cleaned)} lignes")
    
    return df_cleaned

def feature_engineering(df):
    """Crée de nouvelles features si nécessaire"""
    print("Création de nouvelles features...")
    # Ajouter vos transformations ici
    return df

def save_processed_data(df, filename):
    """Sauvegarde les données nettoyées"""
    # Créer le dossier si nécessaire
    PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
    
    filepath = PROCESSED_DATA_PATH / filename
    df.to_csv(filepath, index=False)
    print(f"Données sauvegardées dans {filepath}")

def main():
    """Fonction principale"""
    # Charger les données brutes - Maternal Health Risk Data Set
    df = load_raw_data("Maternal Health Risk Data Set.csv")
    
    # Afficher les informations sur le dataset
    print(f"\nColonnes : {list(df.columns)}")
    print(f"\nDistribution des classes :")
    print(df['RiskLevel'].value_counts())
    
    # Nettoyer les données
    df_cleaned = clean_data(df)
    
    # Feature engineering
    df_processed = feature_engineering(df_cleaned)
    
    # Sauvegarder
    save_processed_data(df_processed, "processed_data.csv")
    
    print("\n✓ Préparation des données terminée !")

if __name__ == "__main__":
    main()
