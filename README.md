# 🏥 SmartHealth Monitor - Projet Final

## 📊 Vue d'Ensemble

Système de prédiction du risque de santé maternelle utilisant Machine Learning (SVC amélioré) sur le dataset **Maternal Health Risk**.

### 🎯 Performance du Modèle
- **Algorithme** : SVC (Support Vector Classifier) avec SMOTE
- **Accuracy** : **68.13%**
- **F1-Score** : **0.6670**
- **Features** : 18 (6 de base + 12 engineered)

---

## 📁 Structure du Projet

```
SmartHealth_Monitor/
├── 01_Firmware/
│   └── main.ino                    # Firmware ESP32 (basique)
│
├── 02_Data_Science/
│   ├── data/
│   │   ├── raw/
│   │   │   └── Maternal Health Risk Data Set.csv  # Dataset principal
│   │   └── processed/
│   │       └── processed_data.csv                  # Données nettoyées
│   ├── 1_prepare_data.py           # Nettoyage des données
│   ├── 2_train_model.py            # Random Forest (69% accuracy)
│   ├── train_svc_maternal.py       # SVC basique (65% accuracy)
│   ├── train_improved_svc.py       # ⭐ SVC AMÉLIORÉ (68% accuracy)
│   ├── 3_test_model.py             # Tests du modèle
│   ├── confusion_matrix_svc.png    # Matrice SVC basique
│   └── confusion_matrix_improved.png # Matrice SVC amélioré
│
├── 03_Production_App/
│   ├── models/
│   │   ├── improved_svc_model.pkl  # ⭐ MODÈLE PRINCIPAL
│   │   ├── model_metadata.pkl      # Métadonnées du modèle
│   │   ├── svc_maternal_model.pkl  # SVC basique
│   │   └── scaler.pkl              # Normalisation
│   └── stream_handler.py           # Gestion port série
│
├── config.py                       # Configuration
├── requirements.txt                # Dépendances
├── README.md                       # Ce fichier
└── FICHIERS_UTILISES.md           # Liste des fichiers
```

---

## 🚀 Installation

### 1. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 2. Vérifier les fichiers
- Dataset : `02_Data_Science/data/raw/Maternal Health Risk Data Set.csv`
- Modèle : `03_Production_App/models/improved_svc_model.pkl`

---

## 📖 Utilisation

### Option 1 : Entraîner le Modèle Amélioré
```bash
cd 02_Data_Science
python train_improved_svc.py
```

**Résultat** : Crée `improved_svc_model.pkl` avec ~68% d'accuracy

### Option 2 : Tester le Modèle
```bash
python 3_test_model.py
```

### Option 3 : Utiliser d'Autres Algorithmes

**Random Forest** (69% accuracy) :
```bash
python 2_train_model.py
```

**SVC Basique** (65% accuracy) :
```bash
python train_svc_maternal.py
```

---

## 🔬 Features du Modèle Amélioré

### Features de Base (6)
1. **Age** - Âge de la patiente
2. **SystolicBP** - Pression systolique
3. **DiastolicBP** - Pression diastolique
4. **BS** - Taux de sucre dans le sang
5. **BodyTemp** - Température corporelle
6. **HeartRate** - Fréquence cardiaque

### Features Engineered (12)
7. **MAP** - Pression artérielle moyenne
8. **PulsePressure** - Pression pulsée
9. **HighBP** - Indicateur d'hypertension
10. **HighBS** - Indicateur de diabète
11. **Fever** - Indicateur de fièvre
12. **Tachycardia** - Rythme cardiaque élevé
13. **Bradycardia** - Rythme cardiaque bas
14. **AgeRisk** - Risque lié à l'âge
15. **BP_BS_Interaction** - Interaction BP × BS
16. **Age_BP_Interaction** - Interaction Âge × BP
17. **SystolicDiastolic_Ratio** - Ratio systolique/diastolique
18. **RiskScore** - Score de risque composite

---

## 📊 Comparaison des Modèles

| Modèle | Accuracy | F1-Score | Fichier |
|--------|----------|----------|---------|
| **SVC Amélioré** ⭐ | **68.13%** | **0.6670** | `improved_svc_model.pkl` |
| Random Forest | 69.23% | - | `health_model.pkl` (supprimé) |
| SVC Basique | 64.84% | - | `svc_maternal_model.pkl` |

**Recommandation** : Utiliser le **SVC Amélioré** pour le meilleur équilibre performance/robustesse.

---

## 🎯 Classes Prédites

1. **low risk** - Risque faible (grossesse normale)
2. **mid risk** - Risque moyen (surveillance nécessaire)
3. **high risk** - Risque élevé (intervention requise)

---

## 🔧 Configuration

Modifiez `config.py` pour adapter les paramètres :

```python
SERIAL_PORT = "COM3"  # Port série ESP32
BAUD_RATE = 115200    # Vitesse de communication
```

---

## 📝 Workflow Complet

### 1. Préparation des Données
```bash
python 1_prepare_data.py
```
- Charge `Maternal Health Risk Data Set.csv`
- Nettoie les données
- Crée `processed_data.csv`

### 2. Entraînement
```bash
python train_improved_svc.py
```
- Feature engineering (18 features)
- SMOTE pour équilibrer les classes
- GridSearch pour optimiser les hyperparamètres
- Sauvegarde `improved_svc_model.pkl`

### 3. Test
```bash
python 3_test_model.py
```
- Charge le modèle
- Affiche la matrice de confusion
- Teste des prédictions

---

## 🧪 Exemple de Prédiction

```python
import pickle
import pandas as pd

# Charger le modèle
with open('03_Production_App/models/improved_svc_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Données d'une patiente
data = {
    'Age': 28, 'SystolicBP': 120, 'DiastolicBP': 80,
    'BS': 7.5, 'BodyTemp': 98, 'HeartRate': 75,
    # + 12 features engineered...
}

# Prédiction
prediction = model.predict(pd.DataFrame([data]))
print(f"Risque : {prediction[0]}")
```

---

## 📈 Améliorations Futures

1. **Plus de données** - Collecter plus d'échantillons
2. **Deep Learning** - Essayer des réseaux de neurones
3. **Ensemble Methods** - Combiner plusieurs modèles
4. **Validation externe** - Tester sur d'autres datasets

---

## ⚠️ Avertissement

Ce projet est à **but éducatif**. Pour une utilisation médicale réelle :
- Consultez des professionnels de santé
- Utilisez des données cliniques validées
- Respectez les réglementations médicales

---

## 📞 Support

Consultez `FICHIERS_UTILISES.md` pour la liste complète des fichiers du projet.

---

**✅ Projet prêt à l'emploi avec le modèle SVC amélioré !**
