"""
Fichier de configuration centralisé pour SmartHealth Monitor
Modifiez les paramètres ici selon votre configuration
"""

# ========================================
# Configuration du Port Série
# ========================================

# Port série de l'ESP32 (à adapter selon votre système)
# Windows : "COM3", "COM4", etc.
# Linux/Mac : "/dev/ttyUSB0", "/dev/ttyACM0", etc.
SERIAL_PORT = "COM3"

# Vitesse de communication (doit correspondre au firmware)
BAUD_RATE = 115200

# ========================================
# Configuration du Modèle
# ========================================

# Nom du fichier du modèle
MODEL_FILENAME = "health_model.pkl"

# ========================================
# Configuration des Données
# ========================================

# Intervalle d'échantillonnage (en ms)
SAMPLING_INTERVAL = 1000

# Nombre de features attendues
NUM_FEATURES = 2  # timestamp, valeur

# ========================================
# Configuration de l'Application
# ========================================

# Activer le mode debug
DEBUG_MODE = True

# Afficher les données brutes
SHOW_RAW_DATA = True
