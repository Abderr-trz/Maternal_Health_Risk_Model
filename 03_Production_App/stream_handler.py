"""
Module de gestion de la communication série avec l'ESP32
Gère la connexion, la lecture et le parsing des données
"""

import serial
import time

class SerialStreamHandler:
    """Gestionnaire de flux série pour l'ESP32"""
    
    def __init__(self, port, baudrate):
        self.port = port
        self.baudrate = baudrate
        self.serial_connection = None
        self.is_connected = False
    
    def connect(self):
        """Établit la connexion série"""
        try:
            self.serial_connection = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1
            )
            
            # Attendre que la connexion soit stable
            time.sleep(2)
            
            # Vider le buffer
            self.serial_connection.reset_input_buffer()
            
            self.is_connected = True
            return True
        
        except serial.SerialException as e:
            print(f"Erreur de connexion série : {e}")
            self.is_connected = False
            return False
    
    def disconnect(self):
        """Ferme la connexion série"""
        if self.serial_connection and self.is_connected:
            self.serial_connection.close()
            self.is_connected = False
            print("Connexion série fermée")
    
    def read_data(self):
        """Lit une ligne de données depuis le port série"""
        if not self.is_connected:
            print("⚠️  Pas de connexion série active")
            return None
        
        try:
            if self.serial_connection.in_waiting > 0:
                # Lire une ligne
                line = self.serial_connection.readline().decode('utf-8').strip()
                
                # Parser les données (format CSV : timestamp,valeur)
                if line and ',' in line:
                    parts = line.split(',')
                    
                    try:
                        # Convertir en nombres
                        timestamp = int(parts[0])
                        value = float(parts[1])
                        
                        return [timestamp, value]
                    
                    except (ValueError, IndexError):
                        # Données mal formatées
                        return None
            
            return None
        
        except serial.SerialException as e:
            print(f"Erreur de lecture série : {e}")
            self.is_connected = False
            return None
    
    def write_data(self, data):
        """Envoie des données vers l'ESP32"""
        if not self.is_connected:
            print("⚠️  Pas de connexion série active")
            return False
        
        try:
            self.serial_connection.write(data.encode('utf-8'))
            return True
        
        except serial.SerialException as e:
            print(f"Erreur d'écriture série : {e}")
            return False
