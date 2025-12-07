/*
 * SmartHealth Monitor - ESP32 Firmware
 * 
 * Ce code collecte les données des capteurs de santé et les envoie
 * via le port série vers l'application Python
 */

// Configuration des pins
#define SENSOR_PIN A0  // Pin analogique pour le capteur

// Variables globales
unsigned long lastSendTime = 0;
const unsigned long SEND_INTERVAL = 1000;  // Envoyer les données toutes les 1 seconde

void setup() {
  // Initialisation de la communication série
  Serial.begin(115200);
  
  // Configuration des pins
  pinMode(SENSOR_PIN, INPUT);
  
  // Message de démarrage
  Serial.println("SmartHealth Monitor - Démarré");
}

void loop() {
  unsigned long currentTime = millis();
  
  // Envoyer les données à intervalle régulier
  if (currentTime - lastSendTime >= SEND_INTERVAL) {
    lastSendTime = currentTime;
    
    // Lecture des données du capteur
    int sensorValue = analogRead(SENSOR_PIN);
    
    // Conversion en valeur significative (à adapter selon votre capteur)
    float healthMetric = (sensorValue / 4095.0) * 100.0;
    
    // Envoi des données au format CSV
    Serial.print(currentTime);
    Serial.print(",");
    Serial.println(healthMetric, 2);
  }
}
