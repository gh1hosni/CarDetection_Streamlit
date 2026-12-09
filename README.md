# Car Detection & Classification

Détection de voitures avec YOLOv8n, classification de la marque et du modèle (20 classes CompCars),
application Streamlit avec webcam en temps réel et publication des résultats sur un broker MQTT (EMQX).

## Contenu
- `first step/` : notebook Colab d'entraînement (YOLOv8n + ResNet50) et premier test MQTT
- `models/` : détecteur YOLO et classifieur final (ConvNeXt-Tiny, fichier suivi avec Git LFS)
- `app_realtime.py` : application Streamlit
- `Rapport_CarDetection.pdf` : rapport du projet

## Lancer l'application
```
pip install streamlit streamlit-webrtc ultralytics torch torchvision paho-mqtt av pandas pillow
streamlit run app_realtime.py
```
L'identifiant et le mot de passe MQTT se saisissent dans la barre latérale ; ils ne sont pas dans le code.
