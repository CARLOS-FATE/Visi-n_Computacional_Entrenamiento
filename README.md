# 🦺 Monitoreo de seguridad en obras con visión por computador

Modelo **YOLOv8** entrenado para detectar si los trabajadores de una obra usan su **equipo de protección personal (EPP)**: casco, chaleco, zapatos de seguridad y guantes. Procesa video, sigue a cada trabajador y genera un reporte en Excel con quién cumple y quién no.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Roboflow](https://img.shields.io/badge/Dataset-Roboflow-6706CE)

---

## 📸 Resultado

| Predicciones del modelo (validación) | Prueba sobre una imagen nueva |
| :---: | :---: |
| ![Predicciones sobre el set de validación](contruction_Monitoring/runs/detect/train8/val_batch0_pred.jpg) | ![Detección de casco en una imagen de prueba](contruction_Monitoring/runs/detect/predict/image0.jpg) |

---

## 💡 El problema y la solución

Revisar a mano que cada trabajador lleve casco, chaleco y zapatos de seguridad es lento y se presta a omisiones, y un descuido puede terminar en un accidente grave.

Este proyecto automatiza esa revisión: una cámara graba la obra, el modelo detecta a cada **trabajador** y sus implementos, un *tracker* le asigna un ID para seguirlo entre fotogramas, y el sistema valida si usa los 3 EPP obligatorios (casco, chaleco y zapatos). Al final genera un **reporte en Excel**.

```
Video de la obra ─▶ YOLOv8 (detección) ─▶ Tracker (ID por trabajador) ─▶ Validación de EPP ─▶ Reporte Excel + video anotado
```

---

## 🧠 Modelo y dataset

| | |
| --- | --- |
| **Modelo** | YOLOv8 (Ultralytics), 50 épocas |
| **Dataset** | [obreros_seguridads v3](https://universe.roboflow.com/ia-vision-hgnne/obreros_seguridads/dataset/3) (Roboflow), 144 imágenes, licencia CC BY 4.0 |
| **Clases (5)** | `trabajador`, `casco`, `chaleco`, `zapatos_de_seguridad`, `guantes` |

### Métricas (validación, última época)

| Precisión | Recall | mAP@50 | mAP@50-95 |
| :---: | :---: | :---: | :---: |
| **0.89** | **0.62** | **0.62** | **0.47** |

| Curvas de entrenamiento | Matriz de confusión |
| :---: | :---: |
| ![Resultados del entrenamiento](contruction_Monitoring/runs/detect/train8/results.png) | ![Matriz de confusión](contruction_Monitoring/runs/detect/train8/confusion_matrix_normalized.png) |

> La precisión alta indica que, cuando el modelo detecta un implemento, casi siempre acierta. El recall más bajo muestra que aún se le escapan algunos objetos: el siguiente paso es ampliar el dataset (144 imágenes es poco) y entrenar más épocas.

---

## 📂 Estructura

```text
contruction_Monitoring/
├── train_model.py        # Entrenamiento del modelo YOLOv8
├── test_model.py         # Prueba del modelo sobre una imagen
├── monitor.py            # Procesa un video: detección + validación de EPP + reporte
├── detection.py          # Detección y anotación por fotograma
├── tracker.py            # Seguimiento de trabajadores entre fotogramas
├── report_generator.py   # Reporte en Excel
├── extract_frames.py     # Extrae fotogramas de un video para etiquetar
├── config.yaml           # Rutas del modelo, umbrales y salidas
├── data.yaml             # Rutas del dataset y clases
└── runs/detect/train8/   # Pesos (best.pt), métricas y gráficos del entrenamiento
```

---

## 🚀 Cómo usarlo

```bash
git clone https://github.com/CARLOS-FATE/Visi-n_Computacional_Entrenamiento.git
cd Visi-n_Computacional_Entrenamiento/contruction_Monitoring
pip install ultralytics opencv-python norfair pyyaml pandas openpyxl
```

1. **Ajusta las rutas** en `data.yaml` y `config.yaml` (por defecto apuntan a `D:/YOLO/...`).
2. **Probar el modelo** con una imagen: `python test_model.py`
3. **Analizar un video** y generar el reporte: `python monitor.py`
4. **Reentrenar** con tu propio dataset: `python train_model.py`

Los pesos entrenados están en `runs/detect/train8/weights/best.pt`.

---

## 👤 Autor

**Carlos Ramirez** — Full Stack Developer

[Portafolio](https://carlos-ramirez.vercel.app) · [LinkedIn](https://www.linkedin.com/in/carlos-ramirez-otiniano/) · [GitHub](https://github.com/CARLOS-FATE)
