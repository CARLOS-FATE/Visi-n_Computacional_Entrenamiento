# monitor.py
import os
import cv2
import yaml
import datetime
from pathlib import Path

from detection import process_frame, model
from epp_validator import validar_epp
from report_generator import generate_report

# ==================== CONFIGURACIÓN ====================
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

VIDEO_PATH = config['system']['video_path']
OUTPUT_PATH = config['system']['output_path']
LOG_PATH = config['system']['log_path']

Path(OUTPUT_PATH).mkdir(parents=True, exist_ok=True)
Path(LOG_PATH).mkdir(parents=True, exist_ok=True)

# ==================== VALIDACIÓN EPP ====================
# `process_frame` devuelve números de clase y un ID de tracking distinto para
# cada caja (casco, chaleco, persona...). La validación convierte el número a
# nombre y asigna cada EPP al trabajador cuya caja lo contiene.
CLASS_NAMES = model.names

# ==================== PROCESAMIENTO ====================
detections_log = []

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ Error al abrir el video en {VIDEO_PATH}")
    exit()

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        processed_frame, detecciones = process_frame(frame)
    except Exception as e:
        print(f"⚠️ Error en frame {frame_count}: {e}")
        frame_count += 1
        continue

    cumplimiento = validar_epp(detecciones, names=CLASS_NAMES)
    timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

    # Una fila por trabajador y cuadro: (ID, Objeto, Tiempo ms, Estado EPP)
    for worker_id, info in cumplimiento.items():
        estado = info['estado']
        detections_log.append((worker_id, 'trabajador', timestamp_ms, estado))

        # Mostrar estado visualmente bajo la caja del trabajador
        x1, y1, x2, y2 = map(int, info['box'])
        texto = estado if not info['faltantes'] else f"{estado}: falta {', '.join(info['faltantes'])}"
        color = (0, 255, 0) if estado == 'Cumple' else (0, 0, 255)
        cv2.putText(processed_frame, texto, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow("Monitoreo - Validación EPP", processed_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# ==================== REPORTE FINAL ====================
if detections_log:
    try:
        reporte = generate_report(detections_log, OUTPUT_PATH)
        print(f"✅ Reporte EPP generado en: {reporte}")
    except Exception as e:
        print(f"❌ Error generando reporte: {e}")
else:
    print("⚠️ No se detectó ningún trabajador: no hay datos para el reporte de EPP.")
