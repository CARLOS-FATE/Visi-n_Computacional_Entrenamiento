# Visión Computacional: monitoreo de EPP en obra

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Roboflow](https://img.shields.io/badge/Dataset-Roboflow-6706CE)

Proyecto de aprendizaje: un detector YOLO (Ultralytics, YOLOv8n) entrenado con un dataset
pequeño para reconocer equipos de protección personal (EPP), y un script que intenta
comprobar en un video si cada trabajador lleva casco, chaleco y zapatos de seguridad.

> **Estado:** prototipo. El detector reconoce sobre todo **cascos**. La validación por
> trabajador está implementada y probada con datos sintéticos, pero con el modelo
> actual no da resultados en video, porque el modelo no detecta la clase `trabajador`
> (ver [Limitaciones](#limitaciones)).

## Ejemplos

| Predicciones de `train8` (imágenes de validación, varias repetidas del entrenamiento) | Detección de casco en una imagen de prueba |
| :---: | :---: |
| ![Predicciones de train8](contruction_Monitoring/runs/detect/train8/val_batch0_pred.jpg) | ![Detección de casco en una imagen de prueba](contruction_Monitoring/runs/detect/predict/image0.jpg) |

## Qué hace el código

Todo está en `contruction_Monitoring/`:

| Archivo | Función |
|---|---|
| `yolo_model.py` | Carga los pesos (`runs/detect/train8/weights/best.pt`) y devuelve cajas `[x1, y1, x2, y2, conf, clase]`. |
| `tracker.py` | Seguimiento entre cuadros con [norfair](https://github.com/tryolabs/norfair). Asigna un ID **por caja**: casco, chaleco y persona reciben IDs distintos. |
| `detection.py` | `process_frame(frame)`: detección, tracking y dibujo. Devuelve `(x1, y1, x2, y2, id, class_id)`. |
| `epp_validator.py` | Convierte el número de clase en nombre y asigna cada EPP al trabajador cuya caja contiene el centro del EPP (con un 10 % de margen; si hay varios candidatos, gana el de mayor solape). Devuelve, por trabajador, `Cumple` o `No Cumple` y qué EPP le falta. |
| `monitor.py` | Recorre el video de `config.yaml`, valida el EPP en cada cuadro, lo muestra en pantalla y genera el reporte. |
| `report_generator.py` | Genera un CSV detallado y otro de resumen por ID: primera y última aparición, duración y, cuando viene de `monitor.py`, el % de cuadros en que el trabajador cumplió. |
| `run.py` | Variante sin validación de EPP: solo detección, tracking y reporte por objeto. |
| `split_by_original.py` | Rehace la partición del dataset por foto original (ver más abajo). |
| `train_model.py` | Entrena YOLOv8n con `data_grouped.yaml`. |
| `tests/` | Pruebas de la validación de EPP y del reporte. |

Clases: `zapatos_de_seguridad`, `casco`, `chaleco`, `guantes`, `trabajador`.
Los guantes se detectan, pero no forman parte del EPP obligatorio.

## Datos

Dataset etiquetado en Roboflow (`obreros_seguridads`, versión 3, licencia CC BY 4.0).

- **60 fotos originales.**
- **Este repositorio público trae 99 de las 165 imágenes.** Las 66 restantes se
  retiraron de GitHub; las métricas y la partición de abajo se calcularon con las 165,
  así que `split_by_original.py` dará otro reparto con las que hay aquí.
- Roboflow generó **3 versiones aumentadas** de cada foto de entrenamiento (volteo,
  recorte de hasta 16 %, rotación de ±15°, brillo de ±15 % y desenfoque). Por eso el
  export trae 165 imágenes, aunque **solo hay 60 fotos distintas**.
- Etiquetas: la mitad son cascos. La clase `trabajador` tiene **3 etiquetas** en todo
  el entrenamiento y ninguna en validación.

### Problemas encontrados en el export original (`dataset/`)

1. **Fuga entre train y validación.** 6 de las 11 imágenes de `valid/` (y 1 de las 7
   de `test/`) son **copias idénticas byte a byte** de imágenes de `train/`: casco,
   casco2, chaleco_naranja, chaleco_verde, zapatos_seguridad y zapatos_seguridad1.
2. **Clase duplicada.** El export tiene 6 clases (`Zapatos_de_seguridad` y
   `zapatos_de_seguridad`, ids 0 y 5), pero `data.yaml` declaraba `nc: 5`. Ultralytics
   descarta entera cualquier imagen con una clase fuera de rango, así que el
   entrenamiento usó **69 de 147** imágenes y la validación, **8 de 11**. De esas 8,
   6 eran las copias de train.

### Partición corregida (`split_by_original.py`)

```powershell
cd contruction_Monitoring
python split_by_original.py
```

El script agrupa las imágenes por foto original (el texto antes de `.rf.`), quita las 7
copias exactas, fusiona la clase 5 en la 0 y reparte los originales 70/15/15 con una
semilla fija, comprobando que validación y prueba tengan casco, chaleco y zapatos.
Validación y prueba reciben una sola versión de cada foto. El resultado queda en
`dataset_grouped/` (no se versiona; se regenera con el script) y en `data_grouped.yaml`:

| Partición | Fotos originales | Imágenes |
|---|---|---|
| train | 42 | 112 (con aumentos) |
| valid | 9 | 9 |
| test | 9 | 9 |

## Resultados

| Medición | Imágenes | Precisión | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| Validación de `train8` reportada al entrenar | 8 (6 copiadas de train) | 0.89 | 0.62 | 0.62 | 0.47 |
| `train8` en las 6 fotos de `test/` que no aparecen en train | 6 (42 objetos) | 0.77 | 0.34 | 0.35 | 0.15 |
| Modelo reentrenado con `data_grouped.yaml`, partición de validación | 9 (156 objetos) | 0.43 | 0.24 | 0.24 | 0.09 |
| Modelo reentrenado con `data_grouped.yaml`, partición de prueba | 9 (129 objetos) | 0.32 | 0.20 | 0.20 | 0.07 |

La primera fila **no mide la generalización**: la mayoría de las imágenes de
validación estaban también en entrenamiento. La segunda es más honesta, pero con 6
fotos es muy imprecisa. Por clase, en esas 6 fotos: casco mAP@50 0.63, chaleco 0.41 y
zapatos 0.00 (no detecta ninguno). No había guantes ni trabajadores en esas fotos.

Las dos últimas filas son el modelo reentrenado con la partición por foto original
(YOLOv8n, 50 épocas, CPU), con las 165 imágenes del export completo y ninguna imagen
descartada. Validación y prueba tienen 9 fotos cada una, nunca vistas en entrenamiento
y con más zapatos y guantes que el test de la fila 2, así que las cifras **no son
directamente comparables** con las de `train8`. Por clase, en prueba: casco
mAP@50 0.51, zapatos 0.15, chaleco 0.11 y guantes 0.01. Con tan pocas fotos, la
conclusión es cualitativa: el modelo reconoce cascos de forma aceptable y el resto de
clases, mal. Hacen falta más fotos originales para mejorar.

Los pesos reentrenados quedan en `contruction_Monitoring/runs/train/casco_seguridad/`.
`yolo_model.py` y `detection.py` siguen usando `train8`.

## Limitaciones

- **El modelo no detecta trabajadores.** Con 3 ejemplos de `trabajador`, en los
  primeros 60 cuadros de `dataset/sample_video.mp4` el modelo solo detecta cascos
  (188 cajas y ningún trabajador); el modelo reentrenado tampoco detecta ninguno (211
  zapatos y 64 cascos). Así que `monitor.py` no puede emitir un veredicto.
  Hace falta etiquetar personas en escenas de obra o usar un detector de personas
  preentrenado (por ejemplo, la clase `person` de COCO) para obtener la caja del
  trabajador.
- `process_frame` sobre una sola imagen devuelve una lista vacía, porque el tracker de
  norfair espera varios cuadros antes de confirmar un objeto. Para fotos sueltas, usa
  `test_model.py`.
- Las rutas de `config.yaml`, `data.yaml` y `detection.py` son absolutas
  (`D:/YOLO/...`).
- Los modelos se entrenaron en CPU: `train8`, unos 27 minutos para 50 épocas con 69
  imágenes; el reentrenado, 54 minutos con 112.

## Uso

Requisitos: Python 3.11, `ultralytics`, `opencv-python`, `norfair`, `pandas` y `pyyaml`.

```powershell
cd contruction_Monitoring
python -m unittest discover -s tests -v   # pruebas de validación EPP y reporte
python monitor.py                        # video de config.yaml -> output/
python train_model.py                    # reentrenar con data_grouped.yaml
```

## Autor

**Carlos Ramirez** — Full Stack Developer

[Portafolio](https://carlos-ramirez.vercel.app) · [LinkedIn](https://www.linkedin.com/in/carlos-ramirez-otiniano/) · [GitHub](https://github.com/CARLOS-FATE)
