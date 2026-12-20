"""
Pruebas del validador de EPP y del generador de reportes.

Ejecutar desde contruction_Monitoring/:
    python -m unittest discover -s tests -v

No cargan el modelo YOLO: usan detecciones escritas a mano con el mismo
formato que devuelve detection.process_frame: (x1, y1, x2, y2, id, class_id).
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from epp_validator import validar_epp  # noqa: E402
from report_generator import generate_report  # noqa: E402

# Ids de clase como en data.yaml
ZAPATOS, CASCO, CHALECO, GUANTES, TRABAJADOR = 0, 1, 2, 3, 4


def trabajador_con_epp(x, worker_id, first_id, incluir=(CASCO, CHALECO, ZAPATOS)):
    """Un trabajador de 100x300 px con su EPP colocado en posiciones realistas.

    Cada caja lleva su propio ID de tracking, igual que en tracker.py.
    """
    dets = [(x, 100, x + 100, 400, worker_id, TRABAJADOR)]
    posiciones = {
        CASCO: (x + 25, 95, x + 75, 140),      # cabeza (asoma un poco por arriba)
        CHALECO: (x + 10, 160, x + 90, 280),   # torso
        ZAPATOS: (x + 15, 380, x + 85, 415),   # pies (asoman por abajo)
    }
    for i, cls in enumerate(incluir):
        x1, y1, x2, y2 = posiciones[cls]
        dets.append((x1, y1, x2, y2, first_id + i, cls))
    return dets


class ValidarEppTest(unittest.TestCase):
    def test_trabajador_con_los_tres_epp_cumple(self):
        dets = trabajador_con_epp(50, worker_id=1, first_id=10)
        res = validar_epp(dets)
        self.assertEqual(list(res), [1])  # solo el trabajador recibe estado
        self.assertEqual(res[1]['estado'], 'Cumple')
        self.assertEqual(res[1]['faltantes'], [])
        self.assertEqual(res[1]['epp'], ['casco', 'chaleco', 'zapatos_de_seguridad'])

    def test_trabajador_sin_chaleco_no_cumple(self):
        dets = trabajador_con_epp(50, worker_id=1, first_id=10, incluir=(CASCO, ZAPATOS))
        res = validar_epp(dets)
        self.assertEqual(res[1]['estado'], 'No Cumple')
        self.assertEqual(res[1]['faltantes'], ['chaleco'])

    def test_dos_trabajadores_en_el_mismo_cuadro(self):
        dets = (trabajador_con_epp(50, worker_id=1, first_id=10)
                + trabajador_con_epp(400, worker_id=2, first_id=20, incluir=(CHALECO, ZAPATOS)))
        res = validar_epp(dets)
        self.assertEqual(res[1]['estado'], 'Cumple')
        self.assertEqual(res[2]['estado'], 'No Cumple')
        self.assertEqual(res[2]['faltantes'], ['casco'])

    def test_epp_fuera_de_todo_trabajador_no_cuenta(self):
        dets = trabajador_con_epp(50, worker_id=1, first_id=10, incluir=(CHALECO, ZAPATOS))
        dets.append((700, 50, 750, 90, 99, CASCO))  # casco suelto en el suelo, lejos
        res = validar_epp(dets)
        self.assertEqual(res[1]['faltantes'], ['casco'])

    def test_acepta_nombres_del_modelo_en_mayusculas(self):
        # La exportación v3 de Roboflow usa 'Zapatos_de_seguridad' con mayúscula.
        names = {0: 'Zapatos_de_seguridad', 1: 'casco', 2: 'chaleco', 3: 'guantes', 4: 'trabajador'}
        dets = trabajador_con_epp(50, worker_id=1, first_id=10)
        self.assertEqual(validar_epp(dets, names=names)[1]['estado'], 'Cumple')

    def test_sin_trabajador_no_hay_resultado(self):
        self.assertEqual(validar_epp([(0, 0, 10, 10, 5, CASCO)]), {})


class ReportGeneratorTest(unittest.TestCase):
    def test_reporte_con_estado_de_monitor(self):
        # Formato que registra monitor.py: (ID trabajador, 'trabajador', ms, estado)
        log = [
            (1, 'trabajador', 0.0, 'Cumple'),
            (1, 'trabajador', 500.0, 'No Cumple'),
            (2, 'trabajador', 0.0, 'No Cumple'),
            (2, 'trabajador', 1000.0, 'No Cumple'),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ruta = generate_report(log, tmp)
            detalle = pd.read_csv(ruta).set_index('ID')
        self.assertAlmostEqual(detalle.loc[1, 'Duración Estimada (s)'], 0.5)
        self.assertAlmostEqual(detalle.loc[1, '% Cuadros Cumple'], 50.0)
        self.assertAlmostEqual(detalle.loc[2, '% Cuadros Cumple'], 0.0)

    def test_reporte_con_formato_de_run(self):
        # run.py pasa class_id numérico y 0 como cuarto campo.
        log = [(7, 1, 0.0, 0), (7, 1, 2000.0, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            ruta = generate_report(log, tmp, class_names=['zapatos', 'casco'])
            detalle = pd.read_csv(ruta)
        self.assertEqual(detalle.loc[0, 'Objeto'], 'casco')
        self.assertAlmostEqual(detalle.loc[0, 'Duración Estimada (s)'], 2.0)
        self.assertNotIn('% Cuadros Cumple', detalle.columns)


if __name__ == '__main__':
    unittest.main()
