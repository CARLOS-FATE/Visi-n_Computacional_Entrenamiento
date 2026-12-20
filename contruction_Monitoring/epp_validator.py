# epp_validator.py
"""
Validación de EPP por trabajador.

Recibe las detecciones de un cuadro tal como las devuelve `process_frame`
(x1, y1, x2, y2, id, class_id) y decide, para cada caja de clase
"trabajador", si lleva casco, chaleco y zapatos de seguridad.

Cada EPP se asigna al trabajador cuya caja contiene el centro del EPP
(con un pequeño margen, porque los zapatos suelen asomar por debajo de la
caja). Si el centro cae dentro de varias cajas, gana el trabajador cuya caja
se solapa más con la del EPP.

Este módulo no carga el modelo, así que se puede probar sin pesos ni GPU.
"""

# Nombres por defecto, en el mismo orden que data.yaml.
DEFAULT_NAMES = ['zapatos_de_seguridad', 'casco', 'chaleco', 'guantes', 'trabajador']

WORKER_CLASS = 'trabajador'
REQUIRED_EPP = ('casco', 'chaleco', 'zapatos_de_seguridad')

CUMPLE = 'Cumple'
NO_CUMPLE = 'No Cumple'


def class_name(class_id, names=None):
    """Convierte un id de clase (o un nombre) al nombre normalizado en minúsculas."""
    names = DEFAULT_NAMES if names is None else names
    if isinstance(class_id, str):
        return class_id.strip().lower()
    try:
        return str(names[int(class_id)]).strip().lower()
    except (IndexError, KeyError, TypeError, ValueError):
        return f'clase_{class_id}'


def _center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _contains(box, point, margin):
    """True si el punto cae dentro de la caja ampliada `margin` (fracción del tamaño)."""
    x1, y1, x2, y2 = box
    mx = (x2 - x1) * margin
    my = (y2 - y1) * margin
    px, py = point
    return (x1 - mx) <= px <= (x2 + mx) and (y1 - my) <= py <= (y2 + my)


def _intersection(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def asociar_epp(detecciones, names=None, margin=0.10):
    """
    Agrupa los EPP detectados en un cuadro por trabajador.

    :param detecciones: iterable de (x1, y1, x2, y2, obj_id, class_id)
    :param names: lista o dict id -> nombre de clase
    :param margin: tolerancia alrededor de la caja del trabajador (0.10 = 10 %)
    :return: (trabajadores, sin_asignar)
        trabajadores: dict worker_id -> {'box': (...), 'epp': set de nombres}
        sin_asignar: lista de (nombre, box) de EPP que no caen en ningún trabajador
    """
    trabajadores = {}
    epps = []
    for x1, y1, x2, y2, obj_id, cls in detecciones:
        box = (float(x1), float(y1), float(x2), float(y2))
        nombre = class_name(cls, names)
        if nombre == WORKER_CLASS:
            trabajadores[obj_id] = {'box': box, 'epp': set()}
        else:
            epps.append((nombre, box))

    sin_asignar = []
    for nombre, box in epps:
        centro = _center(box)
        candidatos = [wid for wid, w in trabajadores.items() if _contains(w['box'], centro, margin)]
        if not candidatos:
            sin_asignar.append((nombre, box))
            continue
        mejor = max(candidatos, key=lambda wid: _intersection(trabajadores[wid]['box'], box))
        trabajadores[mejor]['epp'].add(nombre)

    return trabajadores, sin_asignar


def validar_epp(detecciones, names=None, requeridos=REQUIRED_EPP, margin=0.10):
    """
    Devuelve, por cada trabajador detectado en el cuadro, si cumple con el EPP.

    :return: dict worker_id -> {'estado': 'Cumple' | 'No Cumple',
                                'faltantes': lista ordenada de EPP que faltan,
                                'epp': lista ordenada de EPP asociados,
                                'box': caja del trabajador}
    Los EPP que no caen dentro de ningún trabajador no generan entrada.
    """
    trabajadores, _ = asociar_epp(detecciones, names=names, margin=margin)
    resultado = {}
    for wid, info in trabajadores.items():
        faltantes = sorted(e for e in requeridos if e not in info['epp'])
        resultado[wid] = {
            'estado': CUMPLE if not faltantes else NO_CUMPLE,
            'faltantes': faltantes,
            'epp': sorted(info['epp']),
            'box': info['box'],
        }
    return resultado
