"""
Almacen de las predicciones de VARIOS modelos sobre los mismos clips.

Existe para una sola pregunta: dado un clip, que dijo cada modelo. Nada mas.
No guarda etiquetas humanas, no decide quien acierta, no calcula metricas: eso
se mira en la pantalla /comparacion y la conclusion la saca una persona.

Por que un CSV y no una tabla de MySQL: esto es material de trabajo, no del
sistema de produccion. Se borra, se rehace y se abre en Excel sin migraciones ni
tocar schema.sql. La tabla `detecciones` sigue siendo la verdad operativa y este
archivo no la toca nunca.

Formato LARGO: una fila por (clip, modelo), no una columna por modelo. Asi se
agrega un tercer modelo sin reescribir la cabecera ni las filas de los otros dos.

    deteccion_id,ruta,archivo,hidrofono,hora_grabacion,modelo,conf_eating,conf_aireacion,clasificacion

`deteccion_id` es el id de la fila en `detecciones`. Va aqui para que la pantalla
pueda reproducir el audio con /api/audio?id=... , que solo acepta ids de filas
que el propio sistema escribio -- nunca rutas que venga del navegador.

La escritura es idempotente por (ruta, modelo): volver a correr un modelo sobre
un dia ya procesado ACTUALIZA esas filas en vez de duplicarlas, igual que hace
uq_ruta en la BD. Sin esto, correr dos veces el mismo dia dejaria cada clip dos
veces y la pantalla contaria mal las discrepancias.
"""
import contextlib
import csv
import os
import tempfile
from datetime import datetime

from monitor_config import COMPARACIONES_CSV

COLUMNAS = [
    "deteccion_id", "ruta", "archivo", "hidrofono", "hora_grabacion",
    "modelo", "conf_eating", "conf_aireacion", "clasificacion",
]

FORMATO_HORA = "%Y-%m-%d %H:%M:%S"


def _clave(fila):
    """Identidad de una fila: el mismo clip evaluado por el mismo modelo."""
    return (fila["ruta"], fila["modelo"])


def leer(path=None):
    """Todas las filas del CSV, con hora_grabacion ya como datetime.

    Devuelve [] si el archivo no existe todavia -- que es el estado normal antes
    de correr comparar_modelos.py por primera vez, no un error."""
    path = path or COMPARACIONES_CSV
    if not os.path.exists(path):
        return []

    filas = []
    with open(path, newline="", encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            try:
                fila["hora_grabacion"] = datetime.strptime(
                    fila["hora_grabacion"], FORMATO_HORA)
                fila["conf_eating"] = float(fila["conf_eating"])
                fila["conf_aireacion"] = float(fila["conf_aireacion"])
                fila["deteccion_id"] = int(fila["deteccion_id"])
            except (ValueError, KeyError, TypeError):
                # Una fila corrupta (edicion a mano, corte a mitad de escritura)
                # se salta en vez de tumbar la pantalla entera.
                continue
            filas.append(fila)
    return filas


def guardar(nuevas, path=None):
    """Mezcla `nuevas` con lo que ya hay y reescribe el archivo entero.

    Se reescribe todo en vez de hacer append porque el append no puede
    ACTUALIZAR una fila previa, y volver a evaluar un dia con el mismo modelo
    tiene que sobrescribir, no acumular.

    La escritura va a un temporal y luego se renombra: si el proceso muere a
    mitad, el CSV anterior queda intacto en vez de quedar truncado."""
    path = path or COMPARACIONES_CSV
    os.makedirs(os.path.dirname(path), exist_ok=True)

    por_clave = {_clave(f): f for f in leer(path)}
    for fila in nuevas:
        por_clave[_clave(fila)] = fila

    # Orden estable y legible al abrirlo a mano: por clip y, dentro del clip,
    # por modelo -- asi las filas que se comparan quedan pegadas.
    filas = sorted(por_clave.values(),
                   key=lambda f: (f["hidrofono"], f["hora_grabacion"], f["modelo"]))

    carpeta = os.path.dirname(path)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=carpeta, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", newline="", encoding="utf-8") as fh:
            escritor = csv.DictWriter(fh, fieldnames=COLUMNAS)
            escritor.writeheader()
            for f in filas:
                escritor.writerow({
                    "deteccion_id": f["deteccion_id"],
                    "ruta": f["ruta"],
                    "archivo": f["archivo"],
                    "hidrofono": f["hidrofono"],
                    "hora_grabacion": f["hora_grabacion"].strftime(FORMATO_HORA),
                    "modelo": f["modelo"],
                    "conf_eating": f"{f['conf_eating']:.6f}",
                    "conf_aireacion": f"{f['conf_aireacion']:.6f}",
                    "clasificacion": f["clasificacion"],
                })
        os.replace(tmp_path, path)
    except Exception:
        # Si el borrado del temporal tambien falla, lo que importa es propagar
        # el error original, no el del limpiado.
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise

    return len(filas)


def modelos(filas=None):
    """Nombres de modelo presentes, en orden alfabetico."""
    filas = leer() if filas is None else filas
    return sorted({f["modelo"] for f in filas})


def dias(filas=None):
    """Dias que tienen alguna prediccion, del mas reciente al mas antiguo."""
    filas = leer() if filas is None else filas
    return sorted({f["hora_grabacion"].date() for f in filas}, reverse=True)
