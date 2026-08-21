"""
Recorrido del arbol de audios y procesamiento de un archivo.

Logica compartida por watcher.py (vigilancia continua) y backfill.py (carga del
historico), para que ambos clasifiquen y guarden exactamente igual.

El recorrido es RECURSIVO y no interpreta los nombres de las carpetas. En el
servidor el arbol es ano/mes/dia/hidrofono, pero si manana el mes pasa de "06"
a "Junio", o se agrega un nivel, esto sigue funcionando igual.
"""
import os
from datetime import datetime

import db
import filenames
from clasificacion import clasificar
from monitor_config import AUDIO_ROOT, AUDIO_EXTENSIONS
from predict import ErrorDeAudio


def listar_audios(raiz=None):
    """Itera (ruta, tamano) de todos los audios bajo `raiz`, recursivo.

    Usa os.scandir en vez de glob porque devuelve el stat del archivo en la
    misma pasada del sistema de archivos: sobre un arbol con decenas de miles
    de clips eso es la diferencia entre segundos y minutos."""
    raiz = raiz or AUDIO_ROOT
    pila = [raiz]
    while pila:
        actual = pila.pop()
        try:
            with os.scandir(actual) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        pila.append(entry.path)
                    elif entry.name.lower().endswith(AUDIO_EXTENSIONS):
                        try:
                            yield entry.path, entry.stat().st_size
                        except OSError:
                            # El archivo desaparecio entre el scandir y el stat.
                            continue
        except (PermissionError, FileNotFoundError):
            # Una carpeta inaccesible no debe tumbar el recorrido completo.
            continue


def procesar_archivo(ruta, clasificador, conn=None, log=print):
    """Clasifica un wav y guarda el resultado. Devuelve el dict guardado, o None
    si fallo.

    Un wav corrupto NO se ignora: se guarda con estado='error' y su detalle. Si
    se ignorara, el watcher lo reintentaria en cada pasada para siempre, y
    ademas nadie se enteraria de que hay archivos que el sistema no puede leer."""
    nombre = os.path.basename(ruta)
    try:
        hidrofono, hora_grabacion, origen = filenames.metadatos(ruta)
    except OSError as e:
        log(f"[error] no se pudo leer metadatos de {nombre}: {e}")
        return None

    if origen == "mtime":
        log(f"[aviso] {nombre} no sigue la convencion de nombres; se usa la "
            f"fecha del archivo ({hora_grabacion})")

    try:
        pred = clasificador.predecir(ruta)
    except ErrorDeAudio as e:
        log(f"[error] audio ilegible {nombre}: {e}")
        db.guardar_deteccion(
            ruta=ruta, archivo=nombre, hidrofono=hidrofono,
            hora_grabacion=hora_grabacion,
            conf_eating=0.0, conf_aireacion=0.0, clasificacion=None,
            estado="error", detalle_error=str(e)[:500], conn=conn,
        )
        return None

    etiqueta = clasificar(pred["p_aireador"], pred["p_eating"])
    db.guardar_deteccion(
        ruta=ruta, archivo=nombre, hidrofono=hidrofono,
        hora_grabacion=hora_grabacion,
        conf_eating=pred["p_eating"], conf_aireacion=pred["p_aireador"],
        clasificacion=etiqueta, estado="ok", detalle_error=None, conn=conn,
    )

    log(f"[ok] hid={hidrofono} {hora_grabacion:%Y-%m-%d %H:%M:%S} {nombre} "
        f"eating={pred['p_eating']*100:.1f}% aireacion={pred['p_aireador']*100:.1f}% "
        f"-> {etiqueta}")
    return {
        "ruta": ruta, "hidrofono": hidrofono, "hora_grabacion": hora_grabacion,
        "conf_eating": pred["p_eating"], "conf_aireacion": pred["p_aireador"],
        "clasificacion": etiqueta,
    }
