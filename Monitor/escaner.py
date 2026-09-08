"""
Recorrido del arbol de audios y procesamiento de un archivo.

Logica compartida por watcher.py (vigilancia continua) y backfill.py (carga del
historico), para que ambos clasifiquen y guarden exactamente igual.

El recorrido es RECURSIVO y no interpreta los nombres de las carpetas. En el
servidor el arbol es ano/mes/dia/hidrofono, pero si manana el mes pasa de "06"
a "Junio", o se agrega un nivel, esto sigue funcionando igual.
"""
import logging
import os

import db
import filenames
from clasificacion import clasificar
from monitor_config import AUDIO_ROOTS, AUDIO_EXTENSIONS
from predict import ErrorDeAudio

log = logging.getLogger("watcher")

# Carpetas por las que ya se aviso. Sin esto, una unidad de red caida escribiria
# el mismo aviso en cada pasada (cada 15s, 24/7) y ahogaria el log.
_carpetas_avisadas = set()


def listar_audios(raices=None):
    """Itera (ruta, tamano, mtime, hidrofono) de todos los audios bajo cada raiz.

    `raices` es una lista de (hidrofono_fijo | None, ruta) -- por defecto la de
    monitor_config.AUDIO_ROOTS. El hidrofono fijo se arrastra desde la raiz
    hasta cada archivo que cuelgue de ella, que es lo que permite tener una
    carpeta por hidrofono en vez de un solo arbol.

    Usa os.scandir en vez de glob porque devuelve el stat del archivo en la
    misma pasada del sistema de archivos: sobre un arbol con decenas de miles
    de clips eso es la diferencia entre segundos y minutos."""
    for hid, raiz in (raices or AUDIO_ROOTS):
        yield from _listar_una_raiz(raiz, hid)


def _listar_una_raiz(raiz, hid):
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
                            # Un solo stat() por archivo: el mtime sale de la
                            # misma llamada que el tamano, y asi quien filtre
                            # por fecha no tiene que ir al disco otra vez.
                            st = entry.stat()
                        except OSError:
                            # El archivo desaparecio entre el scandir y el stat.
                            continue
                        yield entry.path, st.st_size, st.st_mtime, hid
        except OSError as e:
            # Una carpeta inaccesible, una ruta mal escrita en el .env o una
            # unidad de red caida no deben tumbar el recorrido completo ni el
            # servicio: se salta esa carpeta y se sigue con las demas. Pero SI
            # se avisa: saltarla en silencio hace que el watcher parezca sano
            # mientras no ve ni un archivo, que es indistinguible de "no han
            # llegado audios".
            if actual not in _carpetas_avisadas:
                _carpetas_avisadas.add(actual)
                log.warning(f"[aviso] no se pudo leer la carpeta {actual}: {e}")
            continue


def procesar_archivo(ruta, clasificador, hidrofono=None, conn=None, log=print):
    """Clasifica un wav y guarda el resultado. Devuelve el dict guardado, o None
    si fallo.

    Un wav corrupto NO se ignora: se guarda con estado='error' y su detalle. Si
    se ignorara, el watcher lo reintentaria en cada pasada para siempre, y
    ademas nadie se enteraria de que hay archivos que el sistema no puede leer."""
    nombre = os.path.basename(ruta)
    try:
        hidrofono, hora_grabacion, origen = filenames.metadatos(ruta, hidrofono)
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
