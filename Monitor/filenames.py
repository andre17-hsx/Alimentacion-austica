"""
Extrae metadatos (hidrofono y hora de grabacion) de la ruta de un clip.

Por que del nombre y no de la fecha del archivo: el nombre trae la hora en que
el clip fue REALMENTE grabado, mientras que el timestamp del filesystem cambia
si el archivo se copia, se mueve entre maquinas o se termina de escribir con
retraso. La fecha del archivo se usa solo como salvavidas.

Convencion observada en el dataset (ver ../Modelo/splits/test.csv):

    38test_06_06_2026 09_28_32 - 09_29_02.wav
    ^^     ^^ ^^ ^^^^ ^^ ^^ ^^   ^^ ^^ ^^
    hid    dd mm yyyy  hora ini   hora fin

La fecha es DD_MM_YYYY, no MM_DD_YYYY: lo confirma el archivo
../Modelo/splits/eating_false_positives_test_session13_06_2026_hid44.csv,
donde el 13 no puede ser un mes.
"""
import os
import re
from datetime import datetime

from monitor_config import HIDROFONOS

# El separador entre fecha y hora es un espacio en los archivos reales, pero se
# aceptan tambien "_" y "-" porque los exports de ULTRAMIX no son 100%
# consistentes y un nombre ligeramente distinto no deberia perder la hora real.
NOMBRE_REGEX = re.compile(
    r"^(?P<hid>\d+)\s*test[_\- ]+"
    r"(?P<dia>\d{2})[_\-](?P<mes>\d{2})[_\-](?P<anio>\d{4})"
    r"[ _\-]+"
    r"(?P<hora>\d{2})[_\-](?P<minuto>\d{2})[_\-](?P<segundo>\d{2})",
    re.IGNORECASE,
)

# Fallback para el id de hidrofono cuando ni la carpeta ni el patron completo
# ayudan: mismo criterio que ../Modelo/config.py (HYDROPHONE_FILENAME_REGEX).
HID_PREFIJO_REGEX = re.compile(r"^(\d+)test", re.IGNORECASE)


def parsear_nombre(nombre):
    """nombre de archivo -> dict con hidrofono y hora de grabacion, o None.

    Devuelve None (no lanza) si el nombre no sigue la convencion; el llamador
    decide el fallback."""
    m = NOMBRE_REGEX.match(nombre)
    if not m:
        return None
    g = m.groupdict()
    try:
        hora = datetime(
            int(g["anio"]), int(g["mes"]), int(g["dia"]),
            int(g["hora"]), int(g["minuto"]), int(g["segundo"]),
        )
    except ValueError:
        # Fecha sintacticamente valida pero imposible (ej. mes 13, dia 32):
        # probablemente el nombre use otra convencion. Mejor caer al fallback.
        return None
    return {"hidrofono": g["hid"], "hora_grabacion": hora}


def hidrofono_desde_ruta(ruta):
    """Id de hidrofono. Prioriza la carpeta contenedora (.../38/, .../44/),
    porque en el servidor el arbol ano/mes/dia/hidrofono es la fuente de verdad;
    si esa carpeta no es un hidrofono conocido, cae al prefijo del nombre."""
    carpeta = os.path.basename(os.path.dirname(ruta)).strip()
    if carpeta in HIDROFONOS:
        return carpeta

    nombre = os.path.basename(ruta)
    parsed = parsear_nombre(nombre)
    if parsed:
        return parsed["hidrofono"]

    m = HID_PREFIJO_REGEX.match(nombre)
    if m:
        return m.group(1)
    return "desconocido"


def hora_estimada(ruta, mtime):
    """Hora de grabacion SIN tocar el disco, para filtros baratos.

    Misma regla que metadatos() -- el nombre manda y el mtime es el salvavidas
    -- pero recibe el mtime ya leido en vez de ir a buscarlo. El watcher la
    llama para cada archivo de cada pasada, y ahi un os.stat() de mas por
    archivo se nota: sobre una unidad de red es un ida y vuelta por clip.

    `mtime` es el st_mtime que os.scandir ya devolvio en el mismo recorrido."""
    parsed = parsear_nombre(os.path.basename(ruta))
    if parsed:
        return parsed["hora_grabacion"]
    return datetime.fromtimestamp(mtime).replace(microsecond=0)


def metadatos(ruta, hidrofono=None):
    """Punto de entrada usado por watcher.py y backfill.py.

    `hidrofono` fija el id en vez de deducirlo: lo pasa el escaner cuando la
    carpeta raiz del audio ya declara de que hidrofono es (AUDIO_ROOTS con la
    forma "38=C:uta"). Es mas fiable que deducirlo, porque no depende de la
    convencion de nombres ni de que exista una subcarpeta llamada "38".

    Devuelve (hidrofono, hora_grabacion, origen_hora) donde origen_hora es
    "nombre" o "mtime" -- util para depurar por que una fila muestra una hora
    inesperada."""
    nombre = os.path.basename(ruta)
    parsed = parsear_nombre(nombre)
    hidrofono = hidrofono or hidrofono_desde_ruta(ruta)

    if parsed:
        return hidrofono, parsed["hora_grabacion"], "nombre"

    # Fallback: fecha de modificacion del archivo. Se usa mtime y no ctime
    # porque en Windows ctime es la fecha de CREACION de la copia, que se
    # resetea al mover el archivo entre carpetas; mtime sobrevive al movimiento.
    mtime = datetime.fromtimestamp(os.path.getmtime(ruta))
    return hidrofono, mtime.replace(microsecond=0), "mtime"


if __name__ == "__main__":
    casos = [
        "38test_06_06_2026 09_28_32 - 09_29_02.wav",   # formato real del dataset
        "44test_13_06_2026 14_02_00 - 14_02_30.wav",   # dia 13 -> confirma DD_MM
        "38test_06_06_2026_09_28_32.wav",              # separador alternativo
        "grabacion_sin_convencion.wav",                # -> None, cae a mtime
        "38test_06_13_2026 09_28_32.wav",              # mes 13 -> None
    ]
    for c in casos:
        print(f"{c:50s} -> {parsear_nombre(c)}")
