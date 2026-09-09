"""
Proceso persistente que vigila la llegada de audios nuevos y los clasifica.

Uso:
    python watcher.py                 # vigila AUDIO_ROOT del .env
    python watcher.py --raiz "D:/audios_prueba"
    python watcher.py --intervalo 10

Este es el unico proceso que carga TensorFlow. Lo carga UNA vez al arrancar y
se queda vivo: levantar un proceso por archivo costaria varios segundos de
carga del modelo por cada clip de 30s, en un servidor de 4 nucleos que ademas
corre la VM de produccion.

Para detenerlo: Ctrl+C.
"""
import argparse
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler

import db
import filenames
import rangos
from escaner import listar_audios, procesar_archivo
from monitor_config import AUDIO_ROOTS, FECHA_MINIMA, INTERVALO_POLLING_S, LOG_PATH
from predict import Clasificador

log = logging.getLogger("watcher")


def configurar_logging():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # Rotacion: esto corre 24/7, un log sin tope se come el disco con el tiempo.
    fh = RotatingFileHandler(LOG_PATH, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)


def main():
    ap = argparse.ArgumentParser(description="Vigila la llegada de audios y los clasifica.")
    ap.add_argument("--raiz", default=None,
                    help="vigilar SOLO esta carpeta, ignorando AUDIO_ROOTS del .env")
    ap.add_argument("--intervalo", type=int, default=INTERVALO_POLLING_S,
                    help="segundos entre pasadas")
    ap.add_argument("--desde", default=FECHA_MINIMA or None,
                    help="ignorar los audios GRABADOS antes de este dia "
                         "(YYYY-MM-DD). Por defecto, FECHA_MINIMA del .env")
    args = ap.parse_args()

    configurar_logging()

    # El piso se compara contra la hora de grabacion, asi que un dia se toma
    # entero desde su medianoche: --desde 2026-08-01 incluye ese 1 de agosto.
    fecha_minima = rangos.dia(args.desde, "desde") if args.desde else None

    raices = [(None, args.raiz)] if args.raiz else AUDIO_ROOTS
    faltan = [r for _hid, r in raices if not os.path.isdir(r)]
    if faltan:
        raise SystemExit("No existen estas carpetas de audios:\n  " + "\n  ".join(faltan) +
                         "\nRevisa AUDIO_ROOT / AUDIO_ROOTS en Monitor/.env")

    # Fallar temprano y claro si la BD no esta lista, en vez de descubrirlo
    # cuando llegue el primer audio de madrugada.
    try:
        n_previas = db.verificar_conexion()
    except Exception as e:
        raise SystemExit(f"No se pudo conectar a MySQL: {e}\n"
                         f"Revisa las credenciales en Monitor/.env y que hayas corrido schema.sql")

    for hid, r in raices:
        log.info(f"Vigilando: {r}" + (f"   (hidrofono {hid})" if hid else ""))
    log.info(f"Intervalo: {args.intervalo}s   |   Detecciones ya en la BD: {n_previas}")
    if fecha_minima:
        log.info(f"Solo audios grabados desde: {fecha_minima:%Y-%m-%d} "
                 f"(lo anterior se ignora; para cargarlo, backfill.py)")
    else:
        log.info("Sin piso de fecha: se considera todo el arbol de audios")
    log.info("Cargando modelo (tarda unos segundos)...")
    clasificador = Clasificador()
    log.info(f"Modelo cargado: {clasificador.model_path}")

    # Estado en memoria. `procesadas` se siembra desde la BD, asi que reiniciar
    # el watcher no reprocesa nada de lo ya visto.
    procesadas = db.rutas_registradas()
    # ruta -> tamano visto en la pasada anterior. Un archivo solo se clasifica
    # cuando su tamano se repite en dos pasadas seguidas: si se clasificara al
    # verlo por primera vez, se procesarian grabaciones a medio escribir y el
    # resultado seria basura sobre un clip truncado.
    tamanos_previos = {}

    log.info("Listo. Esperando audios nuevos... (Ctrl+C para salir)")
    # Cada cuantas pasadas se anota un latido aunque no haya pasado nada. Sin
    # el, un watcher que no encuentra NINGUN archivo (raiz equivocada, carpeta
    # ilegible, extension que no es .wav) se ve exactamente igual que uno sano
    # esperando: silencio total. ~5 min con el intervalo por defecto.
    PASADAS_POR_LATIDO = max(1, 300 // max(1, args.intervalo))
    pasada = 0
    try:
        while True:
            pasada += 1
            inicio = time.time()
            vistos = {}
            nuevos = 0
            # Tiempo gastado en clasificar, para poder restarlo del total y
            # saber cuanto cuesta SOLO recorrer el arbol. Es la diferencia
            # entre "el modelo va lento" y "el recorrido va lento", que piden
            # arreglos opuestos y no se distinguen mirando el total.
            t_modelo = 0.0

            for ruta, tamano, mtime, hid in listar_audios(raices):
                # El piso de fecha va PRIMERO, antes de normalizar la ruta y de
                # consultar los diccionarios: es el filtro que descarta mas
                # archivos (todo el historico) y el mas barato de todos, porque
                # hora_estimada lee el nombre y no vuelve al disco.
                if fecha_minima and filenames.hora_estimada(ruta, mtime) < fecha_minima:
                    continue
                # Se canonicaliza ANTES de usarla como clave en ningun sitio:
                # `procesadas` viene normalizado desde la BD y `tamanos_previos`
                # se compara consigo mismo entre pasadas, asi que las tres
                # tienen que hablar la misma grafia. La ruta que da os.scandir
                # hereda el separador de la raiz configurada, y sin normalizar,
                # el mismo clip visto desde dos grafias de la raiz se reprocesa
                # y se duplica en la BD (ver db.normalizar_ruta).
                ruta = db.normalizar_ruta(ruta)
                vistos[ruta] = tamano
                if ruta in procesadas:
                    continue
                if tamanos_previos.get(ruta) != tamano:
                    # Primera vez que lo vemos, o todavia esta creciendo.
                    continue
                t0 = time.time()
                try:
                    procesar_archivo(ruta, clasificador, hidrofono=hid, log=log.info)
                except Exception as e:
                    # Un error inesperado en un archivo no debe matar el
                    # servicio: se anota y se sigue con el siguiente.
                    log.exception(f"[error] fallo inesperado procesando {ruta}: {e}")
                t_modelo += time.time() - t0
                procesadas.add(ruta)
                nuevos += 1

            tamanos_previos = vistos
            total = time.time() - inicio
            if nuevos:
                log.info(f"Pasada completa: {nuevos} audio(s) nuevo(s) en {total:.1f}s "
                         f"({t_modelo:.1f}s clasificando, {total - t_modelo:.1f}s "
                         f"recorriendo {len(vistos)} archivo(s))")
            elif pasada % PASADAS_POR_LATIDO == 0:
                pendientes = sum(1 for r in vistos if r not in procesadas)
                log.info(f"Sin novedades: {len(vistos)} audio(s) bajo las raices, "
                         f"{pendientes} sin procesar todavia "
                         f"(recorrido: {total:.1f}s)")

            time.sleep(max(1, args.intervalo))
    except KeyboardInterrupt:
        log.info("Detenido por el usuario.")


if __name__ == "__main__":
    main()
