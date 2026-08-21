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
from escaner import listar_audios, procesar_archivo
from monitor_config import AUDIO_ROOT, INTERVALO_POLLING_S, LOG_PATH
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
    ap.add_argument("--raiz", default=AUDIO_ROOT, help="carpeta raiz de audios a vigilar")
    ap.add_argument("--intervalo", type=int, default=INTERVALO_POLLING_S,
                    help="segundos entre pasadas")
    args = ap.parse_args()

    configurar_logging()

    if not os.path.isdir(args.raiz):
        raise SystemExit(f"No existe la carpeta de audios: {args.raiz}\n"
                         f"Revisa AUDIO_ROOT en Monitor/.env")

    # Fallar temprano y claro si la BD no esta lista, en vez de descubrirlo
    # cuando llegue el primer audio de madrugada.
    try:
        n_previas = db.verificar_conexion()
    except Exception as e:
        raise SystemExit(f"No se pudo conectar a MySQL: {e}\n"
                         f"Revisa las credenciales en Monitor/.env y que hayas corrido schema.sql")

    log.info(f"Vigilando: {args.raiz}")
    log.info(f"Intervalo: {args.intervalo}s   |   Detecciones ya en la BD: {n_previas}")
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
    try:
        while True:
            inicio = time.time()
            vistos = {}
            nuevos = 0

            for ruta, tamano in listar_audios(args.raiz):
                vistos[ruta] = tamano
                if ruta in procesadas:
                    continue
                if tamanos_previos.get(ruta) != tamano:
                    # Primera vez que lo vemos, o todavia esta creciendo.
                    continue
                try:
                    procesar_archivo(ruta, clasificador, log=log.info)
                except Exception as e:
                    # Un error inesperado en un archivo no debe matar el
                    # servicio: se anota y se sigue con el siguiente.
                    log.exception(f"[error] fallo inesperado procesando {ruta}: {e}")
                procesadas.add(ruta)
                nuevos += 1

            tamanos_previos = vistos
            if nuevos:
                log.info(f"Pasada completa: {nuevos} audio(s) nuevo(s) en {time.time()-inicio:.1f}s")

            time.sleep(max(1, args.intervalo))
    except KeyboardInterrupt:
        log.info("Detenido por el usuario.")


if __name__ == "__main__":
    main()
