"""
Carga el historico: clasifica los audios de los ultimos N dias.

Uso:
    python backfill.py --dias 7
    python backfill.py --dias 30 --raiz "D:/otra/carpeta"
    python backfill.py --dias 1 --simular    # no toca la BD, solo lista

Es idempotente (UNIQUE KEY uq_ruta en la tabla): correrlo dos veces no duplica
filas. Por defecto omite lo ya procesado; usa --reprocesar para recalcular, por
ejemplo despues de cambiar de modelo.

Ojo con --dias grandes: el servidor tiene 4 nucleos compartidos con la VM de
produccion y cada clip son 30s de audio. Empieza con pocos dias y mide con
--simular cuantos archivos son antes de lanzarte.
"""
import argparse
import os
import time
from datetime import datetime, timedelta

import db
import filenames
from escaner import listar_audios, procesar_archivo
from monitor_config import AUDIO_ROOT
from predict import Clasificador


def main():
    ap = argparse.ArgumentParser(description="Clasifica los audios de los ultimos N dias.")
    ap.add_argument("--dias", type=int, default=7, help="cuantos dias hacia atras procesar")
    ap.add_argument("--raiz", default=AUDIO_ROOT, help="carpeta raiz de audios")
    ap.add_argument("--reprocesar", action="store_true",
                    help="reprocesar tambien los que ya estan en la BD")
    ap.add_argument("--simular", action="store_true",
                    help="solo listar que se procesaria, sin cargar el modelo ni escribir")
    args = ap.parse_args()

    if not os.path.isdir(args.raiz):
        raise SystemExit(f"No existe la carpeta de audios: {args.raiz}")

    corte = datetime.now() - timedelta(days=args.dias)
    print(f"Raiz:  {args.raiz}")
    print(f"Desde: {corte:%Y-%m-%d %H:%M:%S}  (ultimos {args.dias} dias)")
    print("Buscando audios...")

    # Se filtra por la hora de GRABACION (del nombre del archivo), no por la
    # fecha del filesystem: si los audios se copiaron al servidor de golpe,
    # todos tendrian mtime de hoy y el filtro por dias no serviria de nada.
    candidatos = []
    for ruta, _tamano in listar_audios(args.raiz):
        try:
            _hid, hora, _origen = filenames.metadatos(ruta)
        except OSError:
            continue
        if hora >= corte:
            candidatos.append(ruta)

    candidatos.sort()
    print(f"{len(candidatos)} audio(s) en el rango.")

    if not args.reprocesar:
        try:
            ya = db.rutas_registradas()
        except Exception as e:
            raise SystemExit(f"No se pudo conectar a MySQL: {e}\n"
                             f"Revisa Monitor/.env y que hayas corrido schema.sql")
        antes = len(candidatos)
        candidatos = [r for r in candidatos if r not in ya]
        omitidos = antes - len(candidatos)
        if omitidos:
            print(f"{omitidos} ya estaban en la BD, se omiten (usa --reprocesar para rehacerlos).")

    if not candidatos:
        print("Nada que hacer.")
        return

    if args.simular:
        for r in candidatos[:20]:
            print(f"  {r}")
        if len(candidatos) > 20:
            print(f"  ... y {len(candidatos)-20} mas")
        print(f"\n[simulacion] se procesarian {len(candidatos)} audio(s). Nada fue escrito.")
        return

    print("Cargando modelo (tarda unos segundos)...")
    clasificador = Clasificador()
    print(f"Modelo cargado: {clasificador.model_path}\n")

    total = len(candidatos)
    inicio = time.time()
    ok = fallos = 0

    # Una sola conexion para todo el lote: abrir una por archivo sobre miles de
    # clips agrega un handshake de MySQL por cada uno sin ninguna ganancia.
    with db.conexion() as conn:
        for i, ruta in enumerate(candidatos, start=1):
            try:
                resultado = procesar_archivo(ruta, clasificador, conn=conn)
                if resultado:
                    ok += 1
                else:
                    fallos += 1
            except Exception as e:
                fallos += 1
                print(f"[error] {os.path.basename(ruta)}: {e}")

            if i % 10 == 0 or i == total:
                transcurrido = time.time() - inicio
                ritmo = transcurrido / i
                restante = ritmo * (total - i)
                print(f"  [{i}/{total}] {100*i/total:.0f}%  "
                      f"{ritmo:.1f}s/clip  faltan ~{restante/60:.1f} min")
            # Commit periodico: si el proceso se corta a mitad de un backfill
            # largo, no se pierde todo el avance.
            if i % 50 == 0:
                conn.commit()

    print(f"\nListo: {ok} clasificado(s), {fallos} con error, "
          f"en {(time.time()-inicio)/60:.1f} min.")


if __name__ == "__main__":
    main()
