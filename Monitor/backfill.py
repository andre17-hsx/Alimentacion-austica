"""
Carga el historico: clasifica los audios de un rango de fechas.

Uso:
    python backfill.py --desde 2026-08-18 --hasta 2026-08-20
    python backfill.py --desde 2026-08-18                  # de ese dia a hoy
    python backfill.py --dias 7                            # ultimos 7 dias
    python backfill.py --desde 2026-08-18 --simular        # no toca la BD
    python backfill.py --desde 2026-08-18 --raiz "C:/Audios/2026/agosto/18_08_2026"
    python backfill.py --desde 2026-08-18 --modelo C:/modelos/candidato.keras --reprocesar

--desde y --hasta son dias COMPLETOS e inclusivos: --hasta 2026-08-20 incluye
todo el 20 hasta las 23:59:59. --dias N es un atajo para "las ultimas N*24
horas contadas desde ahora mismo", que no es lo mismo que "los ultimos N dias
naturales": a las 15:00, --dias 1 empieza ayer a las 15:00.

Es idempotente (UNIQUE KEY uq_ruta en la tabla): correrlo dos veces no duplica
filas. Por defecto omite lo ya procesado; usa --reprocesar para recalcular, por
ejemplo despues de cambiar de modelo.

--modelo sirve justo para eso: cargar historico con un .keras distinto del de
produccion. Sin el flag se usa MODEL_PATH (Monitor/.env), que es lo de siempre.
Casi siempre querras acompanarlo de --reprocesar; si no, backfill omite todo lo
que ya esta en la BD y no llega a evaluar nada con el modelo nuevo.

Ojo con rangos grandes: el servidor tiene 4 nucleos compartidos con la VM de
produccion y cada clip son 30s de audio. Mide primero con --simular.

Nota sobre el escaneo: el arbol de audios se recorre ENTERO antes de filtrar,
porque los nombres de las carpetas no son predecibles (el mes puede ser "08" o
"agosto"). Con un archivo historico grande eso tarda, por eso hay un contador
de progreso. Si solo quieres un dia concreto y sabes su carpeta, pasarla con
--raiz evita el recorrido completo y es mucho mas rapido.
"""
import argparse
import os
import time
from datetime import datetime, timedelta

import db
import filenames
from escaner import listar_audios, procesar_archivo
from monitor_config import AUDIO_ROOTS
from predict import Clasificador

AVISO_CADA = 20000   # archivos revisados entre avisos de progreso


def _dia(texto, nombre):
    try:
        return datetime.strptime(texto, "%Y-%m-%d")
    except ValueError:
        raise SystemExit(f"--{nombre} debe tener el formato YYYY-MM-DD (recibido: {texto!r})")


def resolver_rango(args):
    """Devuelve (desde, hasta, descripcion) a partir de los argumentos.

    --desde/--hasta mandan sobre --dias. Ambos son dias completos: `hasta` se
    lleva al final del dia indicado para que el rango sea inclusivo, que es lo
    que espera cualquiera que escriba dos fechas."""
    if args.desde or args.hasta:
        desde = _dia(args.desde, "desde") if args.desde else datetime.min
        hasta = (_dia(args.hasta, "hasta") + timedelta(days=1)) if args.hasta else datetime.max
        if desde >= hasta:
            raise SystemExit(f"El rango esta al reves: --desde {args.desde} no puede ser "
                             f"posterior a --hasta {args.hasta}")
        desc = (f"{desde:%Y-%m-%d} 00:00:00  ->  "
                + (f"{hasta - timedelta(seconds=1):%Y-%m-%d %H:%M:%S}"
                   if args.hasta else "sin limite"))
        return desde, hasta, desc

    desde = datetime.now() - timedelta(days=args.dias)
    return desde, datetime.max, (f"{desde:%Y-%m-%d %H:%M:%S}  ->  ahora "
                                 f"(ultimas {args.dias * 24} horas)")


def main():
    ap = argparse.ArgumentParser(
        description="Clasifica los audios de un rango de fechas.")
    ap.add_argument("--desde", help="primer dia a procesar, YYYY-MM-DD (incluido)")
    ap.add_argument("--hasta", help="ultimo dia a procesar, YYYY-MM-DD (incluido)")
    ap.add_argument("--dias", type=int, default=7,
                    help="atajo: ultimas N*24 horas. Se ignora si usas --desde/--hasta")
    ap.add_argument("--raiz", default=None,
                    help="procesar SOLO esta carpeta, ignorando AUDIO_ROOTS del .env")
    ap.add_argument("--modelo", default=None,
                    help="ruta de un .keras alterno (por defecto, MODEL_PATH del .env)")
    ap.add_argument("--reprocesar", action="store_true",
                    help="reprocesar tambien los que ya estan en la BD")
    ap.add_argument("--simular", action="store_true",
                    help="solo listar que se procesaria, sin cargar el modelo ni escribir")
    args = ap.parse_args()

    if args.modelo and not os.path.isfile(args.modelo):
        raise SystemExit(f"No existe el modelo en {args.modelo}")

    raices = [(None, args.raiz)] if args.raiz else AUDIO_ROOTS
    faltan = [r for _hid, r in raices if not os.path.isdir(r)]
    if faltan:
        raise SystemExit("No existen estas carpetas de audios:\n  " + "\n  ".join(faltan) +
                         "\nRevisa AUDIO_ROOT / AUDIO_ROOTS en Monitor/.env")

    desde, hasta, descripcion = resolver_rango(args)
    for hid, r in raices:
        print(f"Raiz:   {r}" + (f"   (hidrofono {hid})" if hid else ""))
    print(f"Rango:  {descripcion}")
    print("Buscando audios (esto recorre el arbol completo, puede tardar)...")

    # Se filtra por la hora de GRABACION (del nombre del archivo), no por la
    # fecha del filesystem: si los audios se copiaron al servidor de golpe,
    # todos tendrian mtime de hoy y el filtro por fechas no serviria de nada.
    candidatos = []
    revisados = 0
    primera = ultima = None
    inicio_scan = time.time()
    for ruta, _tamano, hid in listar_audios(raices):
        revisados += 1
        if revisados % AVISO_CADA == 0:
            print(f"  ...{revisados} archivos revisados, {len(candidatos)} en el rango "
                  f"({time.time() - inicio_scan:.0f}s)")
        try:
            _hid, hora, _origen = filenames.metadatos(ruta, hid)
        except OSError:
            continue
        # Se recuerda el rango de fechas que SI existe en disco, para poder
        # explicar un resultado vacio en vez de solo decir "0 audios".
        primera = hora if primera is None or hora < primera else primera
        ultima = hora if ultima is None or hora > ultima else ultima
        if desde <= hora < hasta:
            candidatos.append((ruta, hid))

    candidatos.sort()
    print(f"{revisados} archivo(s) revisados en {time.time() - inicio_scan:.0f}s, "
          f"{len(candidatos)} dentro del rango.")

    if not candidatos:
        if revisados == 0:
            print("\nNo se encontro ningun .wav bajo esa raiz. Revisa AUDIO_ROOT en "
                  "Monitor/.env: debe apuntar al ancestro comun de las carpetas de "
                  "los hidrofonos.")
        else:
            print(f"\nNingun audio cae en el rango pedido. Lo que SI hay en disco va "
                  f"del {primera:%Y-%m-%d %H:%M} al {ultima:%Y-%m-%d %H:%M}.")
            print("Ajusta --desde/--hasta a ese rango.")
        return

    if not args.reprocesar:
        try:
            ya = db.rutas_registradas()
        except Exception as e:
            raise SystemExit(f"No se pudo conectar a MySQL: {e}\n"
                             f"Revisa Monitor/.env y que hayas corrido schema.sql")
        antes = len(candidatos)
        # Misma grafia en los dos lados: `ya` viene normalizado desde la BD y
        # `r` viene de os.scandir, que hereda el separador de --raiz. Comparar
        # sin normalizar hacia que "C:/..." no reconociera lo guardado como
        # "C:\..." y se reinsertara todo duplicado (ver db.normalizar_ruta).
        candidatos = [(r, h) for r, h in candidatos if db.normalizar_ruta(r) not in ya]
        omitidos = antes - len(candidatos)
        if omitidos:
            print(f"{omitidos} ya estaban en la BD, se omiten (usa --reprocesar para rehacerlos).")

    if not candidatos:
        print("Nada que hacer.")
        return

    if args.simular:
        for r, _h in candidatos[:20]:
            print(f"  {r}")
        if len(candidatos) > 20:
            print(f"  ... y {len(candidatos)-20} mas")
        print(f"\n[simulacion] se procesarian {len(candidatos)} audio(s). Nada fue escrito.")
        return

    print("Cargando modelo (tarda unos segundos)...")
    clasificador = Clasificador(model_path=args.modelo)
    print(f"Modelo cargado: {clasificador.model_path}\n")

    total = len(candidatos)
    inicio = time.time()
    ok = fallos = 0

    # Una sola conexion para todo el lote: abrir una por archivo sobre miles de
    # clips agrega un handshake de MySQL por cada uno sin ninguna ganancia.
    with db.conexion() as conn:
        for i, (ruta, hid) in enumerate(candidatos, start=1):
            try:
                resultado = procesar_archivo(ruta, clasificador, hidrofono=hid, conn=conn)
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
