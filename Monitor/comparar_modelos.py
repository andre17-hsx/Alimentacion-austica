"""
Corre un modelo sobre clips YA registrados en `detecciones` y guarda lo que dijo,
para poder ponerlo lado a lado con otro modelo en la pantalla /comparacion.

Uso:
    python comparar_modelos.py --modelo ../Modelo/trained_model/best_model.keras --dia 2026-06-12
    python comparar_modelos.py --modelo C:/modelos/candidato.keras --nombre candidato --dia 2026-06-12
    python comparar_modelos.py --modelo ... --desde 2026-06-10 --hasta 2026-06-14 --hidrofono 44
    python comparar_modelos.py --modelo ... --dia 2026-06-12 --simular
    python comparar_modelos.py --modelo C:/.../ml_artifacts/focusrite --nombre produccion-focusrite --dia 2026-06-12

Si --modelo es una CARPETA con model_config.json se trata como el modelo de
produccion (ver predict_produccion.py): se reproduce su preprocesamiento y la
clasificacion es su argmax, no nuestros umbrales.

Se corre UNA VEZ POR MODELO. Para comparar dos, se corre dos veces con --modelo
distinto; las dos tandas se acumulan en el mismo CSV y la pantalla las cruza por
clip.

Por que parte de `detecciones` y no del disco: para comparar hace falta que los
dos modelos vean EXACTAMENTE los mismos clips. La tabla ya define ese conjunto
(y ya trae hidrofono y hora de grabacion resueltos), asi que tomarla como lista
de trabajo elimina la posibilidad de que un modelo se evalue sobre 147 clips y
el otro sobre 132 y la comparacion no signifique nada.

Corolario: un clip que no este en la BD no entra. Si falta un dia, primero
    python backfill.py --desde ... --hasta ...

Va en DIFERIDO a proposito, no dentro del watcher: el servidor tiene 4 nucleos
compartidos con la VM de produccion (ver TF_MAX_CPU_THREADS) y clasificar cada
clip dos veces en vivo le quitaria CPU a lo que si es operativo. La comparacion
no necesita ser en tiempo real.
"""
import argparse
import os
import time

import comparaciones
import db
import rangos
from clasificacion import clasificar
from monitor_config import HIDROFONOS
from predict import Clasificador, ErrorDeAudio
from predict_produccion import ClasificadorProduccion, es_carpeta_de_produccion


def nombre_del_modelo(ruta, explicito):
    """Etiqueta con la que este modelo aparece en el CSV y en la pantalla.

    Por defecto el nombre del archivo sin extension. Se permite --nombre porque
    dos checkpoints distintos pueden llamarse los dos best_model.keras (es el
    nombre que escribe train.py), y si colisionan el CSV los tomaria por el mismo
    modelo y machacaria las filas del primero."""
    if explicito:
        return explicito.strip()
    return os.path.splitext(os.path.basename(ruta))[0]


def main():
    ap = argparse.ArgumentParser(
        description="Clasifica con un modelo los clips ya registrados en la BD, "
                    "para compararlo con otro en la pantalla /comparacion.")
    ap.add_argument("--modelo", required=True,
                    help="ruta del .keras a evaluar, o carpeta de artefactos del modelo de produccion")
    ap.add_argument("--nombre", default=None,
                    help="como llamarlo en la pantalla (por defecto, el nombre del archivo)")
    rangos.agregar_argumentos(ap)
    ap.add_argument("--hidrofono", choices=HIDROFONOS, default=None,
                    help="limitar a un hidrofono (por defecto, los dos)")
    ap.add_argument("--limite", type=int, default=None,
                    help="tope de clips a evaluar, para una prueba rapida")
    ap.add_argument("--rehacer", action="store_true",
                    help="volver a evaluar los clips que este modelo ya tiene en el CSV")
    ap.add_argument("--simular", action="store_true",
                    help="decir cuantos clips se evaluarian, sin cargar el modelo ni escribir")
    args = ap.parse_args()

    if not os.path.exists(args.modelo):
        raise SystemExit(f"No existe el modelo en {args.modelo}")

    modelo = nombre_del_modelo(args.modelo, args.nombre)
    desde, hasta, descripcion = rangos.desde_args(args)

    print(f"Modelo:    {args.modelo}")
    print(f"Se guarda como: {modelo}")
    print(f"Rango:     {descripcion}")
    print(f"Hidrofono: {args.hidrofono or 'los dos'}")

    try:
        filas = db.listar_detecciones(
            hidrofono=args.hidrofono, desde=desde, hasta=hasta,
            limite=args.limite or 10_000_000)
    except Exception as e:
        raise SystemExit(f"No se pudo conectar a MySQL: {e}\n"
                         f"Revisa Monitor/.env y que hayas corrido schema.sql")

    # Solo clips que se clasificaron bien en su momento: un wav corrupto lo va a
    # ser para los dos modelos y solo ensucia la comparacion con filas de error.
    filas = [f for f in filas if f["estado"] == "ok"]
    if not filas:
        raise SystemExit("No hay clips en la BD para ese rango. Si el dia no esta "
                         "cargado todavia:\n    python backfill.py --desde ... --hasta ...")

    ya_hechas = {f["ruta"] for f in comparaciones.leer() if f["modelo"] == modelo}
    if not args.rehacer and ya_hechas:
        antes = len(filas)
        filas = [f for f in filas if db.normalizar_ruta(f["ruta"]) not in ya_hechas]
        omitidos = antes - len(filas)
        if omitidos:
            print(f"{omitidos} clip(s) ya evaluados con este modelo, se omiten "
                  f"(usa --rehacer para repetirlos).")

    if not filas:
        print("Nada que hacer.")
        return

    total = len(filas)
    if args.simular:
        print(f"\n[simulacion] se evaluarian {total} clip(s). Nada fue escrito.")
        return

    print(f"\n{total} clip(s) por evaluar. Cargando modelo (tarda unos segundos)...")
    if es_carpeta_de_produccion(args.modelo):
        clf = ClasificadorProduccion(args.modelo)
        print("Modelo cargado (produccion: front-end propio, etiqueta por argmax).\n")
    else:
        clf = Clasificador(model_path=args.modelo)
        print("Modelo cargado.\n")

    nuevas = []
    inicio = time.time()
    fallos = 0
    for i, f in enumerate(filas, start=1):
        try:
            r = clf.predecir(f["ruta"])
        except (ErrorDeAudio, FileNotFoundError, OSError) as e:
            # El clip esta en la BD pero el wav ya no se puede leer (se movio,
            # se borro, se corrompio). Se omite: una fila para un modelo y no
            # para el otro solo produciria un hueco raro en la pantalla.
            fallos += 1
            print(f"[omitido] {f['archivo']}: {e}")
            continue

        nuevas.append({
            "deteccion_id": f["id"],
            "ruta": db.normalizar_ruta(f["ruta"]),
            "archivo": f["archivo"],
            "hidrofono": f["hidrofono"],
            "hora_grabacion": f["hora_grabacion"],
            "modelo": modelo,
            "conf_eating": r["p_eating"],
            "conf_aireacion": r["p_aireador"],
            # El modelo de produccion trae su etiqueta (argmax); el nuestro se
            # cruza con los umbrales de monitor_config.
            "clasificacion": r.get("clase") or clasificar(r["p_aireador"], r["p_eating"]),
        })

        if i % 10 == 0 or i == total:
            transcurrido = time.time() - inicio
            ritmo = transcurrido / i
            print(f"  [{i}/{total}] {100*i/total:.0f}%  {ritmo:.1f}s/clip  "
                  f"faltan ~{ritmo*(total-i)/60:.1f} min")

        # Volcado periodico: una tanda de miles de clips que se corta a mitad no
        # deberia perder todo el trabajo. guardar() mezcla por (ruta, modelo),
        # asi que reescribir con lo acumulado no duplica nada.
        if i % 100 == 0:
            comparaciones.guardar(nuevas)

    escritas = comparaciones.guardar(nuevas)
    print(f"\nListo: {len(nuevas)} prediccion(es) guardadas como '{modelo}', "
          f"{fallos} omitida(s), en {(time.time()-inicio)/60:.1f} min.")
    print(f"El CSV tiene ahora {escritas} fila(s) en total "
          f"({', '.join(comparaciones.modelos()) or 'ninguno'}).")
    print("Miralo en el dashboard: pestana 'Comparar modelos'.")


if __name__ == "__main__":
    main()
