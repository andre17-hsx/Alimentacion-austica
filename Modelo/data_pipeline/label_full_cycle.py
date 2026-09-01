"""
Auto-etiqueta los clips de una TANDA completa (desde eating 100% hasta reposo)
usando el indice de intensidad ya calibrado, y los copia a las carpetas de clase
del dataset -- para darle al clasificador lo que hoy no tiene: ejemplos reales
de la fase de DECLIVE, no solo los dos extremos.

POR QUE ESTO ATACA EL PROBLEMA DE RAIZ:

trace_feeding_session.py confirmo, sobre los dos ciclos completos reales, que
prob_eating del modelo se queda pegado en 0.99-1.00 durante TODA la tanda,
incluido el punto exacto donde el usuario, escuchando, marco el relanzamiento.
No es un bug de arquitectura: la clase 'eating' de entrenamiento se curo a
proposito para contener SOLO el tramo 100% (ver docstring de
trace_feeding_session.py). El modelo aprendio una frontera entre dos modos bien
separados con un hueco enorme en el medio, y por eso su sigmoide satura --
nunca tuvo que decidir nada DENTRO de ese hueco.

La arreglo correcto no es de arquitectura, es de datos: darle al modelo
ejemplos reales con la frontera puesta donde corresponde. Este script hace eso,
apoyandose en el indice de intensidad ya validado (INTENSITY_SCALE_ANCHORS +
INTENSITY_RELAUNCH_PCT en config.py, calibrados contra el juicio real del
usuario en los dos regimenes -- ver commit "Calibra el umbral de relanzamiento
con los dos ciclos completos").

COMO ETIQUETA: recorre la tanda en orden cronologico, calcula intensidad_pct
por clip, y encuentra el primer clip que cae por debajo de
INTENSITY_RELAUNCH_PCT. Todo lo anterior a ese punto (menos un margen) se
etiqueta eating/eating_aireation; todo lo posterior (mas el margen) se etiqueta
repose/repose_aireation. La ZONA AMBIGUA alrededor del cruce (--margin clips a
cada lado, default 1) se descarta: es la parte menos confiable para etiquetar
automaticamente, y conservador aqui importa mas que aprovechar cada clip.

Por defecto es DRY-RUN (solo imprime el plan). Con --apply copia los archivos
(no mueve: los originales quedan intactos) a las carpetas de clase bajo
config.ROOT_DIR.

ADVERTENCIA DE MUESTRA: dos tandas completas son un punto de partida, no una
solucion. Para que el modelo generalice el concepto (no solo memorice estas
dos sesiones), hacen falta MAS tandas completas, de distintos dias e
idealmente distintos tamanos de camaron. Cuantas mas tandas, mejor esta tecnica
funciona.

Uso (desde la raiz del repo):
    python data_pipeline/label_full_cycle.py --dir "C:\\ruta\\a\\ciclo" --aireador-on
    python data_pipeline/label_full_cycle.py --dir "C:\\ruta\\a\\ciclo sin aireacion"
    python data_pipeline/label_full_cycle.py --dir "..." --aireador-on --apply
"""
import os
import sys
import glob
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from audio_io import try_load_wav
from feeding_intensity import intensity_from_array, intensidad_pct
from trace_feeding_session import timestamp_from_path
from config import (
    ROOT_DIR, CLASS_EATING, CLASS_REPOSE, CLASS_REPOSE_AIREATION,
    CLASS_EATING_AIREATION_REAL, INTENSITY_RELAUNCH_PCT,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="carpeta con los clips de UNA tanda completa")
    ap.add_argument("--aireador-on", action="store_true",
                     help="la tanda se grabo con aireacion encendida")
    ap.add_argument("--margin", type=int, default=1,
                     help="clips a descartar a cada lado del cruce, zona ambigua (default 1)")
    ap.add_argument("--apply", action="store_true", help="copia de verdad (por defecto es dry-run)")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.dir, "*.wav")), key=timestamp_from_path)
    if not paths:
        raise SystemExit(f"No se encontraron .wav en {args.dir}")

    print(f"Tanda: {len(paths)} clips de {args.dir}")
    print(f"Regimen: aireador {'ON' if args.aireador_on else 'OFF'}")
    print(f"Umbral de relanzamiento: {INTENSITY_RELAUNCH_PCT}% de intensidad\n")

    filas = []
    for p in paths:
        x, sr = try_load_wav(p)
        if x is None:
            print(f"  [aviso] no se pudo leer {os.path.basename(p)}, se omite")
            continue
        m = intensity_from_array(x, sr)
        pct = intensidad_pct(m, aireador_on=args.aireador_on)
        filas.append((p, pct))

    # primer clip que cruza el umbral hacia abajo
    cruce = next((i for i, (_, pct) in enumerate(filas) if pct <= INTENSITY_RELAUNCH_PCT), None)
    if cruce is None:
        raise SystemExit("Ningun clip cae por debajo del umbral -- la tanda no llega a completarse "
                          "(o el regimen declarado con --aireador-on no es el correcto). No se etiqueta nada.")

    lo = max(0, cruce - args.margin)
    hi = min(len(filas), cruce + args.margin + 1)

    clase_eating = CLASS_EATING_AIREATION_REAL if args.aireador_on else CLASS_EATING
    clase_repose = CLASS_REPOSE_AIREATION if args.aireador_on else CLASS_REPOSE

    print(f"{'#':>3s}  {'hora':>8s}  {'intensidad':>10s}  decision")
    eating_paths, repose_paths, descartados = [], [], []
    for i, (p, pct) in enumerate(filas):
        ts = timestamp_from_path(p)
        hora = ts.strftime("%H:%M:%S") if ts else "??:??:??"
        if lo <= i < hi:
            decision = "DESCARTADO (zona ambigua del cruce)"
            descartados.append(p)
        elif i < cruce:
            decision = f"-> {clase_eating}"
            eating_paths.append(p)
        else:
            decision = f"-> {clase_repose}"
            repose_paths.append(p)
        marca = " <-- cruce" if i == cruce else ""
        print(f"{i+1:3d}  {hora}  {pct:9.1f}%  {decision}{marca}")

    print(f"\nResumen: {len(eating_paths)} a {clase_eating}, {len(repose_paths)} a {clase_repose}, "
          f"{len(descartados)} descartados (zona ambigua)")

    if not args.apply:
        print("\n[DRY-RUN] nada se copio. Revisa el plan de arriba; si se ve bien, repite con --apply.")
        return

    dest_eating = os.path.join(ROOT_DIR, clase_eating)
    dest_repose = os.path.join(ROOT_DIR, clase_repose)
    os.makedirs(dest_eating, exist_ok=True)
    os.makedirs(dest_repose, exist_ok=True)

    print(f"\n[APLICANDO] copiando a {dest_eating} y {dest_repose}...")
    for p in eating_paths:
        shutil.copy2(p, os.path.join(dest_eating, os.path.basename(p)))
    for p in repose_paths:
        shutil.copy2(p, os.path.join(dest_repose, os.path.basename(p)))
    print(f"Listo: {len(eating_paths) + len(repose_paths)} clips copiados "
          f"({len(descartados)} de la zona ambigua quedaron fuera a proposito).")
    print("\nSiguiente paso: python data_pipeline/split_dataset.py, luego reentrenar.")


if __name__ == "__main__":
    main()
