"""
Mueve clips mal etiquetados desde la clase de reposo hacia
<CLASS_EATING>/baby_shrimp/, aplicando criterios CONSERVADORES: solo los que
son claramente eating, no todos los sospechosos.

Contexto: la auditoria del indice encontro sesiones de junio etiquetadas como
reposo que puntuaban como eating (05_06_2026 con ratio_db medio +7.95, mas alto
que la media de toda la clase eating). Excluirlas de la calibracion subio la
deteccion del regimen OFF de 5.4% a 80.9% con 1% de falsos positivos -- 15x.
El usuario confirmo despues, con LOGS DE LANZAMIENTO y horarios de alimentacion
(9am-10pm), que efectivamente hubo alimentacion en esas fechas, y que a oido se
escucha masticacion debil (camaron pequeno). O sea: estan mal etiquetados, no
son datos malos, y corresponden a camaron pequeno.

TRES FILTROS EN CADENA, todos deben cumplirse:

  1. SESION: solo las fechas que pases explicitamente en --sessions. No hay
     default: hay que nombrarlas a proposito.
  2. HORARIO: solo clips grabados dentro de la ventana de alimentacion
     (--hour-from/--hour-to, default 9-22 segun los logs). Un clip de
     madrugada en una sesion sospechosa NO se mueve, porque a esa hora no se
     estaba alimentando y por tanto no puede ser eating.
  3. INTENSIDAD: el clip debe verse al menos tan "eating" como un clip TIPICO
     de la clase eating ya confirmada -- es decir, superar el percentil
     --percentile (default 50, la mediana) de ratio_db Y de pct_active de esa
     clase. La vara se calcula de tus datos reales, no es un numero inventado.
     Comparar contra la MEDIANA y no contra el umbral optimo es lo que hace
     esto conservador: un clip que apenas pasa el umbral de decision NO se
     mueve, solo se mueven los que parecen eating de pleno derecho.

Por defecto es DRY-RUN. Con --apply mueve de verdad y deja un CSV con todo lo
movido (origen y destino) para poder revertirlo a mano si hiciera falta.

Uso (desde la raiz del repo):
    python data_pipeline/relabel_repose_to_baby_eating.py --sessions 05_06_2026
    python data_pipeline/relabel_repose_to_baby_eating.py --sessions 05_06_2026 --apply
    python data_pipeline/relabel_repose_to_baby_eating.py --sessions 05_06_2026,06_06_2026 --percentile 60
"""
import os
import re
import sys
import csv
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import ROOT_DIR, CLASS_REPOSE, CLASS_EATING
from audio_io import list_class_wavs, try_load_wav, session_key_from_path, is_baby_shrimp, sample_paths
from feeding_intensity import intensity_from_array

HOUR_RE = re.compile(r"\d{2}_\d{2}_\d{4}\s+(\d{2})_\d{2}_\d{2}")


def hora_from_path(path):
    """Hora de grabacion (0-23) leida del nombre del archivo. None si no matchea."""
    m = HOUR_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def vara_de_eating(percentil, limit):
    """Calcula la vara a superar a partir de la clase eating ya confirmada.
    Se excluye baby_shrimp del calculo: la vara debe representar el eating
    'de pleno derecho', y mezclar camaron pequeno la bajaria justo en el caso
    que estamos tratando de decidir."""
    paths = [p for p in list_class_wavs(ROOT_DIR, CLASS_EATING) if not is_baby_shrimp(p)]
    if limit:
        paths = sample_paths(paths, limit)
    if not paths:
        raise SystemExit(f"No hay clips de referencia en {CLASS_EATING} (sin baby_shrimp)")
    print(f"Calculando la vara con {len(paths)} clips de {CLASS_EATING} (excluyendo baby_shrimp)...")
    step = max(1, len(paths) // 10)
    ratios, pcts = [], []
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            m = intensity_from_array(x, sr)
            ratios.append(m["ratio_db"])
            pcts.append(m["pct_active"])
        if i % step == 0 or i == len(paths):
            print(f"  [{i}/{len(paths)}] {100*i/len(paths):.0f}%")
    vr = float(np.percentile(ratios, percentil))
    vp = float(np.percentile(pcts, percentil))
    print(f"\nVara (percentil {percentil} de la clase eating): "
          f"ratio_db >= {vr:.2f}  Y  pct_active >= {vp:.2f}%\n")
    return vr, vp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True,
                     help="fechas a revisar, separadas por coma. Obligatorio y sin default: "
                          "hay que nombrarlas a proposito. Ej: 05_06_2026,06_06_2026")
    ap.add_argument("--hour-from", type=int, default=9,
                     help="hora inicial de la ventana de alimentacion (default 9)")
    ap.add_argument("--hour-to", type=int, default=22,
                     help="hora final inclusive de la ventana de alimentacion (default 22)")
    ap.add_argument("--percentile", type=int, default=50,
                     help="percentil de la clase eating que hay que superar (default 50 = mediana). "
                          "Subelo para ser aun mas conservador")
    ap.add_argument("--limit-reference", type=int, default=400,
                     help="cuantos clips de eating usar para calcular la vara")
    ap.add_argument("--apply", action="store_true", help="mueve de verdad (por defecto es dry-run)")
    args = ap.parse_args()

    sesiones = {s.strip() for s in args.sessions.split(",") if s.strip()}
    vara_ratio, vara_pct = vara_de_eating(args.percentile, args.limit_reference)

    paths = list_class_wavs(ROOT_DIR, CLASS_REPOSE)
    candidatos = [p for p in paths if session_key_from_path(p) in sesiones]
    print(f"Filtro 1 (sesion): {len(candidatos)} de {len(paths)} clips de {CLASS_REPOSE}")

    en_horario = []
    for p in candidatos:
        h = hora_from_path(p)
        if h is not None and args.hour_from <= h <= args.hour_to:
            en_horario.append(p)
    print(f"Filtro 2 (horario {args.hour_from}:00-{args.hour_to}:59): {len(en_horario)} clips")

    if not en_horario:
        print("\nNada que mover.")
        return

    print(f"\nFiltro 3 (intensidad): midiendo {len(en_horario)} clips...")
    step = max(1, len(en_horario) // 10)
    seleccionados, descartados = [], []
    for i, p in enumerate(en_horario, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            m = intensity_from_array(x, sr)
            if m["ratio_db"] >= vara_ratio and m["pct_active"] >= vara_pct:
                seleccionados.append((p, m["ratio_db"], m["pct_active"]))
            else:
                descartados.append((p, m["ratio_db"], m["pct_active"]))
        if i % step == 0 or i == len(en_horario):
            print(f"  [{i}/{len(en_horario)}] {100*i/len(en_horario):.0f}%")

    print(f"\nResultado del embudo:")
    print(f"  {len(candidatos):5d} clips en las sesiones indicadas")
    print(f"  {len(en_horario):5d} dentro del horario de alimentacion")
    print(f"  {len(seleccionados):5d} superan la vara de intensidad  <- estos se moverian")
    print(f"  {len(descartados):5d} se quedan donde estan (no son claramente eating)")

    if not seleccionados:
        print("\nNingun clip supera los tres filtros. Si crees que deberia haberlos, baja")
        print("--percentile (menos conservador) y vuelve a revisar el dry-run.")
        return

    destino_dir = os.path.join(ROOT_DIR, CLASS_EATING, "baby_shrimp")
    print(f"\n{'[APLICANDO]' if args.apply else '[DRY-RUN, no se mueve nada]'} destino: {destino_dir}\n")
    print(f"  {'ratio_db':>9s} {'pct_active':>11s}  archivo")
    for p, rd, pa in sorted(seleccionados, key=lambda r: -r[1])[:20]:
        print(f"  {rd:9.2f} {pa:10.2f}%  {os.path.basename(p)}")
    if len(seleccionados) > 20:
        print(f"  ... y {len(seleccionados)-20} mas")

    if not args.apply:
        print("\nEsto fue un dry-run. Revisa la lista y corre con --apply para mover de verdad.")
        return

    os.makedirs(destino_dir, exist_ok=True)
    log_path = os.path.join(ROOT_DIR, "relabel_repose_to_baby_eating_log.csv")
    movidos = 0
    with open(log_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["origen", "destino", "ratio_db", "pct_active"])
        for p, rd, pa in seleccionados:
            dest = os.path.join(destino_dir, os.path.basename(p))
            if os.path.exists(dest):
                print(f"  [aviso] ya existe en destino, se omite: {os.path.basename(p)}")
                continue
            shutil.move(p, dest)
            w.writerow([p, dest, f"{rd:.4f}", f"{pa:.4f}"])
            movidos += 1

    print(f"\nListo. {movidos} archivo(s) movido(s) a {destino_dir}")
    print(f"Registro de lo movido (origen -> destino) en: {log_path}")
    print("Ese CSV permite revertir a mano si hiciera falta.")
    print("\nSiguiente paso: vuelve a correr split_dataset.py y la calibracion, porque")
    print("el dataset cambio.")


if __name__ == "__main__":
    main()
