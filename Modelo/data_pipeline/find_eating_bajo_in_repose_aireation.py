"""
Busca tramos de EATING BAJO etiquetados como repose_aireation, sin usar el
modelo, para revisarlos por escucha antes de reentrenar.

Se agrego en sept-2026. Al escuchar los FP criticos de test/val salio que
05_06, parte de 12_06 y parte de 29_04 eran eating bajo (clics sueltos sobre
el aireador) etiquetado como repose_aireation, y se paso a eating_aireation.
Pero si train sigue teniendo tramos asi como reposo, la proxima corrida
aprende la frontera vieja y el error solo cambia de columna (paso: el FP
bajo de 18% a 15% y eating_aireation->repose_aireation subio de 56 a 144).
Buscarlo con el modelo no sirve: en train ya memorizo las etiquetas.

Usa click_rate_hz de splits/aux_cache.csv (clics por segundo en la banda de
clics; la auxiliar que mejor generalizo). No lee audio.

1. Referencia, de lo ya escuchado en val/test:
     - NEG: repose_aireation que quedo en val/test tras la revision.
     - POS: eating_aireation de las sesiones --ref (las que se reetiquetaron
       por eating bajo). Incluye clips de eating claro de esos dias, asi que
       la mediana POS es algo optimista.
   Umbral = percentil --pct de NEG (default 95): un clip por encima tiene mas
   clics que el 95% del reposo con aireador ya revisado.
2. En --splits (default train), por sesion de repose_aireation: % de clips
   sobre el umbral y RACHAS de --min-racha clips seguidos sobre el umbral
   (mismo hidrofono, sin huecos). Un clip suelto puede ser un golpe; una racha
   de minutos es lo que se escucho en 05_06.
3. Lista las rachas con hora de inicio/fin y la ruta del primer clip, para
   abrirlas en Audacity.

Uso (desde la raiz del repo, con la cache al dia):
    python data_pipeline/find_eating_bajo_in_repose_aireation.py
    python data_pipeline/find_eating_bajo_in_repose_aireation.py --pct 90 --min-racha 4
    python data_pipeline/find_eating_bajo_in_repose_aireation.py --splits train,val,test
"""
import os
import sys
import csv
import argparse
from collections import defaultdict

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "model"))

import numpy as np

from config import SPLITS_DIR
from temporal_metrics import build_sequences, timestamp_from_path

AUX_CACHE_PATH = os.path.join(SPLITS_DIR, "aux_cache.csv")


def leer_split(s):
    with open(os.path.join(SPLITS_DIR, f"{s}.csv"), newline="", encoding="utf-8") as fh:
        return [dict(r, split=s) for r in csv.DictReader(fh) if r.get("source", "real") == "real"]


def leer_click_rate():
    with open(AUX_CACHE_PATH, newline="", encoding="utf-8") as fh:
        return {r["file"]: float(r["click_rate_hz"]) for r in csv.DictReader(fh)}


def hora(path):
    ts = timestamp_from_path(path)
    return ts.strftime("%H:%M:%S") if ts else "??"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train", help="splits donde buscar (default train)")
    ap.add_argument("--ref", default="05_06_2026,12_06_2026,29_04_2026",
                    help="sesiones reetiquetadas por eating bajo, para la referencia POS")
    ap.add_argument("--pct", type=float, default=95, help="percentil de NEG usado como umbral (default 95)")
    ap.add_argument("--min-racha", type=int, default=3, help="clips seguidos sobre el umbral (default 3)")
    args = ap.parse_args()
    refs = {s.strip() for s in args.ref.split(",") if s.strip()}

    cr = leer_click_rate()
    todas = {s: leer_split(s) for s in ("train", "val", "test")}

    def valores(rows):
        v = [cr[r["file"]] for r in rows if r["file"] in cr]
        return np.array(v), len(rows) - len(v)

    # --- 1. referencia ---
    revisado = todas["val"] + todas["test"]
    neg, _ = valores([r for r in revisado if r["label"] == "repose_aireation"])
    pos, _ = valores([r for r in revisado if r["label"] == "eating_aireation" and r["session"] in refs])
    if len(neg) == 0:
        raise SystemExit("No hay repose_aireation de val/test en la cache: corre build_aux_cache.py")
    umbral = float(np.percentile(neg, args.pct))
    print("click_rate_hz (clics/s) de referencia, val+test ya revisados:")
    print(f"  NEG repose_aireation          n={len(neg):5d}  mediana={np.median(neg):6.2f}  p{args.pct:g}={umbral:6.2f}")
    if len(pos):
        print(f"  POS eating_aireation de --ref n={len(pos):5d}  mediana={np.median(pos):6.2f}  "
              f"% sobre umbral={100 * (pos >= umbral).mean():5.1f}%")
    else:
        print("  POS: sin clips de eating_aireation en las sesiones --ref")
    print(f"  umbral = {umbral:.2f} clics/s  (percentil {args.pct:g} de NEG)")
    if len(pos) and (pos >= umbral).mean() < 0.3:
        print("  [aviso] menos del 30% del eating bajo escuchado pasa el umbral: click_rate separa")
        print("          poco en este regimen; tomar la lista como orden de escucha, no como veredicto.")

    # --- 2. por sesion en los splits pedidos ---
    buscar = [s.strip() for s in args.splits.split(",") if s.strip()]
    rows = [r for s in buscar for r in todas[s] if r["label"] == "repose_aireation" and r["file"] in cr]
    if not rows:
        raise SystemExit("No hay clips de repose_aireation en esos splits (o faltan en la cache).")
    alto = np.array([cr[r["file"]] >= umbral for r in rows])

    secuencias, _ = build_sequences(rows)
    rachas = []  # (sesion, hidrofono, split, [indices])
    for seq in secuencias:
        actual = []
        for i in seq + [None]:
            if i is not None and alto[i]:
                actual.append(i)
                continue
            if len(actual) >= args.min_racha:
                r0 = rows[actual[0]]
                rachas.append((r0["session"], r0.get("hydrophone", ""), r0["split"], actual))
            actual = []

    por_sesion = defaultdict(list)
    for i, r in enumerate(rows):
        por_sesion[(r["split"], r["session"])].append(i)
    clips_en_racha = defaultdict(int)
    n_rachas = defaultdict(int)
    for ses, _, split, idx in rachas:
        clips_en_racha[(split, ses)] += len(idx)
        n_rachas[(split, ses)] += 1

    print(f"\nrepose_aireation en {','.join(buscar)}: {len(rows)} clips, "
          f"{int(alto.sum())} sobre el umbral, {sum(len(x[3]) for x in rachas)} en rachas de >= {args.min_racha}")
    print(f"\n  {'split':>5s}  {'sesion':>10s}  {'n':>4s}  {'med c/s':>7s}  {'% alto':>6s}  {'rachas':>6s}  {'en racha':>8s}")
    orden = sorted(por_sesion, key=lambda k: (-clips_en_racha[k], -alto[por_sesion[k]].mean()))
    for k in orden:
        idx = por_sesion[k]
        med = float(np.median([cr[rows[i]["file"]] for i in idx]))
        marca = "  <-- escuchar" if clips_en_racha[k] else ""
        print(f"  {k[0]:>5s}  {k[1]:>10s}  {len(idx):4d}  {med:7.2f}  {100 * alto[idx].mean():5.1f}%  "
              f"{n_rachas[k]:6d}  {clips_en_racha[k]:8d}{marca}")

    # --- 3. rachas para escuchar ---
    if rachas:
        print(f"\nRachas (de mas larga a mas corta):")
        for ses, hid, split, idx in sorted(rachas, key=lambda x: -len(x[3])):
            vals = [cr[rows[i]["file"]] for i in idx]
            print(f"\n  {split} {ses} hid {hid}  {hora(rows[idx[0]]['file'])} -> {hora(rows[idx[-1]]['file'])}  "
                  f"{len(idx)} clips  media {np.mean(vals):.2f} c/s")
            print(f"    {rows[idx[0]]['file']}")

    print("\nSi una racha tiene clics de alimentacion al escucharla, es el mismo caso que 05_06:")
    print("moverla a eating_aireation y correr sync_splits_after_relabel.py.")


if __name__ == "__main__":
    main()
