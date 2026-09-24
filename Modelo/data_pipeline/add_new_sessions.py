"""
Agrega a splits/{train,val,test}.csv los clips reales que estan en las
carpetas de clase pero en NINGUN CSV (sesiones recien etiquetadas), SIN
volver a sortear las sesiones que ya estaban.

Por que no split_dataset.py: ese script vuelve a repartir TODAS las sesiones
al azar. Val y test quedaron limpios tras la revision por escucha de sept-2026
y son la referencia contra la que se comparan las corridas (corrida 5 ep1:
FP critico val 6.6%, test 5.3%). Si se resortean, cambian de composicion y los
numeros dejan de ser comparables.

Reglas:
  - clip de un dia que YA esta en algun split -> va a ese mismo split (si
    fuera a otro habria fuga: mismo dia, mismo hidrofono, mismo fondo);
  - clip de un dia nuevo -> va a --nuevas (default train);
  - dia repartido en varios splits (el "salvavidas" por clip de
    eating_aireation con <3 sesiones) -> al split donde tiene mas clips, con
    aviso.

Por defecto es dry-run. Con --apply escribe y guarda <split>.csv.bak_<fecha>.

Uso (desde la raiz del repo):
    python data_pipeline/add_new_sessions.py
    python data_pipeline/add_new_sessions.py --apply
    python data_pipeline/add_new_sessions.py --nuevas val --solo 16_09_2026 --apply
"""
import os
import sys
import csv
import argparse
import datetime
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from config import SPLITS_DIR
from audio_io import list_class_wavs, hydrophone_id_from_path, session_key_from_path
from sync_splits_after_relabel import CLASS_LABELS, ROOT_DIR

SPLITS = ("train", "val", "test")


def leer(split):
    p = os.path.join(SPLITS_DIR, f"{split}.csv")
    with open(p, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        return p, r.fieldnames, list(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="escribe los CSV (por defecto solo muestra)")
    ap.add_argument("--nuevas", default="train", choices=SPLITS,
                    help="split de destino para los dias que no estan en ningun CSV (default train)")
    ap.add_argument("--solo", default="",
                    help="opcional: solo estos dias nuevos, separados por coma (ej. 16_09_2026,20_09_2026)")
    args = ap.parse_args()
    solo = {s.strip() for s in args.solo.split(",") if s.strip()}

    datos = {s: leer(s) for s in SPLITS}
    ya = {r["file"] for s in SPLITS for r in datos[s][2]}

    por_dia = defaultdict(Counter)
    for s in SPLITS:
        for r in datos[s][2]:
            por_dia[r["session"]][s] += 1
    destino_dia = {}
    for dia, c in por_dia.items():
        destino_dia[dia] = c.most_common(1)[0][0]
        if len(c) > 1:
            print(f"  [aviso] {dia} esta repartido en {dict(c)}; lo nuevo de ese dia va a {destino_dia[dia]}")

    nuevas = defaultdict(list)
    resumen = Counter()
    sin_fecha = 0
    for folder, label in CLASS_LABELS:
        for p in list_class_wavs(ROOT_DIR, folder):
            if p in ya:
                continue
            dia = session_key_from_path(p)
            if dia == "unknown_date":
                sin_fecha += 1
                continue
            if dia in destino_dia:
                split, tipo = destino_dia[dia], "dia existente"
            else:
                if solo and dia not in solo:
                    continue
                split, tipo = args.nuevas, "dia nuevo"
            nuevas[split].append({"file": p, "label": label, "hydrophone": hydrophone_id_from_path(p),
                                  "session": dia, "source": "real"})
            resumen[(split, dia, label, tipo)] += 1

    if sin_fecha:
        print(f"  [aviso] {sin_fecha} clip(s) sin fecha DD_MM_YYYY en el nombre: se omiten (revisa el nombre)")
    if not resumen:
        print("No hay clips nuevos fuera de los CSV.")
        return

    print(f"\n{'split':>5s}  {'dia':>10s}  {'clase':>16s}  {'n':>5s}  tipo")
    for (split, dia, label, tipo), n in sorted(resumen.items()):
        print(f"{split:>5s}  {dia:>10s}  {label:>16s}  {n:5d}  {tipo}")

    if not args.apply:
        print("\nDry-run. Repite con --apply para escribir los CSV.")
        return

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    for split, filas in nuevas.items():
        path, campos, rows = datos[split]
        os.replace(path, f"{path}.bak_{stamp}")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            w.writerows(rows + filas)
        print(f"{split}.csv: +{len(filas)} clips (copia en {path}.bak_{stamp})")
    print("\nAhora: python data_pipeline/build_aux_cache.py")


if __name__ == "__main__":
    main()
