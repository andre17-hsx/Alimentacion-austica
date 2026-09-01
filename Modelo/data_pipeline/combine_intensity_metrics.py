"""
Busca la mejor combinacion de DOS metricas (regla AND) por regimen de aireador,
en vez de usar una sola.

Por que: en regimen ON, ratio_db y pct_active empatan en AUC (0.985 las dos)
pero DISCREPAN en los casos limite. Con los umbrales calibrados por separado:

    clip (21:xx, que el usuario juzgo como NO eating)   ratio_db    pct_active
    38test_03_08_2026 21_15_41                          -1.97 EAT    0.78% no
    38test_03_08_2026 21_16_12                          -2.25 EAT    0.32% no
    38test_03_08_2026 21_16_42                          -2.75 no     0.38% no

ratio_db sola falla en 2 de 3; pct_active sola acierta los 3 (y tambien los 8
clips de eating real confirmado). Exigir AMBAS condiciones deberia recuperar
esos casos sin perder los positivos verdaderos, porque cada metrica mira algo
distinto: ratio_db mira QUE BANDA domina el espectro, pct_active mira CUANTAS
ventanas del clip tienen actividad. Un fondo con aireacion fuerte puede empujar
el ratio sin tener densidad temporal de clicks.

El barrido de umbrales es exhaustivo sobre percentiles de los datos reales, asi
que si una de las dos metricas no aporta en un regimen (ej. pct_active con
aireador OFF, AUC 0.555), la busqueda simplemente le asigna un umbral permisivo
y la regla degenera a la otra metrica sola. No hay que decidirlo a mano.

Uso (desde la raiz del repo):
    python data_pipeline/combine_intensity_metrics.py --limit 300
    python data_pipeline/combine_intensity_metrics.py --out-csv combinacion.csv
"""
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import ROOT_DIR
from audio_io import list_class_wavs, try_load_wav, sample_paths
from feeding_intensity import intensity_from_array
from validate_intensity_index import auc, mejor_umbral, CLASES, filtrar_sesiones

N_GRID = 60  # candidatos de umbral por metrica (percentiles equiespaciados)


def medir(folder, etiqueta, limit, excluir_sesiones=None):
    paths = list_class_wavs(ROOT_DIR, folder)
    paths, n_excl = filtrar_sesiones(paths, excluir_sesiones)
    if n_excl:
        print(f"  [{etiqueta}] {n_excl} clip(s) excluido(s) por sesion")
    if limit:
        paths = sample_paths(paths, limit)
    total = len(paths)
    if total == 0:
        print(f"  [aviso] {folder}: 0 archivos")
        return []
    print(f"  midiendo {etiqueta} ({total} clips)...")
    step = max(1, total // 10)
    filas = []
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            m = intensity_from_array(x, sr)
            m["label"] = etiqueta
            m["file"] = p
            filas.append(m)
        if i % step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    return filas


def bal_acc(neg_mask_pred, pos_mask_pred):
    """Exactitud balanceada dadas las predicciones booleanas de cada grupo."""
    tp = float(np.mean(pos_mask_pred))
    fp = float(np.mean(neg_mask_pred))
    return (tp + (1 - fp)) / 2.0, fp, 1 - tp


def analizar(filas, regimen, et_neg, et_pos, m1="ratio_db", m2="pct_active"):
    print(f"\n=== Regimen: {regimen} ===")
    neg = [f for f in filas if f["label"] == et_neg]
    pos = [f for f in filas if f["label"] == et_pos]
    if not neg or not pos:
        print("  [aviso] falta una de las dos clases")
        return

    n1, p1 = np.array([f[m1] for f in neg]), np.array([f[m1] for f in pos])
    n2, p2 = np.array([f[m2] for f in neg]), np.array([f[m2] for f in pos])

    # --- referencia: cada metrica sola ---
    print("  Referencia (cada metrica por separado):")
    for nombre, nn, pp in ((m1, n1, p1), (m2, n2, p2)):
        a = auc(nn, pp)
        mm = mejor_umbral(nn, pp)
        if mm:
            t, b, fp, fn = mm
            print(f"    {nombre:12s} AUC={a:.3f}  umbral>={t:8.2f}  bal.acc={b*100:5.1f}%  "
                  f"FP={fp*100:5.1f}%  FN={fn*100:5.1f}%")

    # --- combinacion AND ---
    q = np.linspace(0, 100, N_GRID)
    cand1 = np.unique(np.percentile(np.concatenate([n1, p1]), q))
    cand2 = np.unique(np.percentile(np.concatenate([n2, p2]), q))

    mejor = None
    for t1 in cand1:
        neg_ok1, pos_ok1 = n1 >= t1, p1 >= t1
        for t2 in cand2:
            b, fp, fn = bal_acc(neg_ok1 & (n2 >= t2), pos_ok1 & (p2 >= t2))
            if mejor is None or b > mejor[0]:
                mejor = (b, fp, fn, float(t1), float(t2))

    b, fp, fn, t1, t2 = mejor
    print(f"\n  Mejor por exactitud balanceada:  {m1} >= {t1:.2f}   Y   {m2} >= {t2:.2f}")
    print(f"    bal.acc={b*100:5.1f}%   falsos positivos={fp*100:5.1f}%   falsos negativos={fn*100:5.1f}%")

    solo_mejor = max(
        (mejor_umbral(n1, p1) or (0, 0, 0, 0))[1],
        (mejor_umbral(n2, p2) or (0, 0, 0, 0))[1],
    )
    delta = (b - solo_mejor) * 100
    if delta > 0.5:
        print(f"    Mejora {delta:+.1f} puntos sobre la mejor metrica sola -- la combinacion aporta.")
    else:
        print(f"    Cambio {delta:+.1f} puntos sobre la mejor metrica sola -- aqui la combinacion")
        print(f"    NO aporta; usa la metrica sola, es mas simple de mantener y explicar.")

    # --- puntos de operacion con falsos positivos acotados ---
    #
    # La exactitud balanceada trata por igual los dos errores, y en alimentacion
    # NO lo son. Un falso positivo hace que el lazo crea que el camaron sigue
    # comiendo -> sigue alimentando -> SOBREALIMENTACION, que es justo el fallo
    # que origino este proyecto. Un falso negativo solo hace que lance tarde o
    # concluya saciedad antes: mucho menos costoso y recuperable en el siguiente
    # ciclo. Por eso el umbral operativo se elige acotando FP, no maximizando
    # bal.acc.
    print("\n  Puntos de operacion acotando falsos positivos (recomendado para el lazo):")
    print(f"    {'FP max':>7s} {'FP real':>8s} {'FN':>7s} {'deteccion':>10s}  {m1:>10s}  {m2:>10s}")
    for fp_max in (0.01, 0.02, 0.05, 0.10):
        elegido = None
        for t1c in cand1:
            neg_ok1, pos_ok1 = n1 >= t1c, p1 >= t1c
            for t2c in cand2:
                fp_c = float(np.mean(neg_ok1 & (n2 >= t2c)))
                if fp_c > fp_max:
                    continue
                tp_c = float(np.mean(pos_ok1 & (p2 >= t2c)))
                if elegido is None or tp_c > elegido[0]:
                    elegido = (tp_c, fp_c, float(t1c), float(t2c))
        if elegido is None:
            print(f"    {fp_max*100:6.0f}%  (no alcanzable con estas metricas)")
        else:
            tp_c, fp_c, t1c, t2c = elegido
            print(f"    {fp_max*100:6.0f}% {fp_c*100:7.1f}% {(1-tp_c)*100:6.1f}% {tp_c*100:9.1f}%  "
                  f"{t1c:10.2f}  {t2c:10.2f}")
    print("    Elige la fila cuyo FP toleres: 'deteccion' es cuanto eating real captarias ahi.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="maximo de clips por clase")
    ap.add_argument("--out-csv", default=None, help="guarda las metricas por clip")
    ap.add_argument("--exclude-sessions", default=None,
                     help="fechas separadas por coma a excluir, ej. 05_06_2026,06_06_2026. "
                          "Para probar si una sesion sospechosa contamina la calibracion, "
                          "SIN mover ni borrar archivos")
    ap.add_argument("--m1", default="ratio_db", help="primera metrica a combinar (default ratio_db)")
    ap.add_argument("--m2", default="pct_active",
                     help="segunda metrica a combinar (default pct_active). Ej. --m2 click_rate_hz "
                          "para probar la cuenta de clicks discretos en vez de % de tiempo activo "
                          "(mas robusta si algo contamina REFERENCE_BAND_HZ -- ver docstring de "
                          "feeding_intensity.intensity_from_array)")
    args = ap.parse_args()

    print(f"ROOT_DIR = {ROOT_DIR}")
    if args.exclude_sessions:
        print(f"Sesiones excluidas: {args.exclude_sessions}")
    print()
    filas = []
    for folder, etiqueta, _a, _e in CLASES:
        filas += medir(folder, etiqueta, args.limit, args.exclude_sessions)
    if not filas:
        raise SystemExit("No se midio ningun clip. Revisa ROOT_DIR y los nombres de clase.")

    analizar(filas, "aireador OFF", "repose", "eating", m1=args.m1, m2=args.m2)
    analizar(filas, "aireador ON", "repose_aireation", "eating_aireation", m1=args.m1, m2=args.m2)

    print("\nLos umbrales que salgan aqui son los que deberia usar el lazo de control,")
    print("aplicando el par correspondiente al regimen que detecte el aireador.")

    if args.out_csv:
        campos = ["file", "label", "ratio_db", "pct_active", "click_rate_hz",
                  "click_regularity_cv", "prominence_db", "floor_db"]
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            for f in filas:
                w.writerow({k: f.get(k) for k in campos})
        print(f"\nMetricas por clip guardadas en {args.out_csv}")


if __name__ == "__main__":
    main()
