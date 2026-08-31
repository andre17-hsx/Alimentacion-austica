"""
Barrido de BANDAS para el indice ratio_db: prueba muchas combinaciones de
(banda de clicks / banda de referencia) y reporta cual separa mejor, por
regimen de aireador.

Por que existe: CLICK_BAND_HZ=(3000,10000) se eligio al inicio del proyecto
mirando espectrogramas, nunca se optimizo. Al comparar tamanos de camaron
aparecio que el 60-72% de la energia del eating vive en 16-20kHz, muy por
encima del techo de 10kHz de la banda actual.

PERO ojo, medido en niveles ABSOLUTOS (no en porcentaje) sobre clips de
muestra, la zona alta se comporta distinto de lo que sugiere el porcentaje:

    grupo              12-14k   14-16k   16-18k   18-20k   20-22k
    Eating (grande)     -95.2    -97.4    -99.3   -101.1   -103.1
    Repose             -105.1   -105.5   -105.5    -98.5    -99.4

El eating baja monotonamente (señal real que se atenua con la frecuencia),
pero el reposo SUBE a partir de 18kHz -- eso parece ruido electronico o
artefacto cerca de Nyquist, no masticacion. En 16-18kHz el eating todavia
supera al reposo por ~6dB, pero en 18-20kHz se invierte. O sea que meter la
zona >18kHz en la banda de clicks probablemente RESTA separacion, aunque el
perfil porcentual sugiera lo contrario.

Por eso este barrido incluye bandas que cortan en 16k, en 18k y en 20k: que
los datos decidan donde esta el techo util, en vez de deducirlo de dos clips.

Uso (desde la raiz del repo):
    python data_pipeline/sweep_click_bands.py --limit 300
    python data_pipeline/sweep_click_bands.py --limit 300 --exclude-sessions 05_06_2026,06_06_2026,07_06_2026
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal

from config import ROOT_DIR, CLICK_BAND_HZ, REFERENCE_BAND_HZ
from audio_io import list_class_wavs, try_load_wav, sample_paths
from validate_intensity_index import auc, mejor_umbral, CLASES, filtrar_sesiones

BIN_HZ = 500.0
MAX_HZ = 22000.0
N_BINS = int(MAX_HZ / BIN_HZ)

# Rangos observados por el operador a oido y en espectrograma (2026-08-31):
#   aireacion: 700-4000 Hz
#   eating:    2000-10000 Hz, hasta 12000 cuando es muy fuerte
# De ahi salen dos zonas limpias que las candidatas de abajo intentan explotar:
#   4000-12000 = eating SIN aireador encima  -> numerador
#   700-2000   = aireador SIN eating encima  -> denominador
# El solape 2000-4000 es la zona ambigua; se prueban candidatas que lo incluyen y
# candidatas que lo evitan, para que el AUC decida si aporta o contamina.

# candidatas de banda de clicks (numerador), en Hz
NUMERADORES = [
    (3000, 8000), (3000, 10000), (3000, 12000), (3000, 16000), (3000, 18000),
    (5000, 12000), (5000, 16000), (5000, 18000), (5000, 20000),
    (8000, 16000), (8000, 18000), (12000, 18000), (16000, 20000),
    # --- observacion del operador: eating limpio arranca donde muere el aireador ---
    (4000, 10000), (4000, 12000), (4000, 13000), (4000, 16000),
    (3000, 13000),
    # --- incluyendo la zona de solape, solo viables con denominador <=2000 ---
    (2000, 10000), (2000, 12000),
]
# candidatas de banda de referencia (denominador), en Hz
DENOMINADORES = [
    (500, 1500), (700, 1500), (700, 2000), (700, 3000), (1000, 3000), (500, 3000),
    # --- observacion del operador: aireador puro (700-2000) y aireador completo ---
    (700, 4000), (1000, 4000), (2000, 4000),
]

BASE = (CLICK_BAND_HZ, REFERENCE_BAND_HZ)  # la configuracion actual


def binned_psd(x, sr):
    """Energia por bin de BIN_HZ, para poder sumar cualquier banda despues sin
    recalcular el espectro."""
    nperseg = min(4096, len(x))
    f, pxx = signal.welch(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    idx = np.clip((f / BIN_HZ).astype(int), 0, N_BINS - 1)
    return np.bincount(idx, weights=pxx, minlength=N_BINS)


def band_sum(bins, lo, hi):
    return float(np.sum(bins[int(lo / BIN_HZ):int(hi / BIN_HZ)]))


def ratio_db(bins, num, den):
    n = band_sum(bins, *num)
    d = band_sum(bins, *den)
    return 10 * np.log10((n + 1e-20) / (d + 1e-20))


def medir(folder, etiqueta, limit, excluir):
    paths = list_class_wavs(ROOT_DIR, folder)
    paths, n_excl = filtrar_sesiones(paths, excluir)
    if n_excl:
        print(f"  [{etiqueta}] {n_excl} excluido(s) por sesion")
    if limit:
        paths = sample_paths(paths, limit)
    total = len(paths)
    if total == 0:
        return []
    print(f"  midiendo {etiqueta} ({total} clips)...")
    step = max(1, total // 10)
    filas = []
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            filas.append((etiqueta, binned_psd(x - np.mean(x), sr)))
        if i % step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    return filas


def evaluar(filas, regimen, et_neg, et_pos, top):
    neg_bins = [b for e, b in filas if e == et_neg]
    pos_bins = [b for e, b in filas if e == et_pos]
    if not neg_bins or not pos_bins:
        print(f"\n--- {regimen}: falta una clase, se omite ---")
        return

    print(f"\n--- Regimen: {regimen}  ({et_neg} vs {et_pos}) ---")
    resultados = []
    for num in NUMERADORES:
        for den in DENOMINADORES:
            if num[0] < den[1]:
                continue  # bandas solapadas: el cociente pierde sentido
            neg = np.array([ratio_db(b, num, den) for b in neg_bins])
            pos = np.array([ratio_db(b, num, den) for b in pos_bins])
            a = auc(neg, pos)
            mm = mejor_umbral(neg, pos)
            resultados.append((a, num, den, mm[0] if mm else float("nan"),
                               mm[1] if mm else float("nan")))
    resultados.sort(reverse=True, key=lambda r: r[0])

    base_neg = np.array([ratio_db(b, *BASE) for b in neg_bins])
    base_pos = np.array([ratio_db(b, *BASE) for b in pos_bins])
    a_base = auc(base_neg, base_pos)

    print(f"  {'banda clicks':>16s} {'banda ref':>14s} {'AUC':>7s} {'umbral':>8s} {'bal.acc':>8s}")
    for a, num, den, t, bal in resultados[:top]:
        marca = ""
        if a > a_base + 0.01:
            marca = "  <<< mejor que la actual"
        print(f"  {f'{num[0]/1000:g}-{num[1]/1000:g}k':>16s} {f'{den[0]/1000:g}-{den[1]/1000:g}k':>14s} "
              f"{a:7.3f} {t:8.2f} {bal*100:7.1f}%{marca}")

    print(f"\n  Configuracion ACTUAL ({BASE[0][0]/1000:g}-{BASE[0][1]/1000:g}k / "
          f"{BASE[1][0]/1000:g}-{BASE[1][1]/1000:g}k): AUC={a_base:.3f}")
    mejor_a = resultados[0][0]
    if mejor_a > a_base + 0.01:
        print(f"  La mejor candidata gana {mejor_a - a_base:+.3f} de AUC sobre la actual.")
    else:
        print("  Ninguna candidata mejora de forma clara: la banda actual ya esta bien elegida.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--top", type=int, default=10, help="cuantas combinaciones mostrar por regimen")
    ap.add_argument("--exclude-sessions", default=None,
                     help="fechas separadas por coma a excluir, ej. 05_06_2026,06_06_2026")
    args = ap.parse_args()

    print(f"ROOT_DIR = {ROOT_DIR}")
    if args.exclude_sessions:
        print(f"Sesiones excluidas: {args.exclude_sessions}")
    print()

    filas = []
    for folder, etiqueta, _a, _e in CLASES:
        filas += medir(folder, etiqueta, args.limit, args.exclude_sessions)
    if not filas:
        raise SystemExit("No se midio ningun clip.")

    evaluar(filas, "aireador OFF", "repose", "eating", args.top)
    evaluar(filas, "aireador ON", "repose_aireation", "eating_aireation", args.top)

    print("\nSi una misma combinacion gana en AMBOS regimenes, cambiala en config.py")
    print("(CLICK_BAND_HZ y la banda de referencia) y vuelve a calibrar umbrales.")
    print("Si ganan combinaciones distintas por regimen, quedate con la que gane en ON,")
    print("que es el caso critico para el problema original de sobrealimentacion.")


if __name__ == "__main__":
    main()
