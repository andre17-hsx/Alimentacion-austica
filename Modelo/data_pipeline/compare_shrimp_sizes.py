"""
Compara acusticamente el eating de camaron pequeno contra el de camaron grande,
para decidir si pueden compartir la misma banda y los mismos umbrales o si hay
que tratarlos como regimenes distintos (igual que se hizo con aireador ON/OFF).

Por que existe: al auditar el indice aparecieron sesiones de junio etiquetadas
como reposo que puntuaban como eating (05_06_2026 con media +7.95, MAS alta que
la media de toda la clase eating, +4.63). Al escucharlas, el usuario reporto que
si oye masticacion, pero mucho mas debil -- y que en esas fechas el camaron era
pequeno, al punto de que a el mismo le cuesta distinguirlo. El dataset ya
reconoce la distincion: ultramix_eating tiene una subcarpeta baby_shrimp.

Preguntas que responde este script:
  1. El click del camaron pequeno, vive en la MISMA banda que el del grande?
     Si vive mas arriba en frecuencia (plausible: estructuras mas pequenas
     resuenan mas alto), entonces CLICK_BAND_HZ=(3000,10000) puede estar mal
     centrada para el pequeno, y por eso se mide peor.
  2. Los umbrales calibrados sobre camaron grande, funcionan para el pequeno?
  3. Y al reves: incluir camaron pequeno en la calibracion, degrada el caso
     del grande (que hoy si se distingue con claridad)?

Uso (desde la raiz del repo):
    python data_pipeline/compare_shrimp_sizes.py --limit 200
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal

from config import ROOT_DIR, CLASS_EATING, CLASS_REPOSE
from audio_io import list_class_wavs, try_load_wav, is_baby_shrimp, sample_paths
from feeding_intensity import intensity_from_array
from validate_intensity_index import auc, mejor_umbral

# bandas para ver DONDE vive la energia del click segun el tamano
BANDAS = [(700, 1500), (1500, 3000), (3000, 5000), (5000, 8000),
          (8000, 12000), (12000, 16000), (16000, 20000)]


def perfil(x, sr):
    """% de energia en cada banda, para ubicar donde esta el click."""
    nperseg = min(4096, len(x))
    f, pxx = signal.welch(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    total = float(np.sum(pxx[(f >= 700) & (f < 20000)])) + 1e-20
    return [100.0 * float(np.sum(pxx[(f >= lo) & (f < hi)])) / total for lo, hi in BANDAS]


def medir(paths, nombre, limit):
    if limit:
        paths = sample_paths(paths, limit)
    total = len(paths)
    if total == 0:
        print(f"  [aviso] {nombre}: 0 archivos")
        return []
    print(f"  midiendo {nombre} ({total} clips)...")
    step = max(1, total // 10)
    filas = []
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            m = intensity_from_array(x, sr)
            m["perfil"] = perfil(x - np.mean(x), sr)
            filas.append(m)
        if i % step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200, help="maximo de clips por grupo")
    args = ap.parse_args()

    eating = list_class_wavs(ROOT_DIR, CLASS_EATING)
    grande = [p for p in eating if not is_baby_shrimp(p)]
    bebe = [p for p in eating if is_baby_shrimp(p)]
    reposo = list_class_wavs(ROOT_DIR, CLASS_REPOSE)

    print(f"ROOT_DIR = {ROOT_DIR}")
    print(f"eating camaron grande: {len(grande)} clips")
    print(f"eating camaron pequeno (baby_shrimp): {len(bebe)} clips")
    print(f"reposo (referencia): {len(reposo)} clips\n")

    if not bebe:
        raise SystemExit(
            "No se encontraron clips bajo una subcarpeta 'baby_shrimp' en "
            f"{CLASS_EATING}. Si el camaron pequeno esta organizado de otra forma, "
            "ajusta is_baby_shrimp() en audio_io.py."
        )

    g = medir(grande, "eating grande", args.limit)
    b = medir(bebe, "eating pequeno", args.limit)
    r = medir(reposo, "reposo", args.limit)

    print("\n=== 1. Donde vive la energia (% por banda, promedio) ===")
    etiquetas = [f"{lo//1000 if lo>=1000 else lo/1000:g}-{hi//1000}k" for lo, hi in BANDAS]
    print(f"  {'grupo':16s} " + " ".join(f"{e:>9s}" for e in etiquetas))
    for nombre, filas in (("eating grande", g), ("eating pequeno", b), ("reposo", r)):
        if not filas:
            continue
        prom = np.mean([f["perfil"] for f in filas], axis=0)
        print(f"  {nombre:16s} " + " ".join(f"{v:9.1f}" for v in prom))
    print("  Si el pico del camaron pequeno esta desplazado a bandas mas altas que el del")
    print("  grande, CLICK_BAND_HZ (3-10kHz) no esta bien centrada para el pequeno.")

    print("\n=== 2. Indice por grupo ===")
    print(f"  {'grupo':16s} {'ratio_db medio':>15s} {'pct_active medio':>17s}")
    for nombre, filas in (("eating grande", g), ("eating pequeno", b), ("reposo", r)):
        if not filas:
            continue
        print(f"  {nombre:16s} {np.mean([f['ratio_db'] for f in filas]):15.2f} "
              f"{np.mean([f['pct_active'] for f in filas]):16.2f}%")

    print("\n=== 3. Separabilidad contra reposo, por tamano ===")
    if r:
        n_ratio = np.array([f["ratio_db"] for f in r])
        for nombre, filas in (("eating grande", g), ("eating pequeno", b)):
            if not filas:
                continue
            p_ratio = np.array([f["ratio_db"] for f in filas])
            a = auc(n_ratio, p_ratio)
            mm = mejor_umbral(n_ratio, p_ratio)
            t = mm[0] if mm else float("nan")
            bal = mm[1] * 100 if mm else float("nan")
            print(f"  {nombre:16s} vs reposo:  AUC={a:.3f}  umbral optimo ratio_db>={t:6.2f}  "
                  f"bal.acc={bal:5.1f}%")
        print("\n  Si el AUC del pequeno es mucho peor que el del grande, mezclarlos en una")
        print("  sola calibracion arrastra al grande hacia abajo: conviene calibrar umbrales")
        print("  separados por tamano, igual que se hace por regimen de aireador. El tamano")
        print("  NO hay que inferirlo del audio: la camaronera sabe la edad del cultivo por")
        print("  fecha, asi que es un dato conocido igual que el estado del aireador.")


if __name__ == "__main__":
    main()
