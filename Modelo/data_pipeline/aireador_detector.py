"""
Etapa A - Detector binario "aireador ON/OFF".

Sin dependencias de ML: usa la energia en banda AIREADOR_BAND_HZ (700-8000 Hz)
sobre ventanas de ~1s, que en el analisis exploratorio mostro una separacion de
~10-15 dB entre Repose y Repose_aireation. El umbral se calibra automaticamente
como el punto medio entre las medias de energia de tus clips OFF vs ON.

Uso (desde la raiz del repo):
    python data_pipeline/aireador_detector.py  # calibra con las carpetas Repose/Repose_aireation
                                                 # y reporta accuracy de separacion
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal

from config import ROOT_DIR, CLASS_REPOSE, CLASS_REPOSE_AIREATION, AIREADOR_BAND_HZ, AIREADOR_WIN_S, AIREADOR_HOP_S
from audio_io import load_wav, try_load_wav, list_class_wavs


def band_energy_envelope(x, sr, band=AIREADOR_BAND_HZ, win_s=AIREADOR_WIN_S, hop_s=AIREADOR_HOP_S):
    """Devuelve la energia (dB) en `band` por ventana deslizante. Util tanto para
    el detector aireador ON/OFF como para inspeccionar estabilidad temporal."""
    win = int(win_s * sr)
    hop = int(hop_s * sr)
    lo, hi = band
    energies = []
    for start in range(0, len(x) - win + 1, hop):
        seg = x[start:start + win]
        f, pxx = signal.welch(seg, fs=sr, nperseg=min(2048, len(seg)))
        mask = (f >= lo) & (f < hi)
        e = np.sum(pxx[mask])
        energies.append(10 * np.log10(e + 1e-15))
    return np.array(energies)


def clip_mean_band_energy_db(path):
    x, sr = load_wav(path)
    x = x - np.mean(x)
    env = band_energy_envelope(x, sr)
    return float(np.mean(env))


def _safe_band_energies(paths):
    """Igual que mapear clip_mean_band_energy_db, pero saltando (con aviso)
    los archivos que no se puedan leer en vez de tumbar todo el proceso.
    Devuelve (paths_ok, vals) en el mismo orden, para poder rastrear que
    archivo especifico corresponde a cada valor."""
    paths_ok, vals = [], []
    for p in paths:
        x, sr = try_load_wav(p)
        if x is None:
            continue
        x = x - np.mean(x)
        env = band_energy_envelope(x, sr)
        paths_ok.append(p)
        vals.append(float(np.mean(env)))
    return paths_ok, np.array(vals)


def _print_outliers(label, paths, vals, mask, n=10):
    """Imprime los N archivos mas 'sospechosos' (mal clasificados por el
    umbral) de mayor a menor energia, para poder revisarlos a mano."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return
    idx = idx[np.argsort(-vals[idx])][:n]
    print(f"\nTop {len(idx)} clips sospechosos en {label} (revisa si estan bien etiquetados):")
    for i in idx:
        print(f"  {vals[i]:6.1f} dB  {paths[i]}")


class AireadorDetector:
    def __init__(self, threshold_db):
        self.threshold_db = threshold_db

    @classmethod
    def fit(cls, off_paths, on_paths, show_outliers=True):
        off_files, off_vals = _safe_band_energies(off_paths)
        on_files, on_vals = _safe_band_energies(on_paths)
        n_skipped = (len(off_paths) - len(off_vals)) + (len(on_paths) - len(on_vals))
        if n_skipped:
            print(f"[aviso] {n_skipped} archivo(s) saltado(s) por estar corruptos/vacios")
        threshold = (off_vals.mean() + on_vals.mean()) / 2.0
        print(f"OFF: mean={off_vals.mean():.1f} dB std={off_vals.std():.1f} dB (n={len(off_vals)})")
        print(f"ON:  mean={on_vals.mean():.1f} dB std={on_vals.std():.1f} dB (n={len(on_vals)})")
        print(f"Umbral calibrado: {threshold:.1f} dB")

        off_wrong = off_vals >= threshold  # Repose clasificado como aireador ON
        on_wrong = on_vals < threshold      # Repose_aireation clasificado como OFF
        acc_off = 1.0 - off_wrong.mean()
        acc_on = 1.0 - on_wrong.mean()
        print(f"Accuracy en calibracion -> OFF: {acc_off*100:.1f}%  ON: {acc_on*100:.1f}%")

        if show_outliers:
            _print_outliers("Repose (deberia ser OFF)", off_files, off_vals, off_wrong)
            _print_outliers("Repose_aireation (deberia ser ON)", on_files, on_vals, on_wrong, n=5)

        return cls(threshold)

    def predict_clip(self, path):
        return clip_mean_band_energy_db(path) >= self.threshold_db

    def predict_windows(self, path):
        """Devuelve un array booleano por ventana (~1s) en vez de una sola
        decision por clip; util si quieres granularidad temporal fina."""
        x, sr = load_wav(path)
        x = x - np.mean(x)
        env = band_energy_envelope(x, sr)
        return env >= self.threshold_db


if __name__ == "__main__":
    off_paths = list_class_wavs(ROOT_DIR, CLASS_REPOSE)
    on_paths = list_class_wavs(ROOT_DIR, CLASS_REPOSE_AIREATION)
    if not off_paths or not on_paths:
        raise SystemExit(f"Faltan datos: Repose={len(off_paths)} Repose_aireation={len(on_paths)}")
    detector = AireadorDetector.fit(off_paths, on_paths)
