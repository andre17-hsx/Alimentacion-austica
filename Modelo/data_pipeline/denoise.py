"""
Etapa B - Preprocesamiento condicionado cuando el detector de Etapa A dice
aireador=ON.

Ofrece dos estrategias independientes (usa la que mejor le funcione a tu
clasificador Eating/Repose existente):

1. spectral_subtract(): sustraccion espectral clasica usando un perfil de ruido
   estimado promediando varios clips de Repose_aireation. Devuelve audio
   "limpio" para alimentar tu pipeline de features actual sin cambios.

2. adaptive_click_features(): en vez de limpiar el audio, extrae directamente
   una feature robusta al piso de ruido (tasa de clicks) usando un umbral
   adaptativo (mediana + k*MAD) sobre la envolvente, en vez de un umbral fijo.
   Util si tu clasificador actual usa "conteo de clicks" como feature y se
   rompio precisamente porque el umbral fijo dejo de ser valido con el piso
   de ruido mas alto.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal

from config import ROOT_DIR, CLASS_REPOSE_AIREATION
from audio_io import load_wav, list_class_wavs


def estimate_noise_profile(noise_paths, sr, nperseg=2048):
    """Promedia el espectro de magnitud de varios clips de ruido de aireador
    (ej. Repose_aireation) para obtener un perfil de ruido robusto."""
    mags = []
    for p in noise_paths:
        x, sr_p = load_wav(p)
        assert sr_p == sr, f"sample rate mismatch en {p}"
        x = x - np.mean(x)
        f, t, Zxx = signal.stft(x, fs=sr, nperseg=nperseg)
        mags.append(np.mean(np.abs(Zxx), axis=1))
    return np.mean(mags, axis=0)  # perfil promedio por bin de frecuencia


def spectral_subtract(x, sr, noise_profile, nperseg=2048, oversubtraction=1.5, floor=0.05):
    """Sustraccion espectral con piso (floor) para evitar 'ruido musical'.
    oversubtraction > 1 sustrae mas agresivo (mas limpio, mas riesgo de
    distorsionar clicks debiles); baja a ~1.0-1.2 si notas que se pierden clicks reales.
    """
    f, t, Zxx = signal.stft(x, fs=sr, nperseg=nperseg)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    noise = noise_profile[:, None]
    clean_mag = mag - oversubtraction * noise
    clean_mag = np.maximum(clean_mag, floor * mag)  # piso relativo al propio frame

    Zxx_clean = clean_mag * np.exp(1j * phase)
    _, x_clean = signal.istft(Zxx_clean, fs=sr, nperseg=nperseg)
    return x_clean[:len(x)]


def adaptive_click_onsets(x, sr, win_s=0.010, k_mad=6.0, local_window_s=1.0):
    """Detecta onsets de clicks usando umbral adaptativo local (mediana + k*MAD)
    en vez de un umbral fijo en dB. Devuelve (onsets_idx, envolvente_db).
    Robusto a que el piso de ruido suba globalmente por el aireador, porque el
    umbral se recalcula localmente en ventanas de `local_window_s`.
    """
    win = int(win_s * sr)
    n_frames = len(x) // win
    env = np.array([np.sqrt(np.mean(x[i*win:(i+1)*win]**2)) for i in range(n_frames)])
    env_db = 20 * np.log10(env + 1e-9)

    frames_per_local = max(1, int(local_window_s / win_s))
    threshold = np.zeros_like(env_db)
    for i in range(len(env_db)):
        lo = max(0, i - frames_per_local // 2)
        hi = min(len(env_db), i + frames_per_local // 2)
        local = env_db[lo:hi]
        med = np.median(local)
        mad = np.median(np.abs(local - med)) + 1e-6
        threshold[i] = med + k_mad * mad

    above = env_db > threshold
    onsets = np.where((above[1:].astype(int) - above[:-1].astype(int)) == 1)[0]
    return onsets, env_db


if __name__ == "__main__":
    noise_paths = list_class_wavs(ROOT_DIR, CLASS_REPOSE_AIREATION)
    if not noise_paths:
        raise SystemExit("No se encontraron clips de Repose_aireation para estimar el perfil de ruido")
    _, sr = load_wav(noise_paths[0])
    profile = estimate_noise_profile(noise_paths, sr)
    print(f"Perfil de ruido estimado con {len(noise_paths)} clips, {len(profile)} bins de frecuencia")
