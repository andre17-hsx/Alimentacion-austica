"""
Preprocesamiento de la forma de onda ANTES de que llegue al modelo.

Es filtrado fijo y sin estado: la misma operacion para todo clip, sin estimar
nada del dataset (a diferencia de la sustraccion espectral con perfil de ruido,
que se probo y se descarto). Eso importa porque tiene que aplicarse identico en
entrenamiento y en
inferencia -- Monitor/predict.py reusa extract_features(), asi que colgando el
filtro ahi las dos rutas no se pueden desincronizar.

FILTRO PASA-BANDA (PREPROCESS_BANDPASS_HZ)
  Motivacion acustica medida por el usuario: la masticacion vive en ~2-10kHz
  (a veces hasta 12kHz) y el aireador en ~0.7-4kHz. Un pasa-banda que arranque
  por encima del grueso del aireador deja pasar el click y atenua la fuente de
  enmascaramiento.

DONDE SE APLICA -- y donde NO (importante):
  SI  -> el audio que alimenta el log-mel spectrogram y la kurtosis del clip.
         Es lo que "oye" el CNN.
  NO  -> feeding_intensity() (ratio_db, pct_active). ratio_db es el cociente de
         energia entre CLICK_BAND_HZ (5-12kHz) y REFERENCE_BAND_HZ (1-3kHz). Si
         se filtra la señal a 2-12kHz antes de calcularlo, el denominador queda
         con puro residuo de banda de rechazo y ratio_db se dispara a un valor
         casi constante -- se destruye la feature y quedan invalidados
         INTENSITY_THRESHOLDS e INTENSITY_SCALE_ANCHORS, que estan calibrados
         sobre audio crudo. Por eso indice_aux() sigue leyendo el wav por su
         cuenta desde disco, sin pasar por aqui.

ZERO-PHASE (sosfiltfilt, no sosfilt):
  Se filtra hacia adelante y hacia atras para que el filtro no introduzca
  retardo de grupo. Un Butterworth causal desplaza y emborrona el ATAQUE de cada
  click, que es justamente la estructura transitoria que las primeras capas
  convolucionales (max-pool en tiempo) estan hechas para ver. El precio es que
  el orden efectivo se duplica (4 -> 8), o sea caida mas abrupta en los bordes
  de banda; se compensa bajando PREPROCESS_BANDPASS_ORDER si hace falta.
  (feeding_intensity.py usa sosfilt causal a proposito: ahi solo se mide energia
  por ventana, la fase no importa, y no conviene tocar su calibracion.)

AVISO -- por que esto viene desactivado por defecto:
  Ya se probo una vez recortar la banda baja (MEL_FMIN_HZ=500, commit de48714) y
  al reentrenar EMPEORO: repose->eating paso de 2.6% a 9.7% en test. La lectura
  documentada en config.py es que <500Hz no es un confusor sino la referencia de
  "silencio" del modelo (84% de la energia de la clase Repose). Un pasa-banda
  desde 2kHz es una version mas agresiva del mismo recorte, asi que hay que
  tratarlo como un experimento A/B con evaluate.py, no como un cambio dado por
  bueno. Ver PREPROCESS_BANDPASS_ENABLED en config.py.

Uso (desde la raiz del repo), para inspeccionar el efecto sobre clips concretos:
    python data_pipeline/preprocess.py <archivo.wav> [<archivo2.wav> ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal

from config import (
    PREPROCESS_BANDPASS_ENABLED, PREPROCESS_BANDPASS_HZ, PREPROCESS_BANDPASS_ORDER,
)

# Los coeficientes solo dependen de (banda, orden, sr), no del clip. Se cachean
# porque esto corre una vez por archivo dentro del tf.data pipeline y disenar el
# filtro en cada llamada seria puro desperdicio.
_SOS_CACHE = {}


def _design_bandpass(sr, band, order):
    key = (sr, band, order)
    sos = _SOS_CACHE.get(key)
    if sos is None:
        lo, hi = band
        nyq = sr / 2.0
        hi = min(hi, nyq * 0.99)  # evita Wn>=1 si el archivo viniera a menos sr del esperado
        if not (0 < lo < hi):
            raise ValueError(f"PREPROCESS_BANDPASS_HZ invalida para sr={sr}: {band}")
        sos = signal.butter(order, [lo, hi], btype="band", fs=sr, output="sos")
        _SOS_CACHE[key] = sos
    return sos


def bandpass_waveform(x, sr, band=None, order=None):
    """Aplica el pasa-banda zero-phase a una forma de onda mono.

    Devuelve el array SIN filtrar (mismo dtype) si PREPROCESS_BANDPASS_ENABLED
    es False, para que activar/desactivar el experimento sea un solo flag y no
    haya una segunda ruta de codigo que se pueda desincronizar.

    Si el clip es demasiado corto para el padding que necesita sosfiltfilt,
    devuelve la señal original en vez de fallar: en un dataset de campo siempre
    hay algun archivo truncado, y tumbar el entrenamiento por eso no ayuda."""
    if not PREPROCESS_BANDPASS_ENABLED:
        return x

    band = PREPROCESS_BANDPASS_HZ if band is None else band
    order = PREPROCESS_BANDPASS_ORDER if order is None else order

    x = np.asarray(x)
    sos = _design_bandpass(sr, tuple(band), order)

    # sosfiltfilt necesita mas muestras que su padlen (3 * n_secciones * 2 + 1
    # aprox.); con order=4 son ~13 muestras, pero lo comprobamos explicito.
    padlen = 3 * sos.shape[0] * 2
    if x.shape[-1] <= padlen:
        return x

    filtered = signal.sosfiltfilt(sos, x.astype(np.float64))
    return filtered.astype(x.dtype, copy=False)


def describe():
    """Una linea con la configuracion activa, para que train.py / sanity_check
    la impriman y quede en el log de la corrida: sin esto es facil comparar dos
    entrenamientos sin saber cual llevaba filtro."""
    if not PREPROCESS_BANDPASS_ENABLED:
        return "preprocesamiento: ninguno (PREPROCESS_BANDPASS_ENABLED=False)"
    lo, hi = PREPROCESS_BANDPASS_HZ
    return (f"preprocesamiento: pasa-banda zero-phase {lo:.0f}-{hi:.0f}Hz "
            f"(Butterworth orden {PREPROCESS_BANDPASS_ORDER}, aplicado a espectrograma+kurtosis; "
            f"ratio_db/pct_active se siguen midiendo sobre audio crudo)")


def _report(paths):
    """Cuanta energia sobrevive al filtro, por clip y por banda de interes.
    Sirve para ver de un vistazo si el filtro esta borrando la señal util o
    solo el ruido del aireador."""
    from audio_io import try_load_wav

    bandas = [("aireador 0.7-4k", 700, 4000), ("click 5-12k", 5000, 12000), ("total", 0, None)]
    print(describe())
    if not PREPROCESS_BANDPASS_ENABLED:
        print("(activalo en config.py para ver el efecto)")
        return 0

    print(f"\n{'crudo_dB':>9s} {'filtr_dB':>9s} {'delta_dB':>9s}  banda / archivo")
    for p in paths:
        x, sr = try_load_wav(p)
        if x is None:
            continue
        x = x - np.mean(x)
        y = bandpass_waveform(x, sr)
        f, pxx_raw = signal.welch(x, fs=sr, nperseg=min(4096, len(x)))
        _, pxx_flt = signal.welch(y, fs=sr, nperseg=min(4096, len(x)))
        print(f"  {os.path.basename(p)}")
        for nombre, lo, hi in bandas:
            sel = (f >= lo) if hi is None else ((f >= lo) & (f < hi))
            r = 10 * np.log10(pxx_raw[sel].sum() + 1e-20)
            t = 10 * np.log10(pxx_flt[sel].sum() + 1e-20)
            print(f"{r:9.1f} {t:9.1f} {t - r:9.1f}  {nombre}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(describe())
        raise SystemExit("\nPasa al menos un .wav para ver el efecto del filtro por banda.")
    raise SystemExit(_report(sys.argv[1:]))
