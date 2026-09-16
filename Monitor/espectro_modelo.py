"""
La entrada del modelo, calculada sin TensorFlow, para poder mirarla.

Para que existe: el dashboard ya muestra un espectrograma "tipo Audacity" para
el ojo humano. Pero cuando el modelo dice eating=95% en un clip y eating=11%
en el siguiente, lo que hace falta ver no es eso, sino EXACTAMENTE la matriz
que entro a la red -- el log-mel de 128 bandas que produce
../Modelo/model/tf_features.py. Este modulo lo reproduce.

Por que no se llama directamente a tf_features: eso obligaria a cargar
TensorFlow en el proceso del dashboard, y app.py documenta que el servidor anda
con la RAM justa y que por eso el modelo vive solo en watcher.py. Cargar un
segundo runtime de TF para pintar una imagen iria contra esa restriccion.

Como se garantiza que es lo MISMO que ve el modelo:

  1. La lectura del wav y el pasabanda NO se reimplementan: se importan
     audio_io.load_wav y preprocess.bandpass_waveform, los mismos que usa
     tf_features. Solo se reimplementa la parte de tf.signal (STFT, matriz mel
     y logaritmo), que son unas 40 lineas de numpy.
  2. Todos los parametros salen de ../Modelo/config.py, no se copian aqui.
  3. verificar_espectro_modelo.py compara esta salida con la de tf_features
     numero a numero. Se corre UNA vez en el servidor (donde si hay TF) tras
     cualquier cambio en el pipeline. Sin esa comparacion, "lo que ve el
     modelo" seria una afirmacion, no un hecho.

Convenciones de tf.signal que hay que respetar (y que un STFT "normal" no
cumple): ventana Hann PERIODICA (no simetrica), sin relleno al final, y una
matriz mel sin normalizar cuyo bin de continua (DC) vale cero.
"""
import os
import struct
import sys
import threading
import zlib
from collections import OrderedDict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
# Mismo truco que predict.py: los modulos del modelo se importan planos y
# esperan encontrar SU config.py (por eso la config de aqui es monitor_config).
for _sub in ("Modelo", os.path.join("Modelo", "data_pipeline")):
    _p = os.path.join(_REPO_ROOT, _sub)
    if _p not in sys.path:
        sys.path.append(_p)

from config import (  # noqa: E402  (../Modelo/config.py)
    TARGET_SR, N_SAMPLES, STFT_FRAME_LENGTH, STFT_FRAME_STEP,
    N_MELS, MEL_FMIN_HZ, MEL_FMAX_HZ,
)
from audio_io import load_wav  # noqa: E402
from preprocess import bandpass_waveform  # noqa: E402


# --- reproduccion de tf.signal ---

def _hz_a_mel(hz):
    """Escala mel HTK, la que usa tf.signal.linear_to_mel_weight_matrix."""
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def matriz_mel(num_bins=STFT_FRAME_LENGTH // 2 + 1, n_mels=N_MELS, sr=TARGET_SR,
               fmin=MEL_FMIN_HZ, fmax=MEL_FMAX_HZ):
    """Equivalente de tf.signal.linear_to_mel_weight_matrix: (num_bins, n_mels).

    Filtros triangulares SIN normalizar de area, con los bordes repartidos por
    igual en mel entre fmin y fmax. El bin 0 (continua) queda en cero, igual
    que en TF (`bands_to_zero = 1`)."""
    hz_bins = np.linspace(0.0, sr / 2.0, num_bins)[1:]          # sin el DC
    mel_bins = _hz_a_mel(hz_bins)[:, None]                        # (bins-1, 1)
    bordes = np.linspace(_hz_a_mel(fmin), _hz_a_mel(fmax), n_mels + 2)
    inferior, centro, superior = bordes[:-2], bordes[1:-1], bordes[2:]

    pendiente_sube = (mel_bins - inferior) / (centro - inferior)
    pendiente_baja = (superior - mel_bins) / (superior - centro)
    pesos = np.maximum(0.0, np.minimum(pendiente_sube, pendiente_baja))

    matriz = np.zeros((num_bins, n_mels), dtype=np.float32)
    matriz[1:] = pesos.astype(np.float32)
    return matriz


_MATRIZ_MEL = None
_VENTANA = None


def _preparar():
    global _MATRIZ_MEL, _VENTANA
    if _MATRIZ_MEL is None:
        _MATRIZ_MEL = matriz_mel()
        # Hann PERIODICA: tf.signal.hann_window(periodic=True), que divide por
        # N y no por N-1. Con la simetrica (np.hanning) las magnitudes salen
        # un poco distintas y la comparacion con TF falla.
        n = np.arange(STFT_FRAME_LENGTH)
        _VENTANA = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / STFT_FRAME_LENGTH)).astype(np.float32)


def forma_de_onda(ruta):
    """El audio tal como lo recibe tf_features.load_audio + pad_or_crop:
    float32, filtrado si el pasabanda esta activo, y de exactamente N_SAMPLES.

    Lanza RuntimeError (de load_wav) si el archivo esta corrupto o no existe."""
    datos, sr = load_wav(ruta)
    datos = bandpass_waveform(datos, sr).astype(np.float32)
    if len(datos) < N_SAMPLES:
        datos = np.pad(datos, (0, N_SAMPLES - len(datos)))
    return datos[:N_SAMPLES]


def log_mel(ruta):
    """Ruta de un wav -> matriz (frames, N_MELS) float32, la entrada de la red.

    Reproduce tf_features.log_mel_spectrogram: STFT con ventana Hann periodica
    y sin relleno, magnitud, proyeccion mel, ln(mel + 1e-6) y resta de la
    media del clip (desde sept-2026: quita el nivel absoluto para que la CNN
    no memorice la ganancia de cada sesion). Consecuencia para la vista: dos
    clips comparados con vmin/vmax fijos ya no se diferencian por volumen
    total, solo por forma y contraste -- que es lo que el modelo ve."""
    _preparar()
    audio = forma_de_onda(ruta)

    n_frames = 1 + (N_SAMPLES - STFT_FRAME_LENGTH) // STFT_FRAME_STEP
    # Vista (frames, frame_length) sin copiar la senal.
    indices = np.arange(STFT_FRAME_LENGTH)[None, :] + \
        STFT_FRAME_STEP * np.arange(n_frames)[:, None]
    tramas = audio[indices] * _VENTANA

    magnitud = np.abs(np.fft.rfft(tramas, n=STFT_FRAME_LENGTH, axis=1)).astype(np.float32)
    mel = magnitud @ _MATRIZ_MEL
    log_mel = np.log(mel + 1e-6).astype(np.float32)
    return (log_mel - log_mel.mean()).astype(np.float32)


# --- imagen ---

def a_bytes_gris(matriz, vmin=None, vmax=None):
    """(frames, mels) -> (uint8 (mels, frames) con la banda alta ARRIBA, vmin, vmax).

    Si no se pasan vmin/vmax se usan los del propio clip. Pasarlos fijos es lo
    que permite comparar dos clips con la misma escala de color, que es para lo
    que se quiere esta vista: sin escala comun, un clip tranquilo se ve tan
    "lleno" como uno con alimentacion."""
    if vmin is None:
        vmin = float(matriz.min())
    if vmax is None:
        vmax = float(matriz.max())
    if vmax - vmin < 1e-6:
        vmax = vmin + 1e-6
    norm = np.clip((matriz - vmin) / (vmax - vmin), 0.0, 1.0)
    gris = np.round(norm * 255.0).astype(np.uint8)
    # Tiempo en x, mel en y con la banda mas alta en la primera fila.
    return gris.T[::-1].copy(), vmin, vmax


def png_gris(pixeles):
    """uint8 (alto, ancho) -> bytes de un PNG en escala de grises de 8 bits.

    Escrito a mano con zlib y struct para no traer PIL ni matplotlib al
    dashboard: son 20 lineas y el formato es estable desde 1996. El color lo
    pone el navegador, que ya tiene la paleta del otro espectrograma; asi los
    dos se ven con los mismos colores y el contraste se puede tocar sin volver
    a pedir la imagen."""
    alto, ancho = pixeles.shape

    def trozo(tipo, datos):
        crc = zlib.crc32(tipo + datos) & 0xFFFFFFFF
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", crc)

    # Cada fila lleva delante un byte de filtro (0 = ninguno).
    filas = np.concatenate([np.zeros((alto, 1), np.uint8), pixeles], axis=1)
    ihdr = struct.pack(">IIBBBBB", ancho, alto, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + trozo(b"IHDR", ihdr)
            + trozo(b"IDAT", zlib.compress(filas.tobytes(), 6))
            + trozo(b"IEND", b""))


# --- cache ---
#
# Un clip no cambia, asi que su imagen tampoco. Se guardan las ultimas en
# memoria para que volver a un clip -- o cambiar entre vistas -- no lo
# recalcule. Es por proceso y acotada: ~100 KB por PNG, 32 entradas, unos MB.
_CACHE_MAX = 32
_cache = OrderedDict()
_lock = threading.Lock()


def imagen(ruta, vmin=None, vmax=None):
    """Ruta de un wav -> (png_bytes, meta). meta trae la escala y el tamano
    para que el frontend pinte el eje y muestre el rango.

    El calculo se serializa con un lock: la FFT de 30 s de audio dura ~0.1 s
    y dos peticiones a la vez en un servidor de 4 nucleos compartidos no
    ganan nada corriendo en paralelo."""
    clave = (os.path.normcase(ruta), vmin, vmax)
    with _lock:
        if clave in _cache:
            _cache.move_to_end(clave)
            return _cache[clave]

        gris, lo, hi = a_bytes_gris(log_mel(ruta), vmin, vmax)
        meta = {
            "min": lo, "max": hi,
            "frames": int(gris.shape[1]), "mels": int(gris.shape[0]),
            "fmin_hz": float(MEL_FMIN_HZ), "fmax_hz": float(MEL_FMAX_HZ),
            "frame_s": STFT_FRAME_STEP / TARGET_SR,
        }
        resultado = (png_gris(gris), meta)
        _cache[clave] = resultado
        if len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
        return resultado
