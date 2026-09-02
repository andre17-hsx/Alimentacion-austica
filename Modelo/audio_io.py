"""
Utilidades de lectura/escritura de WAV (PCM 16/32 bit) sin dependencias externas
(solo numpy + wave de la stdlib). Evita librosa/soundfile para minimizar dependencias.
"""
import os
import re
import wave
import glob
import random
import numpy as np

from config import (
    HYDROPHONE_FROM_SUBFOLDER, HYDROPHONE_FILENAME_REGEX,
)


def load_wav(path, mono=True):
    """Devuelve (data float64 en [-1,1], sample_rate). Si mono=True y el archivo
    es estereo, promedia los canales.

    Lanza RuntimeError (con la ruta incluida) si el archivo esta vacio, truncado,
    no es un WAV valido, o no existe -- comun en datasets grandes de campo
    (grabacion interrumpida, archivo a medio escribir, manifiesto desactualizado
    porque el archivo se movio/borro despues de generar el split, etc.)."""
    try:
        with wave.open(path, 'rb') as w:
            sr = w.getframerate()
            n = w.getnframes()
            sw = w.getsampwidth()
            ch = w.getnchannels()
            raw = w.readframes(n)
    except (EOFError, wave.Error, OSError) as e:
        size = os.path.getsize(path) if os.path.exists(path) else -1
        detail = str(e) or type(e).__name__
        raise RuntimeError(f"WAV invalido, corrupto o inexistente: {path} ({size} bytes) -- {detail}") from e

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"sampwidth no soportado ({sw} bytes) en {path}")

    if ch > 1:
        data = data.reshape(-1, ch)
        if mono:
            data = data.mean(axis=1)
    return data, sr


def try_load_wav(path, mono=True):
    """Como load_wav, pero devuelve (None, None) e imprime un aviso en vez de
    lanzar excepcion si el archivo esta corrupto. Usar en loops sobre datasets
    grandes donde un archivo malo no debe tumbar todo el proceso."""
    try:
        return load_wav(path, mono=mono)
    except RuntimeError as e:
        print(f"[aviso] saltando archivo ilegible: {e}")
        return None, None


def save_wav(path, data, sr, sampwidth=2):
    """Guarda un array float64 en [-1,1] (mono) como PCM16."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = np.clip(data, -1.0, 1.0)
    if sampwidth == 2:
        pcm = (data * 32767.0).astype(np.int16)
    elif sampwidth == 4:
        pcm = (data * 2147483647.0).astype(np.int32)
    else:
        raise ValueError("sampwidth debe ser 2 o 4")
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(sampwidth)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


_DATE_RE = re.compile(r"(\d{2}_\d{2}_\d{4})")


def session_key_from_path(path):
    """Clave de sesion = fecha (dia) extraida del nombre del archivo. Clips del
    mismo dia se tratan como una sola sesion. Misma convencion que usa
    split_dataset.py para armar los splits sin fuga de datos."""
    m = _DATE_RE.search(os.path.basename(path))
    return m.group(1) if m else "unknown_date"


def is_baby_shrimp(path):
    """True si el clip esta bajo una subcarpeta de camaron pequeno.

    El tamano del camaron cambia el sonido de la masticacion (mas pequeno =
    mas bajo en volumen), asi que conviene poder separar los dos casos al
    calibrar umbrales. La convencion es una subcarpeta 'baby_shrimp' dentro
    de la clase, que ya existe en ultramix_eating."""
    return "baby_shrimp" in path.replace("\\", "/").lower()


def hydrophone_id_from_path(path):
    """Extrae el id de hidrofono segun la convencion configurada en config.py."""
    if HYDROPHONE_FROM_SUBFOLDER:
        # asume estructura .../<Clase>/<Hidrofono>/archivo.wav
        return os.path.basename(os.path.dirname(path))
    m = HYDROPHONE_FILENAME_REGEX.match(os.path.basename(path))
    return m.group(1) if m else "unknown"


def list_class_wavs(root_dir, class_name):
    """Lista todos los .wav de una clase, recursivo (soporta subcarpetas por hidrofono)."""
    folder = os.path.join(root_dir, class_name)
    return sorted(glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True))


def sample_paths(paths, limit, seed=None):
    """Muestra ALEATORIA reproducible de `limit` rutas.

    Usar esto y NO paths[:limit]: list_class_wavs devuelve la lista ordenada
    alfabeticamente, asi que quedarse con las primeras N toma todos los
    '38test_*' antes que los '44test_*' y agrupa fechas -- una tajada sesgada
    a un hidrofono y unas sesiones concretas, no una muestra representativa.
    Ese sesgo hizo que las calibraciones del indice con --limit 300 reportaran
    87% de deteccion cuando sobre el dataset completo daban 27%.

    Con seed fijo el muestreo es reproducible entre corridas y entre scripts."""
    if not limit or limit >= len(paths):
        return paths
    from config import RANDOM_SEED
    rng = random.Random(RANDOM_SEED if seed is None else seed)
    return sorted(rng.sample(paths, limit))


def group_by_hydrophone(paths):
    """Agrupa una lista de rutas de wav por id de hidrofono -> {hid: [paths]}."""
    groups = {}
    for p in paths:
        hid = hydrophone_id_from_path(p)
        groups.setdefault(hid, []).append(p)
    return groups
