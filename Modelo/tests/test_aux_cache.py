"""
Tests de la cache de features auxiliares (data_pipeline/build_aux_cache.py y
model/aux_features.py). Sin TensorFlow, sin audio real: genera WAVs
sinteticos en un directorio temporal.

Lo que se garantiza:
  - lo que sale de la cache es EXACTAMENTE lo que da aux_features_np;
  - el orden de la matriz es el de la lista de archivos pedida;
  - una fila con otra firma (cambio de config) se recalcula, no se reusa;
  - una fila rota (CSV cortado a mitad de escritura) se descarta sin tumbar
    nada y se recalcula;
  - archivos nuevos se agregan sin recalcular los viejos (incremental);
  - --force recalcula todo;
  - archivos inexistentes/vacios no se cachean;
  - rutas con espacios y acentos (como los nombres reales) funcionan.

Correr (desde Modelo/): python -m pytest tests -q
"""
import os
import sys
import csv
import wave

import numpy as np
import pytest

_R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _R)
sys.path.insert(0, os.path.join(_R, "model"))
sys.path.insert(0, os.path.join(_R, "data_pipeline"))

import build_aux_cache as bac
from aux_features import AUX_NAMES, N_AUX_FEATURES, aux_features_np, cache_firma

SR = 44100


def _wav(path, seed, clicks=True, dur_s=30):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, SR * dur_s)
    if clicks:
        for t in range(0, len(x), SR // 4):
            x[t:t + 40] += 0.4
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    return path


@pytest.fixture
def clips(tmp_path):
    d = tmp_path / "audios con espacio"
    d.mkdir()
    return [
        _wav(str(d / "38test_01_01_2026 10_00_00 - 10_00_30.wav"), 1),
        _wav(str(d / "44test_01_01_2026 10_00_31 - 10_01_01.wav"), 2, clicks=False),
        _wav(str(d / "38test_02_01_2026 ñandú 10_00_00 - 10_00_30.wav"), 3),
    ]


@pytest.fixture
def cache_path(tmp_path):
    return str(tmp_path / "aux_cache.csv")


def _build(cache_path, files):
    """Equivale a correr el script: calcula lo que falte y escribe."""
    firma = cache_firma()
    cache = bac.leer_cache(cache_path, AUX_NAMES)
    for f in files:
        if f not in cache or cache[f]["firma"] != firma:
            fila = {"file": f, "firma": firma}
            fila.update({n: f"{v:.6f}" for n, v in zip(AUX_NAMES, aux_features_np(f))})
            cache[f] = fila
    bac.escribir_cache(cache_path, cache, AUX_NAMES)
    return cache


def test_valores_iguales_a_calculo_directo(clips, cache_path):
    _build(cache_path, clips)
    m = bac.aux_matrix_for(clips, cache_path, log=lambda *_: None)
    directo = np.stack([aux_features_np(f) for f in clips])
    assert m.shape == (3, N_AUX_FEATURES)
    # 6 decimales en el CSV
    np.testing.assert_allclose(m, directo, atol=1e-5)


def test_orden_de_la_matriz_es_el_pedido(clips, cache_path):
    _build(cache_path, clips)
    m1 = bac.aux_matrix_for(clips, cache_path, log=lambda *_: None)
    m2 = bac.aux_matrix_for(clips[::-1], cache_path, log=lambda *_: None)
    np.testing.assert_array_equal(m1[::-1], m2)


def test_clip_con_clicks_y_sin_clicks_se_distinguen(clips, cache_path):
    _build(cache_path, clips)
    m = bac.aux_matrix_for(clips, cache_path, log=lambda *_: None)
    i_click = AUX_NAMES.index("click_rate_hz")
    assert m[0, i_click] > 2.0      # con clicks
    assert m[1, i_click] < 0.5      # sin clicks


def test_firma_distinta_se_recalcula(clips, cache_path):
    _build(cache_path, clips)
    # simular cache de una config anterior: misma fila, otra firma, valores basura
    filas = bac.leer_cache(cache_path, AUX_NAMES)
    for f in filas:
        filas[f]["firma"] = "config vieja"
        for n in AUX_NAMES:
            filas[f][n] = "999.0"
    bac.escribir_cache(cache_path, filas, AUX_NAMES)

    avisos = []
    m = bac.aux_matrix_for(clips, cache_path, log=avisos.append)
    assert not np.any(m == 999.0), "uso valores de una firma distinta"
    assert any("no estan" in a for a in avisos)
    # y al reconstruir, las filas viejas se reemplazan
    cache = _build(cache_path, clips)
    assert all(r["firma"] == cache_firma() for r in cache.values())
    assert not any(r[AUX_NAMES[0]] == "999.0" for r in cache.values())


def test_fila_rota_se_descarta(clips, cache_path):
    _build(cache_path, clips)
    with open(cache_path, "a", encoding="utf-8") as fh:
        fh.write("C:\\x\\cortado.wav," + cache_firma() + ",-80.1,2.3\n")   # faltan columnas
        fh.write("C:\\x\\basura.wav," + cache_firma() + ",abc,1,2,3\n")     # no numerico
    cache = bac.leer_cache(cache_path, AUX_NAMES)
    assert "C:\\x\\cortado.wav" not in cache
    assert "C:\\x\\basura.wav" not in cache
    assert len(cache) == 3
    # y aux_matrix_for sigue funcionando con las 3 buenas
    m = bac.aux_matrix_for(clips, cache_path, log=lambda *_: None)
    assert m.shape == (3, N_AUX_FEATURES)


def test_incremental_no_recalcula_los_viejos(clips, cache_path, monkeypatch):
    _build(cache_path, clips[:2])
    llamadas = []
    real = aux_features_np

    def espia(p):
        llamadas.append(p)
        return real(p)
    monkeypatch.setattr(bac, "leer_cache", bac.leer_cache)
    import aux_features
    monkeypatch.setattr(aux_features, "aux_features_np", espia)
    # aux_matrix_for importa aux_features_np dentro, asi que ve el espia
    m = bac.aux_matrix_for(clips, cache_path, log=lambda *_: None)
    assert llamadas == [clips[2]], "recalculo clips que ya estaban en cache"
    assert m.shape == (3, N_AUX_FEATURES)


def test_script_incremental_y_force(clips, cache_path, monkeypatch, tmp_path):
    """Corre main() del script dos veces: la segunda no calcula nada; con
    --force recalcula todo. workers=1 para no depender de multiprocessing en
    el runner de tests."""
    splits = tmp_path / "splits"
    splits.mkdir()
    with open(splits / "val.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "label"])
        for f in clips:
            w.writerow([f, "eating"])
        w.writerow(["no_existe.wav", "repose"])
    vacio = str(tmp_path / "vacio.wav")
    open(vacio, "wb").close()
    with open(splits / "val.csv", "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([vacio, "repose"])

    monkeypatch.setattr(bac, "SPLITS_DIR", str(splits))
    monkeypatch.setattr(bac, "AUX_CACHE_PATH", cache_path)

    class PoolSecuencial:
        def __init__(self, *_a, **_k): pass
        def __enter__(self): return self
        def __exit__(self, *_a): pass
        def imap_unordered(self, fn, it, chunksize=1): return map(fn, it)
    monkeypatch.setattr(bac, "Pool", PoolSecuencial)

    salidas = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: salidas.append(" ".join(map(str, a))))

    monkeypatch.setattr(sys, "argv", ["x", "--workers", "1", "--splits", "val"])
    bac.main()
    cache = bac.leer_cache(cache_path, AUX_NAMES)
    assert set(cache) == set(clips), "cacheo inexistentes o vacios"
    assert any("2 archivo(s) inexistentes o vacios" in s for s in salidas)

    salidas.clear()
    bac.main()
    assert any("0 por calcular" in s for s in salidas)
    assert any("Cache al dia" in s for s in salidas)

    salidas.clear()
    monkeypatch.setattr(sys, "argv", ["x", "--workers", "1", "--splits", "val", "--force"])
    bac.main()
    assert any("3 por calcular" in s for s in salidas)


def test_firma_cambia_con_config(monkeypatch):
    import aux_features
    f0 = aux_features.cache_firma()
    monkeypatch.setattr(aux_features, "AIREADOR_BAND_HZ", (700, 8000))
    assert aux_features.cache_firma() != f0
    monkeypatch.undo()
    monkeypatch.setattr(aux_features, "CLICK_BAND_HZ", (2000, 12000))
    assert aux_features.cache_firma() != f0


def test_ilegible_devuelve_ceros_sin_nan(tmp_path):
    out = aux_features_np(str(tmp_path / "no_existe.wav"))
    assert out.shape == (N_AUX_FEATURES,)
    assert np.all(out == 0.0)
