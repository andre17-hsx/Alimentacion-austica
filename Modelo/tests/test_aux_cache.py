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
  - rutas con espacios y acentos (como los nombres reales) funcionan;
  - el contexto de vecinos respeta secuencias (hidrofono, sesion, hueco) y la
    inferencia clip a clip (HistorialVecinos) da lo mismo que el batch.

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
from aux_features import (AUX_NAMES, N_AUX_BASE, N_AUX_FEATURES, N_VECINOS, VECINO_AUX_NAMES,
                          aux_features_np, cache_firma, armar_contexto, HistorialVecinos)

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
    assert m.shape == (3, N_AUX_BASE)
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


def test_aireador_db_es_relativa_a_la_ganancia(tmp_path):
    """aireador_db es fraccion de la potencia total: el mismo audio con 10x
    de ganancia (otro hidrofono, otro dia) da el MISMO valor, y siempre es
    <= 0 dB. Con la version absoluta subia 20 dB, y eso es lo que el modelo
    memorizaba como huella de sesion."""
    from feeding_intensity import intensity_from_array
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, SR * 10)
    a = intensity_from_array(x, SR)["aireador_db"]
    b = intensity_from_array(x * 10, SR)["aireador_db"]
    assert a <= 0.0
    assert abs(a - b) < 1e-6
    # y sigue viendo al aireador: un tono dentro de 700-4000 Hz sube la fraccion
    t = np.arange(SR * 10) / SR
    c = intensity_from_array(x + 0.05 * np.sin(2 * np.pi * 1500 * t), SR)["aireador_db"]
    assert c > a + 3.0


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
    assert m.shape == (3, N_AUX_BASE)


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
    assert m.shape == (3, N_AUX_BASE)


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
    assert out.shape == (N_AUX_BASE,)
    assert np.all(out == 0.0)


# --- Contexto temporal (vecinos) ---

def _ts(h, m, s):
    from datetime import datetime
    return datetime(2026, 1, 1, h, m, s)


def test_armar_contexto_rellena_con_el_actual():
    """De los vecinos solo van las columnas VECINO_AUX_NAMES (click_rate_hz,
    ratio_db), no las 4; el clip actual va completo."""
    a = np.array([1, 2, 3, 4], dtype=np.float32)
    p1 = np.array([10, 20, 30, 40], dtype=np.float32)
    p2 = np.array([100, 200, 300, 400], dtype=np.float32)
    idx = [AUX_NAMES.index(n) for n in VECINO_AUX_NAMES]
    assert VECINO_AUX_NAMES == ("click_rate_hz", "ratio_db")
    assert "aireador_db" not in VECINO_AUX_NAMES and "kurtosis" not in VECINO_AUX_NAMES
    assert N_AUX_FEATURES == N_AUX_BASE + len(VECINO_AUX_NAMES) * N_VECINOS + 1

    v0 = armar_contexto(a, [])
    np.testing.assert_array_equal(v0, np.concatenate([a, a[idx], a[idx], [0]]))
    v1 = armar_contexto(a, [p1])
    np.testing.assert_array_equal(v1, np.concatenate([a, p1[idx], a[idx], [1]]))
    v2 = armar_contexto(a, [p1, p2])
    np.testing.assert_array_equal(v2, np.concatenate([a, p1[idx], p2[idx], [2]]))
    # mas vecinos de los que caben: se usan los N_VECINOS mas recientes
    v3 = armar_contexto(a, [p1, p2, a * 7])
    np.testing.assert_array_equal(v3, v2)


def test_contexto_para_rows_respeta_secuencias():
    """5 clips: hid 38 contiguos (10:00:00, :30, 10:01:00), un hueco (10:05),
    y uno del hid 44 en el mismo minuto. Los vecinos solo cruzan dentro de la
    misma secuencia."""
    rows = [
        {"file": r"C:\a\38test_01_01_2026 10_00_00 - 10_00_30.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\38test_01_01_2026 10_00_30 - 10_01_00.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\38test_01_01_2026 10_01_00 - 10_01_30.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\38test_01_01_2026 10_05_00 - 10_05_30.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\44test_01_01_2026 10_00_30 - 10_01_00.wav", "session": "01_01_2026", "hydrophone": "44"},
    ]
    base = np.arange(5, dtype=np.float32)[:, None] * np.ones((5, N_AUX_BASE), dtype=np.float32)
    ctx = bac.contexto_para_rows(rows, base)
    assert ctx.shape == (5, N_AUX_FEATURES)
    n_vec = ctx[:, -1]
    np.testing.assert_array_equal(n_vec, [0, 1, 2, 0, 0])
    idx = [AUX_NAMES.index(n) for n in VECINO_AUX_NAMES]
    nv = len(idx)
    prev1 = slice(N_AUX_BASE, N_AUX_BASE + nv)
    prev2 = slice(N_AUX_BASE + nv, N_AUX_BASE + 2 * nv)
    # clip 2: prev1 = clip 1, prev2 = clip 0
    np.testing.assert_array_equal(ctx[2, prev1], base[1][idx])
    np.testing.assert_array_equal(ctx[2, prev2], base[0][idx])
    # clip 3 (tras hueco) y clip 4 (otro hidrofono): rellenos con ellos mismos
    np.testing.assert_array_equal(ctx[3, prev1], base[3][idx])
    np.testing.assert_array_equal(ctx[4, prev1], base[4][idx])
    # el orden de rows no importa: barajado da lo mismo por fila
    perm = [4, 2, 0, 3, 1]
    ctx2 = bac.contexto_para_rows([rows[i] for i in perm], base[perm])
    np.testing.assert_array_equal(ctx2, ctx[perm])


def test_historial_vecinos_equivale_al_batch():
    """Inferencia clip a clip (HistorialVecinos) debe dar el mismo contexto
    que el batch (contexto_para_rows) sobre la misma secuencia."""
    from temporal_metrics import MAX_GAP_S
    rows = [
        {"file": r"C:\a\38test_01_01_2026 10_00_00 - 10_00_30.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\38test_01_01_2026 10_00_30 - 10_01_00.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\38test_01_01_2026 10_01_00 - 10_01_30.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\38test_01_01_2026 10_05_00 - 10_05_30.wav", "session": "01_01_2026", "hydrophone": "38"},
        {"file": r"C:\a\38test_01_01_2026 10_05_30 - 10_06_00.wav", "session": "01_01_2026", "hydrophone": "38"},
    ]
    base = np.random.default_rng(0).normal(size=(5, N_AUX_BASE)).astype(np.float32)
    batch = bac.contexto_para_rows(rows, base)

    from temporal_metrics import timestamp_from_path
    hist = HistorialVecinos(MAX_GAP_S)
    for i, r in enumerate(rows):
        clave = (r["hydrophone"], r["session"])
        ts = timestamp_from_path(r["file"])
        v = armar_contexto(base[i], hist.previos(clave, ts))
        hist.registrar(clave, ts, base[i])
        np.testing.assert_array_equal(v, batch[i])


def test_historial_ignora_otro_hidrofono_y_orden_invertido():
    hist = HistorialVecinos(45)
    a = np.ones(N_AUX_BASE, dtype=np.float32)
    hist.registrar(("38", "s"), _ts(10, 0, 0), a)
    assert hist.previos(("44", "s"), _ts(10, 0, 30)) == []
    assert len(hist.previos(("38", "s"), _ts(10, 0, 30))) == 1
    # un clip mas ANTIGUO que el ultimo registrado no tiene vecinos "anteriores"
    assert hist.previos(("38", "s"), _ts(9, 59, 0)) == []
    # sin hora en el nombre: sin vecinos y no se registra
    assert hist.previos(("38", "s"), None) == []
    hist.registrar(("38", "s"), None, a)
    assert len(hist.previos(("38", "s"), _ts(10, 0, 30))) == 1
