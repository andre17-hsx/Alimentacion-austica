"""/api/espectrograma: mismas barreras que /api/audio, mas la escala.

Sin MySQL: db.ruta_por_id se sustituye. Sin calcular nada pesado:
espectro_modelo.imagen se sustituye tambien, porque aqui se prueba el
endpoint (parametros, codigos, cabeceras), no la FFT -- de eso se ocupa
test_espectro_modelo.py.
"""
import pytest

import app as app_mod


@pytest.fixture
def clip(tmp_path, monkeypatch):
    """Una fila 7 que apunta a un wav real dentro de la raiz permitida."""
    base = tmp_path / "Audios"
    (base / "38").mkdir(parents=True)
    wav = base / "38" / "clip.wav"
    wav.write_bytes(b"RIFF")
    monkeypatch.setattr(app_mod, "AUDIO_ROOTS", [("38", str(base))])
    monkeypatch.setattr(app_mod.db, "ruta_por_id",
                        lambda i: str(wav) if i == 7 else None)
    return wav


@pytest.fixture
def imagen_falsa(monkeypatch):
    """Sustituye el calculo por un PNG de mentira y anota con que se llamo."""
    import espectro_modelo
    llamadas = []

    def falsa(ruta, vmin=None, vmax=None):
        llamadas.append((ruta, vmin, vmax))
        return b"\x89PNGfalso", {"min": -12.5, "max": 3.25, "frames": 1291,
                                 "mels": 128, "fmin_hz": 50.0, "fmax_hz": 20000.0,
                                 "frame_s": 0.0232}
    monkeypatch.setattr(espectro_modelo, "imagen", falsa)
    return llamadas


def test_devuelve_png_con_la_escala_en_cabeceras(clip, imagen_falsa):
    resp = app_mod.app.test_client().get("/api/espectrograma?id=7")
    assert resp.status_code == 200
    assert resp.mimetype == "image/png"
    assert resp.data.startswith(b"\x89PNG")
    assert resp.headers["X-Espectro-Min"] == "-12.5"
    assert resp.headers["X-Espectro-Max"] == "3.25"
    assert resp.headers["X-Espectro-Mels"] == "128"
    assert resp.headers["X-Espectro-Fmin-Hz"] == "50.0"
    # Un clip no cambia: se deja cachear al navegador.
    assert "max-age" in resp.headers["Cache-Control"]
    assert imagen_falsa == [(str(clip), None, None)]


def test_min_y_max_fijan_la_escala(clip, imagen_falsa):
    app_mod.app.test_client().get("/api/espectrograma?id=7&min=-10&max=2")
    assert imagen_falsa[-1][1:] == (-10.0, 2.0)


@pytest.mark.parametrize("query", ["min=abc&max=2", "min=nan&max=2", "min=-inf"])
def test_una_escala_invalida_se_ignora_en_vez_de_romper(clip, imagen_falsa, query):
    """NaN o infinito llegarian a la normalizacion y dejarian la imagen de un
    solo color. Se tratan como 'no se paso' y se usa la escala del clip."""
    resp = app_mod.app.test_client().get("/api/espectrograma?id=7&" + query)
    assert resp.status_code == 200
    vmin, vmax = imagen_falsa[-1][1:]
    assert vmin is None or vmax is None or vmax > vmin


def test_max_menor_que_min_es_400(clip, imagen_falsa):
    resp = app_mod.app.test_client().get("/api/espectrograma?id=7&min=5&max=1")
    assert resp.status_code == 400
    assert imagen_falsa == []


def test_id_invalido_es_400(clip, imagen_falsa):
    assert app_mod.app.test_client().get("/api/espectrograma?id=x").status_code == 400
    assert imagen_falsa == []


def test_fila_inexistente_es_404(clip, imagen_falsa):
    assert app_mod.app.test_client().get("/api/espectrograma?id=99").status_code == 404


def test_archivo_fuera_de_las_raices_es_403(clip, imagen_falsa, tmp_path, monkeypatch):
    """La misma barrera que /api/audio: la ruta sale de la BD, pero si ya no
    esta bajo AUDIO_ROOTS no se abre. Es lo que impide que el endpoint sea un
    lector universal de ficheros."""
    fuera = tmp_path / "fuera.wav"
    fuera.write_bytes(b"RIFF")
    monkeypatch.setattr(app_mod.db, "ruta_por_id", lambda i: str(fuera))
    resp = app_mod.app.test_client().get("/api/espectrograma?id=7")
    assert resp.status_code == 403
    assert imagen_falsa == []


def test_wav_ilegible_es_422_y_no_500(clip, monkeypatch):
    import espectro_modelo

    def explota(ruta, vmin=None, vmax=None):
        raise RuntimeError("WAV invalido, corrupto o inexistente")
    monkeypatch.setattr(espectro_modelo, "imagen", explota)
    resp = app_mod.app.test_client().get("/api/espectrograma?id=7")
    assert resp.status_code == 422
    assert "ilegible" in resp.get_json()["error"]


def test_api_audio_sigue_pasando_por_las_mismas_barreras(clip):
    """Al compartir _ruta_del_clip, un cambio en las barreras aplica a los dos
    endpoints a la vez. Este test fija que /api/audio no se quedo atras."""
    c = app_mod.app.test_client()
    assert c.get("/api/audio?id=x").status_code == 400
    assert c.get("/api/audio?id=99").status_code == 404
    assert c.get("/api/audio?id=7").status_code == 200
