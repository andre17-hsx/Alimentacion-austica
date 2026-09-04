"""app._ruta_permitida: la unica barrera entre /api/audio y el disco entero.

El endpoint recibe un ID de fila, no una ruta, asi que el navegador no puede
nombrar un archivo arbitrario. Esta funcion es la segunda linea: comprueba que
la ruta que salio de la BD sigue estando dentro de las carpetas configuradas.
Si se relaja, el dashboard pasa a ser un lector universal de ficheros.
"""
import os
import sys

import pytest

import app as app_mod


@pytest.fixture
def raiz(tmp_path, monkeypatch):
    """Una unica raiz de audios, aislada en un tmp_path real.

    Tiene que existir en disco: _ruta_permitida usa realpath, que en Windows
    solo resuelve enlaces de rutas existentes."""
    base = tmp_path / "Audios"
    (base / "2026" / "38").mkdir(parents=True)
    monkeypatch.setattr(app_mod, "AUDIO_ROOTS", [("38", str(base))])
    return base


def test_permite_un_wav_dentro_de_la_raiz(raiz):
    wav = raiz / "2026" / "38" / "clip.wav"
    wav.write_bytes(b"")
    assert app_mod._ruta_permitida(str(wav)) is True


def test_rechaza_un_archivo_fuera_de_la_raiz(raiz, tmp_path):
    fuera = tmp_path / "otro.wav"
    fuera.write_bytes(b"")
    assert app_mod._ruta_permitida(str(fuera)) is False


def test_rechaza_el_escape_con_puntos_suspensivos(raiz, tmp_path):
    """realpath se aplica ANTES de comparar; sin eso, un '..' colaria."""
    escape = raiz / "2026" / ".." / ".." / "otro.wav"
    (tmp_path / "otro.wav").write_bytes(b"")
    assert app_mod._ruta_permitida(str(escape)) is False


def test_una_carpeta_hermana_con_prefijo_comun_no_cuela(tmp_path, monkeypatch):
    """"AudiosOtros" empieza por "Audios" pero no esta dentro de el.

    Es el fallo clasico de comparar con startswith en vez de por componentes
    de ruta."""
    base = tmp_path / "Audios"
    base.mkdir()
    hermana = tmp_path / "AudiosOtros"
    hermana.mkdir()
    monkeypatch.setattr(app_mod, "AUDIO_ROOTS", [(None, str(base))])

    intruso = hermana / "clip.wav"
    intruso.write_bytes(b"")
    assert app_mod._ruta_permitida(str(intruso)) is False


@pytest.mark.parametrize("nombre", ["notas.txt", "script.exe", "clip.wav.txt", "clip"])
def test_solo_extensiones_de_audio_conocidas(raiz, nombre):
    """Aunque la BD solo guarde .wav, una fila rara no debe poder servir otra
    cosa."""
    otro = raiz / nombre
    otro.write_bytes(b"")
    assert app_mod._ruta_permitida(str(otro)) is False


def test_la_extension_no_distingue_mayusculas(raiz):
    wav = raiz / "CLIP.WAV"
    wav.write_bytes(b"")
    assert app_mod._ruta_permitida(str(wav)) is True


@pytest.mark.skipif(sys.platform != "win32", reason="unidades C:/D: son de Windows")
def test_una_raiz_en_otra_unidad_devuelve_false_y_no_lanza(monkeypatch):
    """REGRESION: os.path.commonpath LANZA ValueError si las rutas estan en
    unidades distintas. Sin capturarlo, la excepcion subia hasta /api/audio y
    el usuario recibia un 500 opaco en vez del 403 que corresponde.

    Basta con que las rutas tengan letras de unidad distintas; no hace falta
    que D: exista."""
    monkeypatch.setattr(app_mod, "AUDIO_ROOTS", [(None, r"D:\Audios")])
    assert app_mod._ruta_permitida(r"C:\Audios\clip.wav") is False


@pytest.mark.skipif(sys.platform != "win32", reason="unidades C:/D: son de Windows")
def test_sigue_buscando_en_las_demas_raices_tras_una_de_otra_unidad(tmp_path, monkeypatch):
    """La raiz problematica no debe cortar el recorrido: si el clip esta en una
    raiz posterior, tiene que seguir permitiendose."""
    base = tmp_path / "Audios"
    base.mkdir()
    monkeypatch.setattr(app_mod, "AUDIO_ROOTS", [(None, r"D:\Audios"), (None, str(base))])

    wav = base / "clip.wav"
    wav.write_bytes(b"")
    assert app_mod._ruta_permitida(str(wav)) is True


def test_sin_raices_configuradas_no_permite_nada(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "AUDIO_ROOTS", [])
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"")
    assert app_mod._ruta_permitida(str(wav)) is False


def test_no_exige_que_el_archivo_exista(raiz):
    """La existencia la comprueba api_audio aparte, para poder distinguir
    "fuera de las carpetas permitidas" (403) de "ya no esta en disco" (404)."""
    assert app_mod._ruta_permitida(str(raiz / "2026" / "38" / "borrado.wav")) is True
