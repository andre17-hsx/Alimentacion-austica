"""Parseo del nombre de archivo -> hidrofono y hora de grabacion.

Los casos salen del bloque __main__ de filenames.py, que servia para mirarlos a
ojo. Aqui pasan a ser asserts: la convencion de nombres es la unica fuente de
la hora real de un clip, y un cambio silencioso en el regex desplazaria todas
las detecciones a la fecha de modificacion del archivo sin que nadie lo note.
"""
import os
from datetime import datetime

import pytest

import filenames


def ruta(*partes):
    """Une con el separador del sistema. No se usa os.path.join con "C:" como
    primer trozo porque en Windows produce una ruta RELATIVA a la unidad
    ("C:Audios"), no "C:\\Audios"."""
    return os.sep.join(partes)


class TestParsearNombre:
    def test_formato_real_del_dataset(self):
        r = filenames.parsear_nombre("38test_06_06_2026 09_28_32 - 09_29_02.wav")
        assert r == {"hidrofono": "38", "hora_grabacion": datetime(2026, 6, 6, 9, 28, 32)}

    def test_la_fecha_es_dia_mes_anio_no_mes_dia(self):
        """El 13 no puede ser un mes: confirma DD_MM_YYYY.

        Si alguien "arreglara" el regex a MM_DD, este nombre dejaria de
        parsearse y el clip caeria al mtime en silencio."""
        r = filenames.parsear_nombre("44test_13_06_2026 14_02_00 - 14_02_30.wav")
        assert r["hora_grabacion"] == datetime(2026, 6, 13, 14, 2, 0)

    @pytest.mark.parametrize("nombre", [
        "38test_06_06_2026_09_28_32.wav",       # separador "_" entre fecha y hora
        "38test-06-06-2026 09-28-32.wav",       # exports de ULTRAMIX con guiones
        "38TEST_06_06_2026 09_28_32.wav",       # mayusculas
        "38 test_06_06_2026 09_28_32.wav",      # espacio tras el id
    ])
    def test_separadores_y_grafias_alternativas(self, nombre):
        r = filenames.parsear_nombre(nombre)
        assert r is not None
        assert r["hora_grabacion"] == datetime(2026, 6, 6, 9, 28, 32)

    @pytest.mark.parametrize("nombre", [
        "grabacion_sin_convencion.wav",
        "38test_06_13_2026 09_28_32.wav",   # mes 13: fecha imposible
        "38test_32_06_2026 09_28_32.wav",   # dia 32
        "test_06_06_2026 09_28_32.wav",     # sin id de hidrofono
        "",
    ])
    def test_nombres_que_no_siguen_la_convencion_devuelven_none(self, nombre):
        """None y no una excepcion: quien llama decide el fallback."""
        assert filenames.parsear_nombre(nombre) is None


class TestHidrofonoDesdeRuta:
    def test_gana_la_carpeta_contenedora(self):
        """El arbol del servidor es la fuente de verdad, por encima del nombre.

        Nombre y carpeta se contradicen a proposito: debe ganar la carpeta."""
        r = ruta("C:", "Audios", "2026", "junio", "06", "44",
                 "38test_06_06_2026 09_28_32.wav")
        assert filenames.hidrofono_desde_ruta(r) == "44"

    def test_cae_al_prefijo_del_nombre_si_la_carpeta_no_es_un_hidrofono(self):
        r = ruta("C:", "Audios", "sueltos", "38test_06_06_2026 09_28_32.wav")
        assert filenames.hidrofono_desde_ruta(r) == "38"

    def test_prefijo_numerico_aunque_el_resto_del_nombre_no_encaje(self):
        assert filenames.hidrofono_desde_ruta(
            ruta("C:", "Audios", "44test_lo_que_sea.wav")) == "44"

    def test_desconocido_cuando_no_hay_nada_de_donde_deducirlo(self):
        assert filenames.hidrofono_desde_ruta(
            ruta("C:", "Audios", "grabacion.wav")) == "desconocido"


class TestMetadatos:
    def test_el_hidrofono_explicito_manda_sobre_lo_deducido(self, tmp_path):
        r"""Es lo que permite fijar el hidrofono por RUTA en AUDIO_ROOTS
        (38=C:\a) sin depender de la convencion de nombres."""
        wav = tmp_path / "38test_06_06_2026 09_28_32 - 09_29_02.wav"
        wav.write_bytes(b"")
        hid, hora, origen = filenames.metadatos(str(wav), hidrofono="44")
        assert hid == "44"
        assert hora == datetime(2026, 6, 6, 9, 28, 32)
        assert origen == "nombre"

    def test_sin_convencion_cae_al_mtime_y_lo_declara(self, tmp_path):
        """`origen` existe para que el escaner pueda avisar. Si dejara de
        devolver 'mtime', el aviso desapareceria y una carpeta entera de
        nombres raros se registraria con horas equivocadas en silencio."""
        wav = tmp_path / "grabacion_sin_convencion.wav"
        wav.write_bytes(b"")
        _hid, hora, origen = filenames.metadatos(str(wav))
        assert origen == "mtime"
        assert hora.microsecond == 0     # se trunca para que case con DATETIME


class TestHoraEstimada:
    """El filtro barato que usa el watcher para el piso de fecha.

    Tiene que dar EXACTAMENTE lo mismo que metadatos(), porque si divergieran
    el watcher descartaria por una hora y guardaria otra: un clip podria
    quedar fuera del piso por el nombre y dentro por el mtime, o al reves, y el
    corte de FECHA_MINIMA dejaria de significar lo que dice."""

    def test_usa_la_hora_del_nombre_e_ignora_el_mtime(self):
        """El nombre manda. Si se colara el mtime, copiar el historico al
        servidor pondria todos los clips 'hoy' y el piso no filtraria nada."""
        r = ruta("C:", "Audios", "38test_06_06_2026 09_28_32 - 09_29_02.wav")
        assert filenames.hora_estimada(r, 0) == datetime(2026, 6, 6, 9, 28, 32)

    def test_sin_convencion_cae_al_mtime_recibido(self, tmp_path):
        wav = tmp_path / "grabacion_sin_convencion.wav"
        wav.write_bytes(b"")
        esperado = os.path.getmtime(str(wav))
        assert (filenames.hora_estimada(str(wav), esperado)
                == datetime.fromtimestamp(esperado).replace(microsecond=0))

    def test_no_toca_el_disco(self):
        """Se llama para cada archivo de cada pasada: si volviera a hacer stat,
        sobre una unidad de red seria un ida y vuelta por clip. La ruta no
        existe a proposito -- si fuera al disco, esto reventaria."""
        r = ruta("Z:", "no", "existe", "38test_01_08_2026 00_00_00.wav")
        assert filenames.hora_estimada(r, 0) == datetime(2026, 8, 1, 0, 0, 0)

    def test_coincide_con_metadatos_cuando_el_nombre_es_valido(self, tmp_path):
        wav = tmp_path / "44test_13_06_2026 14_02_00 - 14_02_30.wav"
        wav.write_bytes(b"")
        _hid, hora, _origen = filenames.metadatos(str(wav))
        assert filenames.hora_estimada(str(wav), os.path.getmtime(str(wav))) == hora
