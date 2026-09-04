"""db.normalizar_ruta y db._filtros. Sin conexion a MySQL.

normalizar_ruta es la que sostiene toda la idempotencia del sistema: uq_ruta es
UNIQUE sobre la RUTA, pero la garantia es a nivel de CADENA. Si dos grafias del
mismo archivo no colapsan a la misma cadena, el UNIQUE no las relaciona y el
clip entra dos veces -- que duplica el conteo del dia y deja el grafico
atascado en modo perfil.
"""
import os
import sys

import pytest

import db


class TestNormalizarRuta:
    @pytest.mark.skipif(sys.platform != "win32", reason="grafias de Windows")
    def test_barras_y_contrabarras_colapsan_a_la_misma_cadena(self):
        """REGRESION: el watcher recorria AUDIO_ROOT con contrabarras mientras
        un backfill se lanzo con --raiz usando barras. os.scandir conserva el
        separador de la raiz, asi que el mismo clip quedo escrito de dos formas
        y se duplico en la BD."""
        con_barras = "C:/Users/x/Audios/2026/agosto/clip.wav"
        mezclada = r"C:/Users/x/Audios\2026\agosto\clip.wav"
        contrabarras = r"C:\Users\x\Audios\2026\agosto\clip.wav"
        assert db.normalizar_ruta(con_barras) == db.normalizar_ruta(contrabarras)
        assert db.normalizar_ruta(mezclada) == db.normalizar_ruta(contrabarras)

    def test_resuelve_los_puntos_de_ruta(self):
        base = os.path.join(os.sep, "audios", "2026", "clip.wav")
        rodeo = os.path.join(os.sep, "audios", "otro", "..", "2026", ".", "clip.wav")
        assert db.normalizar_ruta(rodeo) == db.normalizar_ruta(base)

    def test_es_idempotente(self):
        """Se aplica en guardar_deteccion y otra vez al leer en
        rutas_registradas; aplicarla dos veces no debe cambiar nada."""
        una = db.normalizar_ruta(os.path.join(os.sep, "audios", "clip.wav"))
        assert db.normalizar_ruta(una) == una

    @pytest.mark.skipif(sys.platform != "win32", reason="grafias de Windows")
    def test_conserva_las_mayusculas(self):
        """No se usa normcase a proposito: la ruta se muestra en el dashboard y
        se copia al portapapeles, y en minusculas queda ilegible. El precio
        conocido es que dos grafias que solo difieran en mayusculas siguen
        siendo dos filas."""
        assert "Audios" in db.normalizar_ruta(r"C:\Users\x\Audios\Clip.WAV")


class TestFiltros:
    def test_sin_filtros_no_agrega_condiciones(self):
        where, args = db._filtros(None, None, None)
        assert where == ""
        assert args == []

    def test_cada_filtro_aporta_su_condicion_y_su_argumento(self):
        where, args = db._filtros("38", "A", "B")
        assert where.count("AND") == 3
        assert args == ["38", "A", "B"]

    def test_el_rango_es_semiabierto(self):
        """>= desde y < hasta. Si `hasta` fuera <=, un clip grabado justo a
        medianoche se contaria en los dos dias."""
        where, _args = db._filtros(None, "A", "B")
        assert "hora_grabacion >= %s" in where
        assert "hora_grabacion < %s" in where

    def test_los_argumentos_van_en_el_orden_de_los_placeholders(self):
        """Invertirlos no da error de SQL, da resultados equivocados."""
        where, args = db._filtros("44", "DESDE", "HASTA")
        posiciones = [where.index("hidrofono"), where.index(">="), where.index("<")]
        assert posiciones == sorted(posiciones)
        assert args == ["44", "DESDE", "HASTA"]

    def test_no_interpola_valores_en_el_sql(self):
        """Todo va por placeholders: es lo que impide una inyeccion si algun dia
        el hidrofono llegara de una fuente menos controlada."""
        where, _args = db._filtros("38'; DROP TABLE detecciones; --", None, None)
        assert "DROP" not in where
        assert where.count("%s") == 1
