"""resolver_rango() de backfill.py y comparar_modelos.py.

Los dos scripts la tienen duplicada (deuda conocida). Se testean AMBOS a
proposito: mientras sigan siendo dos copias, estos tests son lo que detecta que
una se ha movido y la otra no.

Lo que mas importa es la inclusividad de --hasta. Si se rompe, un backfill de
"--desde 01 --hasta 07" procesa hasta el 06 a medianoche y el ultimo dia queda
fuera en silencio: nadie mira un rango de siete dias y cuenta los clips.
"""
from argparse import Namespace
from datetime import datetime

import pytest

import backfill
import comparar_modelos


def args_backfill(desde=None, hasta=None, dias=7):
    return Namespace(desde=desde, hasta=hasta, dias=dias)


def args_comparar(dia=None, desde=None, hasta=None):
    return Namespace(dia=dia, desde=desde, hasta=hasta)


class TestBackfill:
    def test_hasta_incluye_el_dia_completo(self):
        desde, hasta, _ = backfill.resolver_rango(
            args_backfill(desde="2026-08-01", hasta="2026-08-07"))
        assert desde == datetime(2026, 8, 1, 0, 0, 0)
        assert hasta == datetime(2026, 8, 8, 0, 0, 0)   # exclusivo: cubre todo el 7

    def test_un_clip_del_ultimo_dia_a_las_23_59_entra(self):
        desde, hasta, _ = backfill.resolver_rango(
            args_backfill(desde="2026-08-01", hasta="2026-08-07"))
        assert desde <= datetime(2026, 8, 7, 23, 59, 59) < hasta

    def test_solo_desde_no_pone_limite_superior(self):
        _desde, hasta, _ = backfill.resolver_rango(args_backfill(desde="2026-08-01"))
        assert hasta == datetime.max

    def test_rango_al_reves_falla_en_vez_de_procesar_cero(self):
        """SystemExit y no una corrida vacia: "0 audios" se confunde con "no hay
        nada en disco" y se pierde media hora buscando el motivo."""
        with pytest.raises(SystemExit):
            backfill.resolver_rango(args_backfill(desde="2026-08-07", hasta="2026-08-01"))

    def test_desde_y_hasta_mandan_sobre_dias(self):
        desde, _hasta, _ = backfill.resolver_rango(
            args_backfill(desde="2026-08-01", dias=99))
        assert desde == datetime(2026, 8, 1)

    def test_dias_cuenta_horas_hacia_atras_no_dias_naturales(self):
        """--dias 1 a las 15:00 empieza AYER a las 15:00, no hoy a medianoche.
        Esta documentado en el modulo; el test lo fija."""
        desde, hasta, _ = backfill.resolver_rango(args_backfill(dias=1))
        assert hasta == datetime.max
        assert 0 < (datetime.now() - desde).total_seconds() - 86400 < 5

    @pytest.mark.parametrize("valor", ["01-08-2026", "2026/08/01", "ayer", "2026-13-01"])
    def test_fecha_mal_escrita_falla_con_mensaje_util(self, valor):
        with pytest.raises(SystemExit) as e:
            backfill.resolver_rango(args_backfill(desde=valor))
        assert "YYYY-MM-DD" in str(e.value)


class TestCompararModelos:
    def test_dia_es_el_atajo_para_un_dia_completo(self):
        desde, hasta, desc = comparar_modelos.resolver_rango(args_comparar(dia="2026-06-12"))
        assert desde == datetime(2026, 6, 12, 0, 0, 0)
        assert hasta == datetime(2026, 6, 13, 0, 0, 0)
        assert "2026-06-12" in desc

    def test_dia_equivale_a_desde_igual_hasta(self):
        """Es la promesa que se le hace a quien lee el --help."""
        por_dia = comparar_modelos.resolver_rango(args_comparar(dia="2026-06-12"))[:2]
        por_rango = comparar_modelos.resolver_rango(
            args_comparar(desde="2026-06-12", hasta="2026-06-12"))[:2]
        assert por_dia == por_rango

    def test_sin_argumentos_abarca_todo(self):
        desde, hasta, _ = comparar_modelos.resolver_rango(args_comparar())
        assert desde == datetime.min
        assert hasta == datetime.max

    def test_rango_al_reves_falla(self):
        with pytest.raises(SystemExit):
            comparar_modelos.resolver_rango(
                args_comparar(desde="2026-06-13", hasta="2026-06-12"))


class TestNombreDelModelo:
    def test_por_defecto_el_nombre_del_archivo_sin_extension(self):
        assert comparar_modelos.nombre_del_modelo(
            r"C:\modelos\candidato_v3.keras", None) == "candidato_v3"

    def test_el_nombre_explicito_manda(self):
        """Existe porque train.py escribe SIEMPRE best_model.keras: dos
        checkpoints distintos colisionarian y el segundo machacaria al primero
        en el CSV."""
        assert comparar_modelos.nombre_del_modelo(
            r"C:\modelos\best_model.keras", "  candidato  ") == "candidato"
