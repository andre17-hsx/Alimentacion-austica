"""rangos.resolver(): el rango de fechas que comparten backfill y comparar_modelos.

Lo que mas importa es la inclusividad de --hasta. Si se rompe, un backfill de
"--desde 01 --hasta 07" procesa hasta el 06 a medianoche y el ultimo dia queda
fuera en silencio: nadie mira un rango de siete dias y cuenta los clips.

Al final hay tests de que los DOS scripts delegan aqui de verdad. Antes cada
uno tenia su copia y ya habian divergido; esos tests son lo que impide que
alguien vuelva a escribir la funcion en local sin darse cuenta.
"""
from argparse import Namespace
from datetime import datetime

import pytest

import backfill
import comparar_modelos
import rangos


class TestDia:
    def test_convierte_a_medianoche(self):
        assert rangos.dia("2026-08-01", "desde") == datetime(2026, 8, 1, 0, 0, 0)

    @pytest.mark.parametrize("valor", ["01-08-2026", "2026/08/01", "ayer",
                                       "2026-13-01", "2026-02-30", ""])
    def test_fecha_mal_escrita_falla_diciendo_el_formato(self, valor):
        """SystemExit y no ValueError: esto lo llaman scripts de consola, donde
        lo util es el mensaje, no el traceback."""
        with pytest.raises(SystemExit) as e:
            rangos.dia(valor, "desde")
        assert "YYYY-MM-DD" in str(e.value)


class TestRangoExplicito:
    def test_hasta_incluye_el_dia_completo(self):
        desde, hasta, _ = rangos.resolver(desde="2026-08-01", hasta="2026-08-07")
        assert desde == datetime(2026, 8, 1, 0, 0, 0)
        assert hasta == datetime(2026, 8, 8, 0, 0, 0)   # exclusivo: cubre todo el 7

    def test_un_clip_del_ultimo_dia_a_las_23_59_entra(self):
        desde, hasta, _ = rangos.resolver(desde="2026-08-01", hasta="2026-08-07")
        assert desde <= datetime(2026, 8, 7, 23, 59, 59) < hasta

    def test_un_clip_del_dia_siguiente_a_medianoche_no_entra(self):
        _desde, hasta, _ = rangos.resolver(desde="2026-08-01", hasta="2026-08-07")
        assert not datetime(2026, 8, 8, 0, 0, 0) < hasta

    def test_solo_desde_no_pone_limite_superior(self):
        _desde, hasta, desc = rangos.resolver(desde="2026-08-01")
        assert hasta == datetime.max
        assert "sin limite" in desc

    def test_solo_hasta_no_pone_limite_inferior(self):
        desde, _hasta, desc = rangos.resolver(hasta="2026-08-07")
        assert desde == datetime.min
        assert "desde el principio" in desc

    def test_rango_al_reves_falla_en_vez_de_procesar_cero(self):
        """SystemExit y no una corrida vacia: "0 audios" se confunde con "no hay
        nada en disco" y se pierde media hora buscando el motivo."""
        with pytest.raises(SystemExit) as e:
            rangos.resolver(desde="2026-08-07", hasta="2026-08-01")
        assert "al reves" in str(e.value)

    def test_desde_igual_a_hasta_es_valido_y_cubre_ese_dia(self):
        desde, hasta, _ = rangos.resolver(desde="2026-08-01", hasta="2026-08-01")
        assert (hasta - desde).days == 1


class TestUnDia:
    def test_es_el_atajo_para_un_dia_completo(self):
        desde, hasta, desc = rangos.resolver(un_dia="2026-06-12")
        assert desde == datetime(2026, 6, 12, 0, 0, 0)
        assert hasta == datetime(2026, 6, 13, 0, 0, 0)
        assert "2026-06-12" in desc

    def test_equivale_a_desde_igual_hasta(self):
        """Es la promesa que se le hace a quien lee el --help."""
        assert (rangos.resolver(un_dia="2026-06-12")[:2]
                == rangos.resolver(desde="2026-06-12", hasta="2026-06-12")[:2])

    def test_manda_sobre_desde_hasta_y_dias(self):
        desde, hasta, _ = rangos.resolver(un_dia="2026-06-12", desde="2026-01-01",
                                          hasta="2026-12-31", dias=99)
        assert (desde, hasta) == (datetime(2026, 6, 12), datetime(2026, 6, 13))


class TestDias:
    def test_cuenta_horas_hacia_atras_no_dias_naturales(self):
        """--dias 1 a las 15:00 empieza AYER a las 15:00. Esta documentado en el
        modulo; el test lo fija para que no se "arregle" por descuido."""
        desde, hasta, desc = rangos.resolver(dias=1)
        assert hasta == datetime.max
        assert 0 <= (datetime.now() - desde).total_seconds() - 86400 < 5
        assert "24 horas" in desc

    def test_desde_hasta_mandan_sobre_dias(self):
        desde, _hasta, _ = rangos.resolver(desde="2026-08-01", dias=99)
        assert desde == datetime(2026, 8, 1)


def test_sin_argumentos_abarca_todo_el_historico():
    desde, hasta, desc = rangos.resolver()
    assert (desde, hasta) == (datetime.min, datetime.max)
    assert "historico" in desc


class TestLosScriptsDeleganAqui:
    """Regresion de la duplicacion: los dos scripts tienen que resolver el
    rango con el mismo codigo, no con una copia local."""

    def test_backfill_acepta_dia_que_antes_solo_tenia_comparar_modelos(self):
        args = Namespace(dia="2026-08-01", desde=None, hasta=None, dias=7)
        desde, hasta, _ = rangos.desde_args(args)
        assert (desde, hasta) == (datetime(2026, 8, 1), datetime(2026, 8, 2))

    def test_comparar_modelos_no_expone_dias(self):
        """No tiene sentido ahi: se compara sobre dias concretos, no sobre "las
        ultimas N horas". desde_args lo tolera ausente."""
        args = Namespace(dia=None, desde="2026-06-12", hasta="2026-06-12")
        assert rangos.desde_args(args)[0] == datetime(2026, 6, 12)

    @pytest.mark.parametrize("modulo", [backfill, comparar_modelos])
    def test_ningun_script_conserva_su_copia_local(self, modulo):
        assert not hasattr(modulo, "resolver_rango")
        assert not hasattr(modulo, "_dia")

    @pytest.mark.parametrize("modulo", [backfill, comparar_modelos])
    def test_los_dos_registran_los_mismos_argumentos_de_fecha(self, modulo):
        assert modulo.rangos is rangos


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
