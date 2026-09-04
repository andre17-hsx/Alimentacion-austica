"""Lectura de parametros de la query string en app.py.

Todos estos valores llegan de la URL, asi que pueden venir manipulados a mano o
de un enlace viejo. La politica del modulo es ACOTAR en vez de rechazar: una
pagina que ya no existe debe devolver algo razonable, no un error. Estos tests
fijan esa politica y, de paso, el tope que protege al servidor de un
?por_pagina=999999.
"""
from datetime import date, datetime

import pytest

import app as app_mod


@pytest.fixture
def peticion():
    """Devuelve un helper para evaluar algo dentro de un contexto de peticion.

    _entero y _hidrofono_pedido leen `flask.request`, asi que fuera de un
    contexto no se pueden llamar."""
    def _con(query, fn):
        with app_mod.app.test_request_context("/?" + query):
            return fn()
    return _con


class TestEntero:
    def test_lee_un_valor_valido(self, peticion):
        assert peticion("pagina=3", lambda: app_mod._entero("pagina", 1, 1, 100)) == 3

    def test_acota_por_arriba(self, peticion):
        """Es el tope que impide traerse el historico de un dia entero en una
        sola respuesta."""
        assert peticion("n=999999", lambda: app_mod._entero("n", 50, 1, 500)) == 500

    def test_acota_por_abajo(self, peticion):
        assert peticion("pagina=-5", lambda: app_mod._entero("pagina", 1, 1, 100)) == 1

    @pytest.mark.parametrize("query", ["pagina=abc", "pagina=", "pagina=1.5", ""])
    def test_valor_no_numerico_cae_al_defecto(self, peticion, query):
        assert peticion(query, lambda: app_mod._entero("pagina", 7, 1, 100)) == 7


class TestHidrofonoPedido:
    def test_devuelve_el_pedido_si_es_conocido(self, peticion):
        assert peticion("hidrofono=44", app_mod._hidrofono_pedido) == "44"

    @pytest.mark.parametrize("query", ["hidrofono=99", "hidrofono=", "", "hidrofono=todos"])
    def test_un_valor_desconocido_cae_al_primero_nunca_a_sin_filtro(self, peticion, query):
        """Clave de seguridad de la vista: no existe "todos". Si un valor raro
        significara "sin filtro", una URL manipulada mezclaria los dos
        hidrofonos en una tabla que no tiene columna para distinguirlos."""
        assert peticion(query, app_mod._hidrofono_pedido) == app_mod.HIDROFONOS[0]

    def test_ignora_espacios_alrededor(self, peticion):
        assert peticion("hidrofono=%2044%20", app_mod._hidrofono_pedido) == "44"


class TestRangoDelDia:
    def test_un_dia_valido_produce_un_rango_semiabierto(self):
        dia, desde, hasta = app_mod._rango_del_dia("2026-06-12")
        assert dia == date(2026, 6, 12)
        assert desde == datetime(2026, 6, 12, 0, 0, 0)
        assert hasta == datetime(2026, 6, 13, 0, 0, 0)

    def test_el_ultimo_segundo_del_dia_entra(self):
        _dia, desde, hasta = app_mod._rango_del_dia("2026-06-12")
        assert desde <= datetime(2026, 6, 12, 23, 59, 59) < hasta

    @pytest.mark.parametrize("valor", [None, "", "12-06-2026", "2026/06/12", "hoy"])
    def test_un_valor_invalido_cae_a_hoy(self, valor):
        dia, _desde, _hasta = app_mod._rango_del_dia(valor)
        assert dia == date.today()
