"""app._diagnostico: la logica de /api/salud, sin MySQL ni reloj real.

El endpoint existe porque hasta ahora la unica senal de que el watcher se habia
caido era un hueco en la linea de tiempo, indistinguible de "no hubo
grabaciones". Lo que estos tests protegen es que ese aviso no se pierda: sobre
todo el caso del hidrofono que desaparece por completo, que es el mas facil de
dejar fuera al escribir la consulta.
"""
from datetime import datetime, timedelta

import app as app_mod

AHORA = datetime(2026, 6, 12, 12, 0, 0)
MAX_ATRASO = 600   # 10 min


def fila(hid, hace_segundos, n=100, n_error=0):
    grabacion = AHORA - timedelta(seconds=hace_segundos)
    return {
        "hidrofono": hid,
        "ultima_grabacion": grabacion,
        "ultimo_procesado": grabacion + timedelta(seconds=20),
        "n": n,
        "n_error": n_error,
    }


def test_todo_reciente_es_ok():
    estado, detalle = app_mod._diagnostico(
        [fila("38", 30), fila("44", 45)], AHORA, MAX_ATRASO)
    assert estado == "ok"
    assert [d["estado"] for d in detalle] == ["ok", "ok"]


def test_un_hidrofono_atrasado_ensucia_el_estado_global():
    """El global es el PEOR de los dos. Un promedio o un "alguno esta bien"
    dejaria pasar justo el fallo que se quiere detectar."""
    estado, detalle = app_mod._diagnostico(
        [fila("38", 30), fila("44", 3600)], AHORA, MAX_ATRASO)
    assert estado == "atrasado"
    por_hid = {d["hidrofono"]: d for d in detalle}
    assert por_hid["38"]["estado"] == "ok"
    assert por_hid["44"]["estado"] == "atrasado"
    assert por_hid["44"]["atraso_s"] == 3600


def test_un_hidrofono_que_no_aparece_en_la_consulta_es_un_fallo():
    """El caso importante: si solo se mirara el atraso de los que SI vienen, un
    equipo apagado hace tres dias no saldria en el informe -- desapareceria de
    el, que es lo contrario de avisar."""
    estado, detalle = app_mod._diagnostico([fila("38", 30)], AHORA, MAX_ATRASO)
    assert estado == "atrasado"
    por_hid = {d["hidrofono"]: d for d in detalle}
    assert por_hid["44"]["estado"] == "sin_datos"
    assert por_hid["44"]["ultima_grabacion"] is None
    assert por_hid["44"]["clips"] == 0


def test_sin_ninguna_fila_ninguno_esta_sano():
    estado, detalle = app_mod._diagnostico([], AHORA, MAX_ATRASO)
    assert estado == "atrasado"
    assert all(d["estado"] == "sin_datos" for d in detalle)
    assert len(detalle) == len(app_mod.HIDROFONOS)


def test_el_umbral_es_inclusivo():
    """Justo en el limite cuenta como sano: si no, el estado parpadearia entre
    ok y atrasado en cada peticion cuando el ritmo roza el umbral."""
    assert app_mod._diagnostico([fila("38", 600), fila("44", 600)],
                                AHORA, MAX_ATRASO)[0] == "ok"
    assert app_mod._diagnostico([fila("38", 601), fila("44", 0)],
                                AHORA, MAX_ATRASO)[0] == "atrasado"


def test_informa_de_los_clips_con_error_sin_marcarlos_como_caida():
    """Un wav corrupto no significa que el sistema este caido: el dato se
    reporta para el diagnostico, pero no cambia el estado."""
    estado, detalle = app_mod._diagnostico(
        [fila("38", 30, n=100, n_error=7), fila("44", 30)], AHORA, MAX_ATRASO)
    assert estado == "ok"
    assert detalle[0]["errores"] == 7


def test_un_reloj_adelantado_da_atraso_negativo_y_no_se_recorta():
    """Se deja tal cual en vez de saturar a 0: que la hora del nombre del
    archivo vaya por delante del reloj del servidor es un problema real (y
    afecta a los filtros por fecha), asi que conviene verlo."""
    _estado, detalle = app_mod._diagnostico(
        [fila("38", -120), fila("44", 30)], AHORA, MAX_ATRASO)
    assert detalle[0]["atraso_s"] == -120
    assert detalle[0]["estado"] == "ok"


def test_los_hidrofonos_salen_siempre_en_el_mismo_orden():
    """El orden viene de HIDROFONOS, no de lo que devuelva MySQL: un informe
    que cambia de orden entre peticiones es incomodo de leer y de diffear."""
    _estado, detalle = app_mod._diagnostico(
        [fila("44", 30), fila("38", 30)], AHORA, MAX_ATRASO)
    assert [d["hidrofono"] for d in detalle] == list(app_mod.HIDROFONOS)


class TestEndpoint:
    def test_devuelve_503_y_estado_sin_bd_si_mysql_no_responde(self, monkeypatch):
        """El codigo HTTP es la respuesta corta para un monitor que solo mira
        si hay 200."""
        def explota(_desde):
            raise RuntimeError("MySQL server has gone away")
        monkeypatch.setattr(app_mod.db, "estado_por_hidrofono", explota)

        resp = app_mod.app.test_client().get("/api/salud")
        assert resp.status_code == 503
        assert resp.get_json()["estado"] == "sin_bd"

    def test_200_cuando_todo_va_bien(self, monkeypatch):
        monkeypatch.setattr(app_mod.db, "estado_por_hidrofono",
                            lambda _d: [{"hidrofono": h,
                                         "ultima_grabacion": datetime.now(),
                                         "ultimo_procesado": datetime.now(),
                                         "n": 10, "n_error": 0}
                                        for h in app_mod.HIDROFONOS])
        resp = app_mod.app.test_client().get("/api/salud")
        assert resp.status_code == 200
        assert resp.get_json()["estado"] == "ok"

    def test_503_cuando_hay_un_hidrofono_mudo(self, monkeypatch):
        monkeypatch.setattr(app_mod.db, "estado_por_hidrofono",
                            lambda _d: [{"hidrofono": app_mod.HIDROFONOS[0],
                                         "ultima_grabacion": datetime.now(),
                                         "ultimo_procesado": datetime.now(),
                                         "n": 10, "n_error": 0}])
        resp = app_mod.app.test_client().get("/api/salud")
        assert resp.status_code == 503
        cuerpo = resp.get_json()
        assert cuerpo["estado"] == "atrasado"
        assert cuerpo["hidrofonos"][1]["estado"] == "sin_datos"
