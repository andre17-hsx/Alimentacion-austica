"""Almacen CSV de las predicciones de varios modelos sobre los mismos clips.

Lo que se protege aqui es la idempotencia por (ruta, modelo). Si se rompe,
correr dos veces el mismo dia deja cada clip duplicado y la pantalla
/comparacion cuenta mal las discrepancias -- que es justo el numero por el que
se decide si un modelo entra a produccion.
"""
from datetime import datetime

import comparaciones


def fila(ruta="C:/a/clip1.wav", modelo="base", hora=None, eating=0.9, aireacion=0.1,
         clasificacion="eating", deteccion_id=1, hidrofono="38"):
    return {
        "deteccion_id": deteccion_id,
        "ruta": ruta,
        "archivo": ruta.rsplit("/", 1)[-1],
        "hidrofono": hidrofono,
        "hora_grabacion": hora or datetime(2026, 6, 12, 9, 0, 0),
        "modelo": modelo,
        "conf_eating": eating,
        "conf_aireacion": aireacion,
        "clasificacion": clasificacion,
    }


def test_leer_un_csv_inexistente_devuelve_lista_vacia(tmp_path):
    """Es el estado NORMAL antes de la primera corrida, no un error."""
    assert comparaciones.leer(str(tmp_path / "no_existe.csv")) == []


def test_roundtrip_conserva_tipos(tmp_path):
    """hora_grabacion vuelve como datetime y las confianzas como float: la
    pantalla hace aritmetica con ellos, no concatenacion."""
    path = str(tmp_path / "p.csv")
    comparaciones.guardar([fila()], path)
    (leida,) = comparaciones.leer(path)

    assert isinstance(leida["hora_grabacion"], datetime)
    assert leida["hora_grabacion"] == datetime(2026, 6, 12, 9, 0, 0)
    assert leida["conf_eating"] == 0.9
    assert leida["deteccion_id"] == 1
    assert leida["modelo"] == "base"


def test_reescribir_el_mismo_clip_y_modelo_actualiza_en_vez_de_duplicar(tmp_path):
    path = str(tmp_path / "p.csv")
    comparaciones.guardar([fila(eating=0.9)], path)
    comparaciones.guardar([fila(eating=0.2, clasificacion="repose")], path)

    filas = comparaciones.leer(path)
    assert len(filas) == 1
    assert filas[0]["conf_eating"] == 0.2
    assert filas[0]["clasificacion"] == "repose"


def test_el_mismo_clip_con_otro_modelo_es_otra_fila(tmp_path):
    """El formato es LARGO: una fila por (clip, modelo). Es lo que permite
    agregar un tercer modelo sin tocar las filas de los otros dos."""
    path = str(tmp_path / "p.csv")
    comparaciones.guardar([fila(modelo="base")], path)
    comparaciones.guardar([fila(modelo="candidato")], path)

    filas = comparaciones.leer(path)
    assert len(filas) == 2
    assert {f["modelo"] for f in filas} == {"base", "candidato"}


def test_guardar_devuelve_el_total_del_archivo_no_lo_recien_escrito(tmp_path):
    path = str(tmp_path / "p.csv")
    assert comparaciones.guardar([fila(ruta="C:/a/1.wav")], path) == 1
    assert comparaciones.guardar([fila(ruta="C:/a/2.wav", deteccion_id=2)], path) == 2


def test_orden_estable_por_hidrofono_hora_y_modelo(tmp_path):
    """Las filas que se comparan quedan pegadas al abrir el CSV a mano."""
    path = str(tmp_path / "p.csv")
    comparaciones.guardar([
        fila(ruta="C:/a/2.wav", modelo="candidato", hora=datetime(2026, 6, 12, 10, 0)),
        fila(ruta="C:/a/1.wav", modelo="candidato", hora=datetime(2026, 6, 12, 9, 0)),
        fila(ruta="C:/a/1.wav", modelo="base", hora=datetime(2026, 6, 12, 9, 0)),
    ], path)

    filas = comparaciones.leer(path)
    assert [(f["archivo"], f["modelo"]) for f in filas] == [
        ("1.wav", "base"), ("1.wav", "candidato"), ("2.wav", "candidato")]


def test_una_fila_corrupta_se_salta_sin_tumbar_la_lectura(tmp_path):
    """Una edicion a mano o un corte a mitad de escritura no debe dejar la
    pantalla en blanco: se pierde esa fila, no el archivo."""
    path = tmp_path / "p.csv"
    comparaciones.guardar([fila(ruta="C:/a/1.wav")], str(path))
    with open(path, "a", encoding="utf-8", newline="") as fh:
        fh.write("9,C:/a/2.wav,2.wav,38,no-es-una-fecha,base,0.1,0.2,repose\n")

    filas = comparaciones.leer(str(path))
    assert len(filas) == 1
    assert filas[0]["archivo"] == "1.wav"


def test_modelos_y_dias_resumen_lo_que_hay(tmp_path):
    """Son los que pueblan los selectores de la pantalla."""
    path = str(tmp_path / "p.csv")
    comparaciones.guardar([
        fila(ruta="C:/a/1.wav", modelo="candidato", hora=datetime(2026, 6, 11, 9, 0)),
        fila(ruta="C:/a/2.wav", modelo="base", hora=datetime(2026, 6, 12, 9, 0)),
    ], path)

    filas = comparaciones.leer(path)
    assert comparaciones.modelos(filas) == ["base", "candidato"]      # alfabetico
    assert [d.isoformat() for d in comparaciones.dias(filas)] == [
        "2026-06-12", "2026-06-11"]                                   # mas reciente primero


def test_guardar_crea_la_carpeta_si_no_existe(tmp_path):
    """La ruta por defecto (Monitor/comparaciones/) no esta en el repo."""
    path = str(tmp_path / "nueva" / "sub" / "p.csv")
    comparaciones.guardar([fila()], path)
    assert comparaciones.leer(path)


def test_no_deja_temporales_tras_una_escritura_correcta(tmp_path):
    """La escritura va a un .tmp y se renombra; si el renombrado se saltara,
    el CSV anterior quedaria intacto y nadie veria los datos nuevos."""
    path = tmp_path / "p.csv"
    comparaciones.guardar([fila()], str(path))
    assert [p.name for p in tmp_path.iterdir()] == ["p.csv"]
