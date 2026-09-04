r"""monitor_config._parsear_raices: '38=C:\a ; 44=C:\b' -> [(hid, ruta), ...].

Es la forma recomendada de configurar AUDIO_ROOTS porque fija el hidrofono por
RUTA. Si el parseo se equivoca, las detecciones se guardan con el hidrofono
del otro estanque -- un error que el dashboard muestra como datos perfectamente
normales.
"""
import monitor_config as cfg


def test_una_sola_raiz_sin_prefijo():
    assert cfg._parsear_raices(r"C:\Audios") == [(None, r"C:\Audios")]


def test_varias_raices_con_hidrofono_declarado():
    assert cfg._parsear_raices(r"38=C:\A38 ; 44=C:\A44") == [
        ("38", r"C:\A38"), ("44", r"C:\A44")]


def test_se_toleran_espacios_y_puntoycoma_sobrante():
    assert cfg._parsear_raices(r"  38=C:\A38 ;  ; 44=C:\A44  ; ") == [
        ("38", r"C:\A38"), ("44", r"C:\A44")]


def test_una_ruta_con_igual_no_se_parte_como_si_fuera_un_prefijo():
    """El "=" solo cuenta como separador si lo de la izquierda PARECE un id:
    corto y sin separadores de ruta. Sin esa condicion, una carpeta llamada
    "C:\\datos=2026" perderia su nombre."""
    valor = r"C:\datos=2026\Audios"
    assert cfg._parsear_raices(valor) == [(None, valor)]


def test_un_prefijo_demasiado_largo_no_se_toma_como_hidrofono():
    valor = r"unaclavelarguisima=C:\Audios"
    assert cfg._parsear_raices(valor) == [(None, valor)]


def test_prefijo_sin_ruta_no_se_toma_como_hidrofono():
    assert cfg._parsear_raices("38=") == [(None, "38=")]


def test_cadena_vacia_no_produce_raices():
    assert cfg._parsear_raices("") == []
    assert cfg._parsear_raices("  ;  ") == []


def test_mezclar_raices_con_y_sin_hidrofono():
    """Legitimo: una carpeta declarada y otra donde se deduce del nombre."""
    assert cfg._parsear_raices(r"38=C:\A38 ; C:\Sueltos") == [
        ("38", r"C:\A38"), (None, r"C:\Sueltos")]


class TestLectoresDeEntorno:
    def test_env_int_cae_al_defecto_si_el_valor_no_es_un_numero(self, monkeypatch):
        """Un .env mal escrito no debe impedir que el servicio arranque."""
        monkeypatch.setenv("UNA_VAR_DE_PRUEBA", "no-es-un-numero")
        assert cfg._env_int("UNA_VAR_DE_PRUEBA", 42) == 42

    def test_env_int_lee_el_valor_cuando_es_valido(self, monkeypatch):
        monkeypatch.setenv("UNA_VAR_DE_PRUEBA", "7")
        assert cfg._env_int("UNA_VAR_DE_PRUEBA", 42) == 7

    def test_una_variable_vacia_cuenta_como_ausente(self, monkeypatch):
        """VAR= en el .env significa "no configurado", no "cadena vacia": si no,
        una linea a medio borrar dejaria MODEL_PATH apuntando a ''."""
        monkeypatch.setenv("UNA_VAR_DE_PRUEBA", "")
        assert cfg._env("UNA_VAR_DE_PRUEBA", "defecto") == "defecto"

    def test_env_float_cae_al_defecto_si_no_es_un_numero(self, monkeypatch):
        monkeypatch.setenv("UNA_VAR_DE_PRUEBA", "")
        assert cfg._env_float("UNA_VAR_DE_PRUEBA", 0.5) == 0.5
