"""Las 2 salidas sigmoides del modelo -> etiqueta de 4 clases.

Esta funcion es la que decide lo que el usuario ve escrito en la tabla y de que
color sale la barra del grafico. Es pura y de 5 lineas, asi que testearla es
casi gratis; el riesgo que cubre no lo es: invertir los dos argumentos produce
etiquetas plausibles pero cruzadas (eating donde habia aireador), y eso no se
detecta mirando el dashboard.
"""
import pytest

from clasificacion import BINARIO_A_ETIQUETA, clasificar


@pytest.mark.parametrize("p_aireador,p_eating,esperado", [
    (0.01, 0.02, "repose"),
    (0.98, 0.03, "repose_aireation"),
    (0.04, 0.91, "eating"),
    (0.88, 0.95, "eating_aireation"),
])
def test_las_cuatro_combinaciones(p_aireador, p_eating, esperado):
    assert clasificar(p_aireador, p_eating) == esperado


def test_el_orden_de_los_argumentos_es_aireador_primero():
    """Blindaje contra el error mas facil de cometer al llamarla.

    Con probabilidades cruzadas el resultado seria 'repose_aireation' en vez de
    'eating': una etiqueta perfectamente valida, solo que equivocada."""
    assert clasificar(0.9, 0.1) == "repose_aireation"
    assert clasificar(0.1, 0.9) == "eating"


def test_el_umbral_es_inclusivo():
    """>= y no >. Importa al calibrar: con un umbral de 0.8, una probabilidad
    de exactamente 0.8 cuenta como positiva."""
    assert clasificar(0.0, 0.5, umbral_eating=0.5) == "eating"
    assert clasificar(0.0, 0.49999, umbral_eating=0.5) == "repose"


def test_umbrales_explicitos_ignoran_los_del_env():
    """Es lo que permite a reclasificar.py --eating 0.8 recalcular la columna
    entera sin tocar el .env ni reiniciar nada."""
    assert clasificar(0.1, 0.7, umbral_eating=0.9) == "repose"
    assert clasificar(0.1, 0.7, umbral_eating=0.6) == "eating"


def test_la_tabla_de_mapeo_cubre_las_cuatro_combinaciones():
    """Si alguien quita una entrada, clasificar() lanzaria KeyError en
    produccion sobre un clip cualquiera."""
    assert set(BINARIO_A_ETIQUETA) == {(0, 0), (0, 1), (1, 0), (1, 1)}
