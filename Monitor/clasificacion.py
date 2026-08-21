"""
Convierte las 2 salidas independientes del modelo en una etiqueta de 4 clases.

El modelo NO es un clasificador de 4 clases con softmax: son dos cabezas
sigmoides independientes, `aireador` y `eating`. La etiqueta sale de cruzarlas,
exactamente el mismo mapeo que usa el entrenamiento en
../Modelo/model/dataset.py (LABEL_TO_BINARY) y la evaluacion en
../Modelo/model/evaluate.py.

Esta columna es deliberadamente provisional: los umbrales todavia no estan
calibrados. Como es funcion pura de las dos probabilidades (que si se guardan
crudas en la BD), la columna entera se puede recalcular despues con
reclasificar.py sin volver a correr el modelo sobre los audios.
"""
from monitor_config import UMBRAL_EATING, UMBRAL_AIREADOR

# (aireador_on, eating_on) -> etiqueta
BINARIO_A_ETIQUETA = {
    (0, 0): "repose",
    (1, 0): "repose_aireation",
    (0, 1): "eating",
    (1, 1): "eating_aireation",
}


def clasificar(p_aireador, p_eating, umbral_aireador=None, umbral_eating=None):
    """(prob aireador, prob eating) -> 'repose' | 'repose_aireation' | 'eating' |
    'eating_aireation'."""
    ua = UMBRAL_AIREADOR if umbral_aireador is None else umbral_aireador
    ue = UMBRAL_EATING if umbral_eating is None else umbral_eating
    return BINARIO_A_ETIQUETA[(int(p_aireador >= ua), int(p_eating >= ue))]


if __name__ == "__main__":
    for pa, pe in [(0.01, 0.02), (0.98, 0.03), (0.04, 0.91), (0.88, 0.95), (0.5, 0.5)]:
        print(f"aireador={pa:.2f} eating={pe:.2f} -> {clasificar(pa, pe)}")
