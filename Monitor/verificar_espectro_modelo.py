"""
Comprueba que espectro_modelo.log_mel() da LO MISMO que tf_features, que es lo
que entra a la red.

Uso (en el servidor, donde hay TensorFlow):
    python verificar_espectro_modelo.py "C:/ruta/a/un/clip.wav" [mas clips...]

Cuando correrlo: una vez al desplegar la vista "Modelo" del dashboard, y cada
vez que se toque el pipeline de features (tf_features.py, preprocess.py o los
parametros de STFT/mel en ../Modelo/config.py). Si esto falla, la vista del
dashboard esta mostrando algo que el modelo NO ve, y hay que arreglar
espectro_modelo.py antes de sacar conclusiones mirandola.

Tolerancia: TF calcula en float32 de punta a punta y numpy pasa por float64 en
la FFT, asi que una diferencia de ~1e-5 en el logaritmo es normal. Se exige
menos de 1e-3, que en la imagen es indistinguible.
"""
import os
import sys

import numpy as np

TOLERANCIA = 1e-3


def main(rutas):
    import espectro_modelo
    # Se importa DESPUES de espectro_modelo, que ya dejo en sys.path las
    # carpetas del modelo con su config.py.
    sys.path.append(os.path.join(espectro_modelo._REPO_ROOT, "Modelo", "model"))
    from tf_features import extract_features

    fallos = 0
    for ruta in rutas:
        nuestro = espectro_modelo.log_mel(ruta)
        tf_spec, _aux = extract_features(ruta)
        de_tf = tf_spec.numpy()[..., 0]           # (frames, mels, 1) -> (frames, mels)

        if nuestro.shape != de_tf.shape:
            print(f"FALLA  {os.path.basename(ruta)}: forma {nuestro.shape} vs TF {de_tf.shape}")
            fallos += 1
            continue

        dif = np.abs(nuestro - de_tf)
        veredicto = "ok   " if dif.max() < TOLERANCIA else "FALLA"
        fallos += veredicto != "ok   "
        print(f"{veredicto}  {os.path.basename(ruta):55s}  "
              f"dif max={dif.max():.2e}  media={dif.mean():.2e}  "
              f"rango TF=[{de_tf.min():.2f}, {de_tf.max():.2f}]")

    print()
    if fallos:
        print(f"{fallos} clip(s) NO coinciden. La vista 'Modelo' del dashboard no es "
              f"fiable hasta arreglar espectro_modelo.py.")
        return 1
    print(f"Los {len(rutas)} clip(s) coinciden con tf_features (dif < {TOLERANCIA}). "
          f"La vista 'Modelo' muestra exactamente la entrada de la red.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1:]))
