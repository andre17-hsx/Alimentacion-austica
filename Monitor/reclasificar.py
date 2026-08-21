"""
Recalcula la columna `clasificacion` de todas las filas con los umbrales actuales.

Uso:
    python reclasificar.py                       # usa los umbrales del .env
    python reclasificar.py --eating 0.8 --aireador 0.6
    python reclasificar.py --eating 0.8 --simular

Para que existe: la etiqueta de 4 clases es funcion pura de las dos
probabilidades crudas, que si se guardan en la BD. Asi que cuando se calibren
los umbrales de verdad, NO hay que volver a correr el modelo sobre miles de
audios: basta con recorrer la tabla y reescribir esta columna. Es cuestion de
segundos en vez de horas.

No carga TensorFlow.
"""
import argparse

import db
from clasificacion import clasificar
from monitor_config import UMBRAL_EATING, UMBRAL_AIREADOR


def main():
    ap = argparse.ArgumentParser(description="Recalcula la columna clasificacion.")
    ap.add_argument("--eating", type=float, default=UMBRAL_EATING, help="umbral de eating")
    ap.add_argument("--aireador", type=float, default=UMBRAL_AIREADOR, help="umbral de aireacion")
    ap.add_argument("--simular", action="store_true",
                    help="mostrar cuantas filas cambiarian, sin escribir")
    args = ap.parse_args()

    print(f"Umbrales: eating >= {args.eating}   aireacion >= {args.aireador}")

    with db.conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, conf_eating, conf_aireacion, clasificacion "
                "FROM detecciones WHERE estado = 'ok'"
            )
            filas = cur.fetchall()

        cambios = []
        for f in filas:
            nueva = clasificar(f["conf_aireacion"], f["conf_eating"],
                               umbral_aireador=args.aireador, umbral_eating=args.eating)
            if nueva != f["clasificacion"]:
                cambios.append((nueva, f["id"]))

        print(f"{len(filas)} fila(s) revisadas, {len(cambios)} cambiarian de etiqueta.")

        if args.simular:
            print("[simulacion] nada fue escrito.")
            return
        if not cambios:
            print("Nada que actualizar.")
            return

        with conn.cursor() as cur:
            cur.executemany("UPDATE detecciones SET clasificacion = %s WHERE id = %s", cambios)
        print(f"Listo: {len(cambios)} fila(s) actualizadas.")
        print("Recuerda dejar los umbrales tambien en Monitor/.env para que el "
              "watcher use los mismos de aqui en adelante.")


if __name__ == "__main__":
    main()
