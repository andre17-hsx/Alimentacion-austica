"""
Por que el watcher no procesa nada.

Hace exactamente lo que hace una pasada del watcher, pero contando y diciendo
todo en voz alta: que raices mira, cuantos archivos ve, cuantos descarta por ya
estar en la BD, y que hay realmente en las carpetas que ignora.

Uso:
    python diagnostico_watcher.py

No toca la BD ni carga TensorFlow: es seguro correrlo con el watcher vivo.
"""
import os
import time
from collections import Counter

import db
from monitor_config import AUDIO_ROOTS, AUDIO_EXTENSIONS


def recorrer(raiz):
    """Como escaner._listar_una_raiz, pero anotando errores, extensiones y
    tiempos, y avisando por pantalla mientras avanza.

    El progreso no es cosmetico: sobre una unidad de red este recorrido puede
    tardar muchos minutos, y un script mudo durante ese rato es indistinguible
    de uno colgado -- que es exactamente el problema que vinimos a diagnosticar.
    """
    audios, otras, errores = [], Counter(), []
    carpetas = 0
    inicio = time.time()
    ultimo_aviso = inicio
    pila = [raiz]
    while pila:
        actual = pila.pop()
        carpetas += 1
        try:
            with os.scandir(actual) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        pila.append(entry.path)
                    elif entry.name.lower().endswith(AUDIO_EXTENSIONS):
                        # Un solo stat() por archivo: en un share de red cada
                        # llamada es un ida y vuelta, y son decenas de miles.
                        try:
                            st = entry.stat()
                        except OSError:
                            continue
                        audios.append((entry.path, st.st_size, st.st_mtime))
                    else:
                        otras[os.path.splitext(entry.name)[1].lower() or "(sin extension)"] += 1
        except OSError as e:
            errores.append((actual, e))

        if time.time() - ultimo_aviso >= 5:
            ultimo_aviso = time.time()
            print(f"    ... {carpetas} carpetas, {len(audios)} audios, "
                  f"{time.time()-inicio:.0f}s (faltan >={len(pila)} carpetas)", flush=True)

    return audios, otras, errores, time.time() - inicio, carpetas


def main():
    print(f"Extensiones que el watcher acepta: {AUDIO_EXTENSIONS}\n")

    try:
        procesadas = db.rutas_registradas()
        print(f"Rutas ya registradas en la BD: {len(procesadas)}\n")
    except Exception as e:
        print(f"[!] No se pudo leer la BD ({e}); se sigue sin ese chequeo.\n")
        procesadas = set()

    ahora = time.time()
    for hid, raiz in AUDIO_ROOTS:
        print(f"=== Raiz: {raiz}" + (f"   (hidrofono {hid})" if hid else ""))
        if not os.path.isdir(raiz):
            print("    [!] NO EXISTE o no es una carpeta.\n")
            continue

        audios, otras, errores, segundos, carpetas = recorrer(raiz)
        nuevos = [a for a in audios if db.normalizar_ruta(a[0]) not in procesadas]
        recientes = [a for a in audios if ahora - a[2] < 600]

        por_archivo = (segundos / len(audios) * 1000) if audios else 0
        print(f"    Recorrido          : {segundos:.1f}s en {carpetas} carpetas "
              f"({por_archivo:.1f} ms/archivo)   <-- >1 ms/archivo huele a unidad de red")
        print(f"    Audios encontrados : {len(audios)}")
        print(f"    Ya en la BD        : {len(audios) - len(nuevos)}")
        print(f"    Pendientes         : {len(nuevos)}   <-- si es 0, el watcher no tiene nada que hacer")
        print(f"    Modificados <10min : {len(recientes)}   <-- si es 0, aqui NO estan llegando los audios nuevos")

        if otras:
            print(f"    Archivos ignorados por extension: {dict(otras.most_common(10))}")
        for carpeta, e in errores[:10]:
            print(f"    [!] Carpeta ilegible: {carpeta}  ({e})")
        if len(errores) > 10:
            print(f"    [!] ... y {len(errores) - 10} carpetas ilegibles mas")

        for ruta, tamano, mtime in sorted(audios, key=lambda a: a[2], reverse=True)[:5]:
            marca = "PENDIENTE" if db.normalizar_ruta(ruta) not in procesadas else "en BD"
            print(f"    {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime))}  "
                  f"{tamano:>10} B  {marca}  {ruta}")
        print()


if __name__ == "__main__":
    main()
