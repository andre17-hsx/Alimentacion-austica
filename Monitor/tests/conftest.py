"""Hace importables los modulos de Monitor/ desde los tests.

Los modulos del monitor se importan planos (`import db`, `import filenames`),
lo que funciona porque los comandos se lanzan desde dentro de Monitor/. pytest,
en cambio, mete en sys.path la carpeta del archivo de test -- es decir esta --,
no la de arriba. Sin este insert, `import db` falla aunque los tests esten al
lado del codigo.

Ninguno de estos tests toca MySQL ni carga TensorFlow: solo funciones puras.
Es a proposito -- una suite que necesita infraestructura no se corre, y una que
no se corre no protege nada.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
