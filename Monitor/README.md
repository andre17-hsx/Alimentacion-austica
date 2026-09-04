# Monitor — clasificación en producción y dashboard

Esta carpeta pone a trabajar el modelo ya entrenado que vive en
`../Modelo/trained_model/best_model.keras`. **Aquí no se entrena nada.**

Tres piezas:

1. **`watcher.py`** — proceso que vigila la carpeta de audios, clasifica cada clip nuevo
   y guarda el resultado en MySQL.
2. **`app.py`** — dashboard web: una tabla con filtro por hidrófono y paginación.
3. **`backfill.py`** — carga el histórico de los últimos N días.

```
Audios nuevos ──► watcher.py ──► MySQL ──► app.py ──► navegador
                  (carga TF)              (sin TF)
```

---

## Las dos confianzas (leer esto antes de interpretar la tabla)

El modelo **no** es un clasificador de 4 clases con softmax. Son **dos cabezas sigmoides
independientes**:

| Columna | Qué es |
|---|---|
| `Conf. eating` | p(hay alimentación) |
| `Conf. aireación` | p(el aireador está encendido) |

**No suman 100 %** y no son la confianza de la etiqueta combinada. Un clip puede tener
90 % de eating y 90 % de aireación a la vez: significa "está comiendo *y* el aireador
está prendido".

La columna **`Clasificación` es provisional**: sale de aplicar umbrales
(`UMBRAL_EATING`, `UMBRAL_AIREADOR`, por defecto 0.5) a esas dos probabilidades, con el
mismo mapeo que usa `../Modelo/model/evaluate.py`. Todavía no están calibrados.

Como es función pura de las dos probabilidades crudas —que sí se guardan en la BD— cuando
se calibren los umbrales **no hay que volver a correr el modelo**: basta con

```bash
python reclasificar.py --eating 0.8 --aireador 0.6
```

que reescribe la columna entera en segundos en vez de horas.

---

## Instalación

Requiere **Python 3.12** (o 3.10/3.11). TensorFlow no publica wheel para 3.13/3.14.

```bash
pip install -r ../Modelo/requirements.txt
pip install -r requirements.txt
```

Si la máquina **solo** va a servir el dashboard (sin watcher), basta con
`pip install -r requirements.txt` — `app.py` no importa TensorFlow.

### Base de datos

```bash
mysql -u root -p < schema.sql
```

### Configuración

```bash
cp .env.example .env
```

Edita `.env` con la ruta de los audios y las credenciales de MySQL. **`.env` no se sube a
git** (ya está en `.gitignore`).

| Variable | Para qué |
|---|---|
| `AUDIO_ROOT` | raíz de los audios (ej. `C:\Users\Administrador\configs\Audios`) |
| `MYSQL_*` | conexión a la base |
| `UMBRAL_EATING` / `UMBRAL_AIREADOR` | umbrales de la columna `Clasificación` |
| `INTERVALO_POLLING_S` | cada cuánto revisa la carpeta el watcher (default 15 s) |
| `DASHBOARD_PORT` | puerto del dashboard (default 8050) |
| `DASHBOARD_POR_PAGINA` | filas por página al abrir (default 50) |
| `DASHBOARD_MAX_FILAS` | tope duro de filas por petición (default 500) |

---

## Uso

Probar un audio suelto (útil para verificar que todo quedó bien conectado):

```bash
python predict.py "C:\ruta\a\38test_06_06_2026 09_28_32 - 09_29_02.wav"
```

Cargar el histórico de un rango de fechas. Mide primero con `--simular`, que no
carga el modelo ni escribe nada:

```bash
python backfill.py --desde 2026-08-18 --hasta 2026-08-20 --simular
```

```bash
python backfill.py --desde 2026-08-18 --hasta 2026-08-20
```

`--desde` y `--hasta` son días completos e **inclusivos**: `--hasta 2026-08-20`
incluye todo el día 20. También existe `--dias N` como atajo, pero cuenta
*horas hacia atrás desde ahora mismo*, no días naturales: a las 15:00,
`--dias 1` arranca ayer a las 15:00.

Si el rango sale vacío, el comando dice qué fechas sí hay en disco.

**Sobre la lentitud del escaneo**: el árbol se recorre entero antes de filtrar,
porque los nombres de las carpetas no son predecibles (el mes puede ser `08` o
`agosto`). Con un archivo histórico grande eso tarda, y por eso hay un contador
de progreso cada 20 000 archivos. Si solo quieres un día concreto y sabes su
carpeta, pásala con `--raiz` y te saltas el recorrido completo:

```bash
python backfill.py --raiz "C:/Users/Administrador/configs/Audios/2026/agosto/18_08_2026" --desde 2026-08-18 --hasta 2026-08-18
```

Arrancar el watcher (déjalo corriendo):

```bash
python watcher.py
```

Arrancar el dashboard:

```bash
python app.py
```

Y abrir `http://localhost:8050`.

---

## El dashboard

Una sola tabla, con tres controles arriba:

- **Hidrófono** — `Todos` / `38` / `44`.
- **Fecha** — por defecto el día de hoy.
- **Mostrar** — 25, 50, 100 o 200 audios por página.

Abajo, la paginación: primera / anterior / siguiente / última, con el rango
visible (`1–50 de 154`). Cambiar cualquier filtro vuelve a la página 1.

### La línea de tiempo

Sobre la tabla, una franja vertical por clip. **La altura es un porcentaje de
confianza y el color dice de qué se trata**, según una única regla
(`reglaDeDibujo` en la plantilla):

| condición | altura | color |
|---|---|---|
| `conf_eating >= UMBRAL_EATING` | confianza de eating | **verde** |
| si no | confianza de aireación | el de su clase (**azul** / **gris**) |

La regla es cerrada: como la clasificación sale de los mismos umbrales, cuando
eating supera el umbral la clase solo puede ser `eating` o `eating_aireation`
—ambas verdes aquí—, y cuando no lo supera solo puede ser `repose_aireation` o
`repose`. Por eso el gráfico usa **3 colores y la tabla 4**: el turquesa de
`eating_aireation` se funde con el verde en el gráfico, a propósito — de un
vistazo, verde = está comiendo, sin importar el aireador.

El eje **siempre representa el día 00:00–24:00**. El zoom (`+` `−`, `‹` `›`,
`24h`) solo recorta qué tramo se ve; nunca cambia el marco, así dos días son
comparables sin leer las etiquetas.

El gráfico usa `/api/grafico`, un endpoint aparte del de la tabla: la tabla está
paginada y el gráfico no debe estarlo — una línea de tiempo de "las 50 filas que
ahora se ven" no diría nada sobre la jornada.

La tabla se refresca sola cada `DASHBOARD_REFRESH_S` segundos sin recargar la
página, respetando el filtro y la página en la que estés.

Un par de detalles que importan si algún día se toca esta parte:

- El **conteo por clase** (los chips de arriba) se calcula sobre el filtro
  completo, no sobre la página visible: el resumen del día no debe cambiar al
  pasar de página.
- El `ORDER BY` desempata por `id` además de por hora. Varios clips pueden
  compartir el mismo segundo de grabación, y sin un criterio estable una misma
  fila podría salir en dos páginas distintas (o en ninguna).
- `DASHBOARD_MAX_FILAS` es un tope duro: protege al servidor de un
  `?por_pagina=999999` que se traería el histórico entero de un día en una sola
  respuesta.

## Cómo funciona

### La hora de cada fila

Sale del **nombre del archivo**, no de la fecha del filesystem:

```
38test_06_06_2026 09_28_32 - 09_29_02.wav
^^     └─ DD_MM_YYYY ─┘ └hora inicio┘
hidrófono
```

La fecha es **DD_MM_YYYY**. La fecha del archivo (`mtime`) se usa solo si el nombre no
sigue la convención, y en ese caso el watcher lo anota en el log — porque una fecha de
filesystem se desfasa al copiar o mover el archivo.

El id de hidrófono se toma de la carpeta contenedora (`.../38/`, `.../44/`) y, si esa
carpeta no es un hidrófono conocido, del prefijo del nombre.

### El recorrido de carpetas

Es **recursivo** y no interpreta los nombres de las carpetas. En el servidor el árbol es
`año/mes/día/hidrófono`, pero si mañana el mes pasa de `06` a `Junio`, o se agrega un
nivel, esto sigue funcionando igual.

### Por qué no se duplican filas

La tabla tiene `UNIQUE KEY uq_ruta (ruta)` y las escrituras son
`INSERT ... ON DUPLICATE KEY UPDATE`. Reiniciar el watcher, o correr el backfill dos
veces, actualiza la fila en vez de duplicarla. El watcher siembra su estado desde la BD
al arrancar, así que tampoco reprocesa nada.

### Archivos a medio escribir

Un clip solo se clasifica cuando su tamaño es **idéntico en dos pasadas consecutivas**.
Sin esto se clasificarían grabaciones truncadas y el resultado sería basura.

### Audios corruptos

No se ignoran en silencio: se guardan con `estado = 'error'` y el detalle, y el dashboard
los muestra en su propia fila. Si se ignoraran, el watcher los reintentaría en cada pasada
para siempre y nadie se enteraría de que hay archivos ilegibles.

### Consumo de CPU y RAM

El servidor tiene 4 núcleos compartidos con la VM de producción. Por eso:

- El **watcher es el único proceso que carga TensorFlow**, y lo carga **una sola vez** al
  arrancar. Nunca un proceso por archivo.
- `app.py` no importa TensorFlow: solo lee de MySQL.
- Los hilos de TF están limitados por `TF_MAX_CPU_THREADS` (default 2), igual que en el
  entrenamiento.

---

## Archivos

| Archivo | Qué hace |
|---|---|
| `monitor_config.py` | configuración; lee `.env` |
| `rangos.py` | rangos de fechas de los scripts (`--dia`, `--desde/--hasta`, `--dias`) |
| `filenames.py` | nombre de archivo → hidrófono + hora de grabación |
| `predict.py` | carga el modelo y clasifica un WAV |
| `clasificacion.py` | dos probabilidades → etiqueta de 4 clases |
| `escaner.py` | recorrido de carpetas + procesar-y-guardar (compartido) |
| `db.py` | acceso a MySQL |
| `watcher.py` | vigilancia continua |
| `backfill.py` | carga del histórico |
| `reclasificar.py` | recalcula `Clasificación` con otros umbrales |
| `comparaciones.py` | almacén CSV de las predicciones de varios modelos |
| `comparar_modelos.py` | evalúa un modelo sobre clips ya registrados, para compararlo |
| `app.py` | dashboard web |
| `static/comun.js` | reproductor, paginación y utilidades que comparten las dos pantallas |
| `templates/_reproductor.html`, `_paginacion.html` | parciales compartidos por las dos pantallas |
| `schema.sql` | esquema de la base |
| `tests/` | suite de pytest (no toca MySQL ni TensorFlow) |

> **Nota sobre el nombre `monitor_config.py`**: no se llama `config.py` a propósito. Los
> módulos de `../Modelo/` hacen `from config import ...` esperando *su* configuración de
> entrenamiento; un `config.py` aquí les llegaría primero por `sys.path` y rompería la
> extracción de features.

---

## Saber si el sistema está vivo (`/api/salud`)

```bash
curl -i http://localhost:8050/api/salud
```

Hasta ahora, la única señal de que el watcher se había caído era un hueco en la línea de
tiempo — indistinguible de "no hubo grabaciones". Este endpoint da algo concreto a lo que
apuntar un monitor o una tarea programada.

El **código HTTP** es la respuesta corta:

| Código | Significa |
|---|---|
| `200` | los dos hidrófonos tienen detecciones recientes |
| `503` | alguno atrasado o sin datos, o MySQL no responde |

El cuerpo trae el detalle **por hidrófono** (última grabación, atraso en segundos, clips y
errores en la ventana). Es por hidrófono a propósito: con un único máximo global, el
sistema sigue pareciendo sano mientras uno de los dos equipos lleva horas mudo.

El umbral es `SALUD_MAX_ATRASO_S` del `.env` (10 min por defecto), holgado frente al ritmo
real para que un pico de CPU no dispare una alarma. **Ojo** si algún día la grabación deja
de ser 24/7: en una parada nocturna programada daría `atrasado` toda la noche.

No comprueba el watcher directamente, sino que **estén entrando filas** — un watcher vivo
que no escribe nada es igual de inútil que uno muerto.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

Se corren **desde `Monitor/`** (como todo lo demás: los módulos se importan planos).

La suite cubre solo **funciones puras**: parseo de nombres, umbrales de clasificación,
normalización de rutas, el CSV de comparaciones, el parseo de `AUDIO_ROOTS`, los rangos de
fechas de `backfill`/`comparar_modelos`, la lectura de parámetros de la URL y —lo más
importante— `_ruta_permitida`, que es la barrera que impide que `/api/audio` sirva
cualquier archivo del disco.

No toca MySQL ni carga TensorFlow **a propósito**: una suite que necesita infraestructura
no se corre, y una que no se corre no protege nada. Tarda menos de un segundo, así que no
hay excusa para no lanzarla antes de cada commit.

---

## Dejarlo corriendo permanentemente

`watcher.py` y `app.py` se lanzan a mano. Para que sobrevivan a un reinicio del servidor,
regístralos como servicios de Windows (por ejemplo con NSSM) o como tareas programadas
"al iniciar el sistema". Eso no está automatizado aquí.
