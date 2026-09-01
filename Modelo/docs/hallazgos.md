# Hallazgos y decisiones

Bitácora de investigaciones cerradas: qué se midió, qué salió y qué se decidió.
Lo más reciente arriba. Sirve para no repetir experimentos ya hechos y, sobre todo,
para no volver a proponer ideas que ya se descartaron con datos.

---

## 2026-09-01 — DEFINICIÓN: el forrajeo es `eating`. Qué pregunta responde cada capa

Decisión del responsable del proyecto. **Es una definición, no un hallazgo: no se discute
con datos, se acata.** Deja sin efecto varias conclusiones anteriores; lo que sigue detalla
cuáles.

### La definición

> El modelo debe funcionar y reconocer masticación **esté o no dentro del horario de
> alimentación**. Si hay forrajeo, está bien: se califica como `eating`, con su porcentaje
> de confianza.

Esto parte el sistema en dos capas con preguntas distintas:

| capa | pregunta | ¿el forrajeo cuenta? |
|---|---|---|
| **Modelo** | ¿hay masticación? | **Sí**, es `eating` |
| **Lazo de control** | ¿debo lanzar más alimento? | **No**, no debe disparar relanzamiento |

Es buena arquitectura: a cada capa se le pide lo que puede responder. El modelo nunca pudo
separar forrajeo de alimentación desde un clip aislado —son acústicamente el mismo sonido—
y ahora ya no se le pide.

### Consecuencia crítica: el riesgo se muda, no desaparece

El peligro de sobrealimentación **queda entero en el lazo de control**. Antes se intentaba
frenar dentro del modelo; ahora la detección por cambio contra la línea base de la sesión
(el factor ~4x) pasa de "importante" a **ser la única defensa que queda**.

**Si esa pieza no se construye, esta definición empeora el sistema.** No es opcional.

### Qué queda sin efecto

- **Tercera clase `foraging`**: descartada. Si el forrajeo es `eating`, la clase no está
  contaminada; está bien etiquetada.
- **Cuarentena de los 150 clips de `ultramix_eating` fuera de 9–22h**: no se hace. Están
  correctos.
- **Rehacer el `--self-test` de `feeding_intensity.py`**: innecesario. Los 8 clips de las
  08:xx que se juzgaron "eating real" a oído **eran eating real** bajo esta definición. La
  calibración no estaba mal.
- **Toda la línea de "la vara está torcida"**: no lo está.
- **La prohibición de correr `relabel_repose_to_baby_eating.py`**: se levanta. Ese script
  pasa de prohibido a ser la herramienta correcta — con revisión y con los ajustes que se
  describen abajo, no tal cual está.

### Qué se rompe y hay que arreglar

**El commit `425f60d` va ahora en contra de la definición.** Metió las sesiones de junio a
train **manteniéndolas como `repose`**, a propósito, como "negativos duros" para enseñarle
al modelo que la masticación de fondo *no* es eating. Bajo la definición nueva eso es
exactamente lo contrario de lo que se quiere: le enseña a llamar `repose` a clips con
masticación audible. **Hay que revisarlo.**

**`repose` ahora significa silencio real.** Cualquier clip de `repose` con masticación
audible está mal etiquetado — en junio y en cualquier otra fecha. Eso convierte la
auditoría de la clase `repose` en tarea de primer orden.

### Qué mejora solo

Los números del modelo eran mejores de lo que se reportaba. Los 115 falsos positivos de
junio (86% del total en test) **eran aciertos**. Al corregir etiquetas y reevaluar, la tasa
de FP baja sin tocar el modelo.

### Consecuencia nueva: la escala de intensidad sube de prioridad

Si el forrajeo entra como `eating` **con su porcentaje**, ese porcentaje es lo que el lazo
usará para decidir: el forrajeo debe leerse como intensidad **baja** y una tanda real como
**alta**. Deja de ser un adorno.

Y esa escala tiene un problema abierto: se apoya en `ratio_db`, que en régimen OFF tiene
AUC 0.682, mientras que `pct_active` no sirve como medida graduada porque no es monótona
(a masticación muy densa los propios clicks suben el piso de ruido y el valor baja). Hoy no
hay una buena métrica graduada para régimen OFF. Ese pendiente pasa a ser bloqueante.

### Qué NO cambia

- Detección por cambio + compuerta de ciclo: **sube a crítico**.
- Poder medir de forma confiable (validación cruzada por sesión): igual de crítico, y ahora
  además hay que re-medir todo con las etiquetas corregidas.
- Más sesiones, días, estanques e hidrófonos: igual.
- Todo lo relativo a bandas y preprocesamiento (sección de abajo): sin cambios.

---

## 2026-08-31 — Bandas de frecuencia: la referencia estaba mal puesta, pero no cambia la detección

### Punto de partida

El operador revisó audios y espectrogramas y acotó los rangos a oído:

- **Aireación: 700–4000 Hz**
- **Eating: 2000–10000 Hz**, hasta 12000 cuando es muy fuerte

De ahí salen dos zonas limpias: **4000–12000** es eating sin aireador encima, y
**700–2000** es aireador sin eating encima. La configuración de entonces no usaba
ninguna de las dos: `CLICK_BAND_HZ=(5000,12000)` y `REFERENCE_BAND_HZ=(1000,3000)`,
esta última **dentro** de la banda del aireador pero cortando en 3000, así que dejaba
fuera 3000–4000 Hz de ruido de aireador.

### Qué se midió

`sweep_click_bands.py` con 20 numeradores × 9 denominadores (150 combinaciones válidas),
dos corridas: una sobre todo el dataset y otra excluyendo las sesiones de junio
(`05_06`, `07_06`, `10_06`, `12_06`), cuyo `repose` es forrajeo.

### Resultado 1: el techo de la referencia en 4000 Hz es real

En régimen ON, **las 15 primeras combinaciones usan tope de referencia en 4 kHz**, sin
una sola excepción, en **ambas** corridas. `ratio_db` pasa de AUC 0.836 a 0.921.

La observación del operador era correcta: al cortar la referencia en 3000, la franja
3000–4000 de aireador se colaba en el numerador y ensuciaba el cociente.

### Resultado 2: la zona de solape 2000–4000 no aporta

Los numeradores `2-10k` y `2-12k` **no aparecen en ninguna tabla**, en ninguna corrida.
La parte de eating que solapa con el aireador contamina más de lo que aporta.

### Resultado 3: `8-16k` gana en ON por el motivo equivocado

`8-16k / 2-4k` daba el AUC más alto en ON (0.923). Pero contradice lo que se oye: la
masticación no es más fuerte ahí. Lo que hace `8-16k` es **maximizar la distancia al
aireador**, no capturar mejor la señal — por eso gana en ON y ni entra al top 15 en OFF.
Es una elección atada al espectro del aireador actual: si cambia el equipo o la ganancia,
se cae.

El holdout lo confirmó de forma brutal: **detección 16.4% en OFF y 7.0% en ON**, contra
68.6% y 41.9% de la configuración actual. Descartada.

### Resultado 4 (el importante): `ratio_db` no decide nada

`validate_index_holdout.py` comparó tres configuraciones de banda calibrando umbrales
solo en train y midiendo solo en test:

| régimen | bandas | detección | FP |
|---|---|---|---|
| OFF | `5-12k / 1-3k` (actual) | 68.6% | 0.1% |
| OFF | `5-12k / 2-4k` | **68.6%** | **0.1%** |
| OFF | `8-16k / 2-4k` | 16.4% | 0.0% |
| ON | `5-12k / 1-3k` (actual) | 41.9% | 0.6% |
| ON | `5-12k / 2-4k` | **41.9%** | **0.6%** |
| ON | `8-16k / 2-4k` | 7.0% | 0.0% |

Las dos primeras de cada régimen salen **idénticas hasta el decimal**. No es coincidencia:

- `pct_active` se calcula sobre la señal filtrada con `CLICK_BAND_HZ` **solamente**
  (`feeding_intensity.py`, cálculo de la envolvente). La banda de referencia no entra ahí.
- Las dos candidatas comparten numerador, así que su `pct_active` es idéntico.
- Lo único que cambia es `ratio_db` — y el resultado no se mueve.

**Conclusión: en el punto de operación, `ratio_db` está desactivado.** Los umbrales que
eligió la calibración lo delatan:

| régimen | umbral `ratio_db` elegido | umbral de mejor separación (barrido) |
|---|---|---|
| OFF | **−29.56** | −2.13 |
| ON | **−5.80** | −1.64 |

En OFF eligió un umbral 27 dB por debajo de la distribución: pasa todo. La calibración,
maximizando detección con FP ≤ 1%, descubrió sola que conviene **abrir `ratio_db` del todo
y decidir con `pct_active`**. Coincide con lo ya medido en `sweep_intensity_features.py`:
`pct_active_10` tiene AUC 0.954 en OFF contra 0.682 de `ratio_db`.

### Decisión

**No se cambia `config.py`.** La corrección de banda mejora `ratio_db` como separador,
pero `ratio_db` no manda en la detección, así que la mejora no llega a la decisión.

Queda pendiente evaluarlo aparte en los dos sitios donde `ratio_db` **sí** se usa:

1. **Variable auxiliar del modelo** (`tf_features.py`): ahí no hay umbral, la red la usa
   como quiera, y una versión con mejor separación plausiblemente ayuda.
2. **Escala de intensidad 0–100%** (`intensidad_pct`, `INTENSITY_SCALE_ANCHORS`): se usa
   por ser la única monótona a lo largo de una tanda, no por detectar.

En ambos casos el cambio obliga a recalibrar: `ratio_db` se desplaza **+6.1 dB en OFF y
+2.7 dB en ON** al mover la referencia a `2-4k`, así que las anclas de escala actuales
quedarían corridas.

### Advertencia sobre estas cifras

Cinco de los seis bloques del holdout salieron marcados como **calibración inestable**,
en direcciones opuestas:

- OFF: la detección **sube** 39.6 puntos de train a test (29.1% → 68.6%).
- ON: **baja** 16.4 puntos (58.3% → 41.9%).

La subida en OFF tiene explicación: junio está ahora en train (commit `425f60d`), cargado
de forrajeo como negativo duro. Eso fuerza umbrales conservadores para respetar el
FP ≤ 1%, y el test —dominado por `14_02_2026`, limpio y fácil— los cumple de sobra. No es
que el índice sea bueno: train y test dejaron de ser comparables.

En ON hay **43 clips de eating** en test. Ese 41.9% son 18 clips. No sirve para decidir.

### Idea descartada: filtro pasa-banda como preprocesamiento del modelo

Se propuso aplicar el pasa-banda antes del clasificador. **No aporta**, por dos razones:

1. La red no recibe la onda, recibe un log-mel de 128 bandas (`tf_features.py`). Filtrar
   antes es casi idéntico a poner en cero unas bandas mel que la red ya puede aprender a
   ignorar sola. No es información nueva, es quitarle opciones.
2. **Ya se intentó**: `MEL_FMIN_HZ=500` (commit `de48714`) recortaba la zona grave y hubo
   que revertirlo — el modelo estaba usando esa zona justo para descartar un falso
   positivo con hinchazón de baja frecuencia. Ver el comentario en `config.py`.

El filtro sí es el método correcto en `feeding_intensity.py`, donde no hay red que aprenda
nada sino una fórmula fija. Y la mejora igual llega al modelo por la vía de la variable
auxiliar, sin el riesgo de recortarle el espectro.

Si alguna vez se quiere revisitar la idea, la versión defendible **no es filtrar sino
redistribuir resolución**: hoy las 128 bandas mel cubren 50 Hz–20 kHz y por la escala
logarítmica salen aprox. ~24 bandas bajo 700 Hz, ~47 en 700–4000, ~31 en 5000–12000 y ~19
por encima de 12 kHz. Un tercio se gasta fuera de la zona útil, y arriba de 18 kHz el
reposo *sube* (ruido electrónico, documentado en `sweep_click_bands.py`). Bajar
`MEL_FMAX_HZ` a ~16000 es el recorte mejor fundamentado y no toca la zona grave que causó
la reversión anterior. Es un experimento de reentrenamiento aparte, no un cambio a mezclar
con otros.
