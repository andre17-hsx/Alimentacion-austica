# Alimentación acústica — detección de "eating" por hidrofonía

Sistema de detección de alimentación de camarón a partir del sonido captado por
hidrófonos, para cerrar el lazo de control de alimentación acústica.

El repo tiene dos mitades, cada una con su propio README:

| Carpeta | Qué es | Documentación |
|---|---|---|
| [`Modelo/`](Modelo/) | Preparación de datos, análisis acústico y entrenamiento del modelo. Es donde se investiga y se entrena. | [`Modelo/README.md`](Modelo/README.md) |
| [`Monitor/`](Monitor/) | Clasificación en producción y dashboard web. Consume el modelo ya entrenado; **aquí no se entrena nada**. | [`Monitor/README.md`](Monitor/README.md) |

## Antes de cambiar bandas, umbrales o preprocesamiento

Lee **[`Modelo/docs/hallazgos.md`](Modelo/docs/hallazgos.md)**. Es la bitácora de lo que ya
se midió y se decidió, incluidas varias ideas razonables que se descartaron con datos
(recortar la banda baja, usar `rms_band_db` como índice, umbrales adaptativos locales para
los clicks). Varias de esas ideas vuelven a parecer buenas si uno no sabe que ya se
probaron.

## En una línea

Un solo CNN sobre log-mel spectrogram con **dos cabezas binarias independientes** —
`aireador` (ON/OFF) y `eating` (ON/OFF) — más un índice de intensidad medido directamente
sobre el audio (`Modelo/data_pipeline/feeding_intensity.py`), que es el que da la señal
graduada que el lazo de control necesita y que el clasificador no puede dar.
