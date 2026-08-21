-- Esquema de la base de datos del monitor.
-- Uso: mysql -u <usuario> -p < schema.sql
--
-- El nombre de la base debe coincidir con MYSQL_DATABASE del .env.

CREATE DATABASE IF NOT EXISTS alimentacion_acustica
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE alimentacion_acustica;

CREATE TABLE IF NOT EXISTS detecciones (
  id              BIGINT AUTO_INCREMENT PRIMARY KEY,

  -- ruta absoluta del wav. Es la clave natural del sistema: el UNIQUE de abajo
  -- es lo que hace que reprocesar un archivo (watcher reiniciado, backfill
  -- corrido dos veces) actualice la fila en vez de duplicarla.
  ruta            VARCHAR(512) NOT NULL,
  archivo         VARCHAR(255) NOT NULL,
  hidrofono       VARCHAR(8)   NOT NULL,

  -- hora en que se GRABO el clip (parseada del nombre del archivo; si el nombre
  -- no sigue la convencion, cae a la fecha de modificacion del archivo).
  hora_grabacion  DATETIME     NOT NULL,
  -- hora en que el watcher lo CLASIFICO. La diferencia entre ambas es la
  -- latencia real del sistema.
  hora_procesado  DATETIME     NOT NULL,

  -- Probabilidades crudas de las 2 cabezas sigmoides INDEPENDIENTES del modelo.
  -- No suman 1 y no son la confianza de la etiqueta combinada: son
  -- p(eating esta ocurriendo) y p(el aireador esta encendido).
  conf_eating     FLOAT        NOT NULL,
  conf_aireacion  FLOAT        NOT NULL,

  -- Etiqueta derivada de aplicar umbrales a las dos columnas de arriba.
  -- Se guarda por comodidad de consulta, pero es funcion pura de conf_eating y
  -- conf_aireacion: se puede recalcular entera con reclasificar.py cuando se
  -- definan los umbrales definitivos.
  clasificacion   VARCHAR(32)  NULL,

  -- 'ok' o 'error'. Un wav corrupto/truncado queda registrado como error con su
  -- detalle, en vez de desaparecer silenciosamente.
  estado          VARCHAR(16)  NOT NULL DEFAULT 'ok',
  detalle_error   VARCHAR(512) NULL,

  creado_en       DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,

  UNIQUE KEY uq_ruta (ruta),
  KEY idx_hid_hora (hidrofono, hora_grabacion),
  KEY idx_hora (hora_grabacion)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
