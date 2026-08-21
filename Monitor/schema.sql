-- Esquema de la base de datos del monitor.
--
-- Uso:  mysql -u <usuario> -p < schema.sql
-- Tambien se puede pegar en MySQL Workbench / DBeaver / HeidiSQL.
--
-- El nombre de la base debe coincidir con MYSQL_DATABASE del .env.
--
-- NOTA DE FORMATO: la sentencia CREATE TABLE va compacta, sin lineas en blanco
-- ni comentarios dentro. Varios clientes graficos parten las sentencias por
-- lineas en blanco, y una linea en blanco a mitad del CREATE TABLE hace que
-- ejecuten la segunda mitad como si fuera otra sentencia -- lo que produce un
-- "Error 1064 ... near 'UNIQUE KEY uq_ruta'". Si editas este archivo, no metas
-- lineas en blanco entre las columnas.
--
-- Que es cada columna:
--   ruta            ruta absoluta del wav. Es la clave natural del sistema: el
--                   UNIQUE de abajo es lo que hace que reprocesar un archivo
--                   (watcher reiniciado, backfill corrido dos veces) actualice
--                   la fila en vez de duplicarla.
--   hora_grabacion  hora en que se GRABO el clip, parseada del nombre del
--                   archivo; si el nombre no sigue la convencion, cae a la
--                   fecha de modificacion del archivo.
--   hora_procesado  hora en que el watcher lo CLASIFICO. La diferencia entre
--                   ambas es la latencia real del sistema.
--   conf_eating     probabilidad cruda de la cabeza "eating" del modelo.
--   conf_aireacion  probabilidad cruda de la cabeza "aireador".
--                   Las dos son INDEPENDIENTES: no suman 1 y ninguna es la
--                   confianza de la etiqueta combinada.
--   clasificacion   etiqueta derivada de aplicar umbrales a las dos columnas
--                   de arriba. Se guarda por comodidad de consulta, pero es
--                   funcion pura de ellas: se puede recalcular entera con
--                   reclasificar.py cuando se definan los umbrales definitivos.
--   estado          'ok' o 'error'. Un wav corrupto o truncado queda registrado
--                   como error con su detalle, en vez de desaparecer en
--                   silencio y ser reintentado en cada pasada para siempre.

CREATE DATABASE IF NOT EXISTS alimentacion_acustica
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE alimentacion_acustica;

CREATE TABLE IF NOT EXISTS detecciones (
  id              BIGINT AUTO_INCREMENT PRIMARY KEY,
  ruta            VARCHAR(512) NOT NULL,
  archivo         VARCHAR(255) NOT NULL,
  hidrofono       VARCHAR(8)   NOT NULL,
  hora_grabacion  DATETIME     NOT NULL,
  hora_procesado  DATETIME     NOT NULL,
  conf_eating     FLOAT        NOT NULL,
  conf_aireacion  FLOAT        NOT NULL,
  clasificacion   VARCHAR(32)  NULL,
  estado          VARCHAR(16)  NOT NULL DEFAULT 'ok',
  detalle_error   VARCHAR(512) NULL,
  creado_en       DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_ruta (ruta),
  KEY idx_hid_hora (hidrofono, hora_grabacion),
  KEY idx_hora (hora_grabacion)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
