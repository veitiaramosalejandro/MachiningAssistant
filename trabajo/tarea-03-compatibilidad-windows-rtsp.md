# Tarea 03 — Compatibilidad Windows para RTSP y procesos

## Estado

Completada para los caminos cubiertos por las pruebas existentes.

## Objetivo

Eliminar dependencias de `select()` sobre pipes anónimos y del uso directo de
`SIGKILL`/`killpg` que no están disponibles en Windows.

## Cambios realizados

- `rtsp_audio.py` lee la salida PCM de FFmpeg mediante un hilo dedicado y una
  cola con timeout.
- Se conserva la recolección de stderr y la redacción de URLs y secretos.
- `Integration/rtsp_multi.py` usa señales de grupo en POSIX.
- En Windows usa `CTRL_BREAK_EVENT`, terminación del proceso y `taskkill /T /F`
  como último recurso para el árbol del worker.
- Se mantiene el cierre y espera del proceso antes de cerrar sus pipes.

## Validación

Las pruebas RTSP pasan junto con el bloque de integración: `64 passed, 1
skipped`. La prueba de grupos de procesos continúa omitida en Windows porque
su contrato específico es POSIX.

## Límite

Esto valida la capa local con workers controlados. La ejecución con el FFmpeg y
el RTSP de producción debe comprobarse posteriormente con una sesión autorizada.
