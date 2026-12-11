# Tarea 02 — Logging seguro del protocolo

## Estado

Completada y validada con pruebas locales.

## Objetivo

Evitar que `read_message()` escriba payloads completos en stdout, aunque estén
redactados, porque pueden contener información operativa innecesaria y generan
diagnósticos ruidosos fuera del logger controlado del servidor.

## Cambios realizados

- Se eliminó la impresión directa del mensaje recibido en
  `Integration/machining_monitor_socket.py`.
- Se mantiene el logging controlado de aceptación, rechazo y errores mediante
  el logger del servidor.
- Los errores de handlers continúan sin incluir secretos.

## Validación

La prueba de diagnóstico de credenciales y toda la suite del socket pasan.
Resultado del bloque focalizado: `64 passed, 1 skipped`.

## Seguridad

No se imprimieron valores de `.env`, claves privadas ni credenciales durante
la revisión o las pruebas.
