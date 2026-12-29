# Tarea 01 — Separación estricta de `aiMode`

## Estado

Completada y validada con pruebas locales.

## Objetivo

Garantizar que una sesión `aiMode=1` solo capture audio, contexto y
`qualityClassification`, mientras que una sesión `aiMode=2` sea la única que
ejecute inferencia y publique `analysis.result`.

## Cambios realizados

- `SocketTrainingBridge` solo crea `StreamingClassifier` para `aiMode=2`.
- Las sesiones `aiMode=1` ya no generan `live_predictions.jsonl`.
- Se conserva la etiqueta recibida de `qualityClassification` como objetivo
  supervisado; nunca se usa la predicción del modelo como etiqueta.
- Se añadió una prueba específica para impedir regresiones.
- Se actualizó `Integration/README.md` para reflejar el comportamiento real.

## Archivos principales

- `Integration/socket_training_bridge.py`
- `tests/test_socket_training_bridge.py`
- `Integration/README.md`

## Validación

La prueba específica de socket y bridge pasa. La suite raíz completa también
queda verde: `504 passed, 1 skipped`.

## Fuera de alcance

No se ha probado todavía una sesión real completa contra MachiningMonitor. La
validación realizada utiliza fixtures aislados y no modifica sesiones reales.
