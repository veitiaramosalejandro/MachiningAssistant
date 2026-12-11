# Tarea 05 — Contrato de entrada multimodal

## Estado

Completada y validada mediante pruebas de modelo.

## Cambios realizados

- `CNN1D-VAE/classifier.py` y `LSTM-VAE/classifier.py` aceptan
  `context_embedding_dim` opcional.
- Cuando se configura una proyección de contexto, el resultado incluye
  `context_embedding` y el clasificador usa esa representación.
- Se validan explícitamente:
  - contexto obligatorio;
  - forma `(batch, context_dim)`;
  - tipo `float32`;
  - valores finitos.
- Se alinearon los mensajes de error con el contrato probado.

## Validación

Las pruebas multimodales pasan dentro de la suite raíz. El bloque focalizado
completo queda en `64 passed, 1 skipped`.

## Límite

Este cambio valida la interfaz del modelo. No decide qué campos CNC debe enviar
MachiningMonitor ni inventa valores para `AdjustedRpm` o `AdjustedMmPerMin`.
Ese contrato debe confirmarse con el productor real antes de entrenar con
contexto.
