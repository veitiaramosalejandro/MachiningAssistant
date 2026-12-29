# Tarea 04 — Validación y aislamiento de suites

## Estado

Completada y validada.

## Cambios realizados

- Se añadió `pytest.ini` en la raíz para que `pytest -q` ejecute de forma
  explícita la suite del proyecto en `tests/`.
- Se evitaron las colisiones de importación entre los módulos con el mismo
  nombre de `CNN1D-VAE/tests` y `LSTM-VAE/tests`.
- Las pruebas que comparan tensores exactamente fijan `device='cpu'` para no
  depender de la disponibilidad de CUDA del equipo.

## Resultados

- Suite raíz: `504 passed, 1 skipped`.
- Suite CNN1D-VAE: `48 passed, 4 subtests passed`.
- Suite LSTM-VAE: `52 passed, 2 subtests passed`.
- Bloque focalizado de socket, RTSP y multimodal: `64 passed, 1 skipped`.

## Comandos de validación

```powershell
.venv\Scripts\python.exe -m pytest -q

Push-Location CNN1D-VAE
.venv\Scripts\python.exe -m pytest -q
Pop-Location

Push-Location LSTM-VAE
.venv\Scripts\python.exe -m pytest -q
Pop-Location
```

Las dos últimas suites se ejecutan por separado porque cada una conserva
módulos históricos con los mismos nombres (`model.py`, `classifier.py` y
tests equivalentes).
