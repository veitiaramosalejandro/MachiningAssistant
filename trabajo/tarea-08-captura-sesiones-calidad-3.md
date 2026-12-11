# Tarea 08 — Captura de sesiones independientes de calidad 3

## Estado

La cobertura de sesiones y clases ya está resuelta para el dataset de audio,
pero la tarea sigue bloqueada para entrenamiento con contexto CNC. Se
asignaron sesiones completas e independientes a `val` y `test`; no se
fabricaron datos, no se duplicaron sesiones y no se dividió ninguna sesión
mixta entre particiones.

## Evidencia actual

El dataset v6 contiene:

```text
train: 181 ventanas — clases 2, 3, 4, 5
val:    63 ventanas — clases 2, 4
test:  117 ventanas — clases 2, 4, 5
```

La sesión `7baaf71b-d908-4aa8-b358-5d423ad7da1d` contiene ventanas alineadas
con calidades 1, 3 y 5, pero todas pertenecen a la misma captura. Se mantiene
en `exclude` porque:

- No puede dividirse entre `val` y `test` sin fuga por sesión.
- La calidad 1 no pertenece al clasificador actual de cuatro clases.
- No existe otra sesión independiente de calidad 3 para el otro conjunto.

Las carpetas pendientes restantes no tienen audio completo y no son aptas para
construir ventanas supervisadas.

## Validación automatizada implementada

Se añadió `Dataset/Preprocessing/split_coverage.py`, que valida sin modificar
el dataset:

- Soporte mínimo por clase en `train`, `val` y `test`.
- Etiquetas inesperadas.
- `source_recording_id` compartidos entre particiones.
- Código de salida `0` cuando la cobertura es válida y `2` cuando hay bloqueos.

Ejecución sobre v6:

```powershell
& .venv\Scripts\python.exe Dataset\Preprocessing\split_coverage.py `
  --csv runs\rtsp\training_data\segments_5s_v6\segments.csv `
  --class-names 2,3,4,5 `
  --label-field quality_score `
  --min-support 1 `
  --output runs\rtsp\training_data\segments_5s_v6\coverage_report.json
```

Resultado verificado:

```text
train: 2=28, 3=80, 4=65, 5=8
val:   2=36, 3=0,  4=27, 5=0
test:  2=4,  3=0,  4=30, 5=83
ready_for_training: false
```

La herramienta devuelve código `2` de forma intencionada mientras falte
soporte de calidad 3 en `val` y `test`.

Pruebas del validador: `7 passed`. Suite completa: `518 passed, 1 skipped`.

También se añadió `Dataset/Preprocessing/task08_preflight.py`. Esta auditoría
read-only comprueba el audio PCM16, las anotaciones de calidad, la actividad de
mecanizado, la independencia de los `source_recording_id` y la presencia de
los campos ajustados requeridos por el contrato RTSP. No convierte valores
actuales en ajustados ni crea etiquetas.

Ejecución actual:

```powershell
& .venv\Scripts\python.exe Dataset\Preprocessing\task08_preflight.py `
  --raw-dir runs\rtsp\training_data\raw `
  --split-csv runs\rtsp\training_data\source_splits.csv `
  --output runs\rtsp\training_data\task08_preflight.json
```

Resultado actual: `ready_for_task08=false` únicamente por
`context_features_incomplete`. Las sesiones tienen audio y calidad, pero las
22 sesiones activas no contienen `AdjustedRpm` y/o `AdjustedMmPerMin` en sus
contextos exportados.

## Datos necesarios

Se necesitan al menos dos sesiones independientes de calidad 3:

1. Una sesión completa asignable a `val`.
2. Otra sesión completa asignable a `test`.

Estas sesiones ya están disponibles y asignadas:

- `6fc4e616-d235-408d-96ef-4161051e162a` → `val`, 3 ventanas de calidad 3.
- `5320fe22-2a9e-4927-95c5-55b4f1c52529` → `test`, 2 ventanas de calidad 3.

Cada sesión debe incluir:

- Audio estéreo PCM16 a 44.1 kHz.
- Ventanas completas de cinco segundos.
- `qualityClassification=3` estable y alineada con cada ventana.
- `machineActivity=3` durante el mecanizado.
- Contexto CNC válido, sin rellenar campos ausentes.
- Un `sessionId`/`source_recording_id` nuevo e independiente.

No se deben mezclar ventanas de una misma sesión entre `train`, `val` y
`test`. Si una sesión contiene varias calidades, debe conservarse completa en
un único split o excluirse del experimento de cuatro clases.

## Criterios de aceptación

- `val` contiene las clases 2, 3, 4 y 5.
- `test` contiene las clases 2, 3, 4 y 5.
- Cada clase tiene soporte suficiente para la métrica acordada.
- No existen `source_recording_id` compartidos entre splits.
- El preflight de contexto devuelve 28 características no vacías en train.
- La puerta de promoción no devuelve bloqueadores por cobertura.

## Comando posterior a la incorporación

```powershell
& .venv\Scripts\python.exe Dataset\Preprocessing\build_segments.py `
  --data-dir runs\rtsp\training_data\raw `
  --split-csv runs\rtsp\training_data\source_splits.csv `
  --segment-seconds 5 `
  --output runs\rtsp\training_data\segments_5s_v7_final
```

El dataset generado contiene `train=236`, `val=67`, `test=118` ventanas y la
validación de cobertura devuelve `ready_for_training=true`. Antes de repetir
el entrenamiento contextual hay que corregir el productor/exportador para que
envíe y persista `AdjustedRpm` y `AdjustedMmPerMin`. Después se debe repetir el
preflight, entrenar, revisar la matriz de confusión y aplicar la puerta de
promoción antes de cargar el checkpoint.
