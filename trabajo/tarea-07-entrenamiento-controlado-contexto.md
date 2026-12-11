# Tarea 07 — Entrenamiento controlado con contexto CNC

## Estado

Completada como ejecución técnica exploratoria. El pipeline entrenó con audio
estéreo y contexto CNC derivado del `MachiningContextDto` actualizado. El
checkpoint no se promocionó.

## Entrada validada

El adaptador de `Integration/socket_training_coordinator.py` acepta:

- `strategy`, `toolType` y `machineActivity` como valores numéricos de los
  enums DTO, convirtiéndolos a nombres canónicos.
- `programmedSpindleRpm`, `spindleOverridePercent` y
  `adjustedSpindleRpm`.
- `programmedFeedMmPerMin`, `feedOverridePercent` y
  `adjustedFeedMmPerMin`.
- `partMaterial` y `toolMaterial` como enums numéricos cuando no llega su
  designación textual; el material de herramienta se conserva como metadato.
- `machineActivity=3` como actividad física `Machining`; no se confunde con
  `machineState=2`, que representa el estado `Running` del controlador.

Los valores ajustados se conservan únicamente cuando están presentes. El
adaptador no deriva esos valores a partir de los programados y el porcentaje.
La prueba `test_exporter_maps_machining_context_dto_fields_without_deriving_values`
verifica esta regla.

El encoder actual utiliza como variables categóricas el material de pieza, la
estrategia, la operación y el tipo de herramienta. El material de herramienta
se conserva en el contexto exportado, pero todavía no forma parte del vector
de entrada de 28 variables; incorporarlo como feature requerirá una nueva
versión explícita del esquema y otro entrenamiento.

## Configuración ejecutada

```text
Modelo: CNN1D-VAE
Tarea: classification
Dataset: runs/rtsp/training_data/segments_5s_v4
Ventanas: train=181, val=22, test=33
Clases: 2, 3, 4, 5
Contexto: activado, 28 características
Objetivo: recorded
Dispositivo: CPU
Épocas: 3
Batch: 1
Threads: 1
Semilla: 42
Reconstruction weight: 0
Promoción automática: no
Duración: 150.82 s
```

Comando reproducible desde la raíz del proyecto:

```powershell
& .venv\Scripts\python.exe main.py --mode train --task classification --model cnn --device cpu --epochs 3 --eval-every 1 --threads 1 --batch-size 1 --reconstruction-weight 0 --quality-target recorded --with-context --context-data-dir runs\rtsp\training_data\raw --data-dir runs\rtsp\training_data\segments_5s_v4 --csv runs\rtsp\training_data\segments_5s_v4\segments.csv --output-dir runs\rtsp\training_data\training_context_controlled
```

## Resultado medido

Artefactos generados en:

`runs/rtsp/training_data/training_context_controlled/train/2026-12-11_15-31-25_214614/classification/cnn`

El mejor checkpoint fue la época 1, seleccionado por `validation macro F1`:

| Conjunto | Accuracy | F1 macro | Muestras |
|---|---:|---:|---:|
| Validación | 1.0000 | 0.2500 | 22 |
| Test | 0.0000 | 0.0000 | 33 |

Distribución de etiquetas:

```text
train = [28, 80, 65, 8]    # clases 2, 3, 4, 5
val   = [0, 0, 22, 0]
test  = [4, 0, 29, 0]
```

La exactitud de validación no es representativa: todas sus muestras son de la
clase 4. Las clases 3 y 5 no aparecen en validación ni en test, y el modelo
obtuvo el mismo resultado que la línea base mayoritaria en test. Por ello,
`scores_calibrated=false` y `validated_for_real_machine_faults=false` siguen
siendo correctamente falsos.

## Verificaciones

- Entrenamiento finalizado con código de salida `0`.
- Se generaron `best.pt`, `last.pt`, `final.pt`, `metrics.json`,
  `training_config.json`, `data_manifest.json`, predicciones y checkpoints por
  época.
- Suite raíz: `507 passed, 1 skipped`.
- No se modificaron sesiones en vivo.
- No se promocionó ningún checkpoint.

## Criterio de aceptación

La tarea queda aceptada como validación técnica del flujo multimodal y del
contrato de entrada. No queda aceptada como validación de calidad del modelo.
Antes de una promoción se necesita ampliar las sesiones etiquetadas y rehacer
la partición por sesión para que `val` y `test` contengan las cuatro clases,
además de revisar la estabilidad del término KL.

## Siguiente paso

Capturar o incorporar nuevas sesiones reales con etiquetas 2, 3, 4 y 5 en
`train`, `val` y `test`, sin mezclar ventanas de una misma sesión entre
particiones. Después repetir el entrenamiento con un criterio de promoción
basado en F1 macro y una matriz de confusión con soporte suficiente por clase.
