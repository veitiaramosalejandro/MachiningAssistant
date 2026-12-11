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
- Suite raíz: `509 passed, 1 skipped`.
- No se modificaron sesiones en vivo.
- No se promocionó ningún checkpoint.

## Criterio de aceptación

La tarea queda aceptada como validación técnica del flujo multimodal y del
contrato de entrada. No queda aceptada como validación de calidad del modelo.
Antes de una promoción se necesita ampliar las sesiones etiquetadas y rehacer
la partición por sesión para que `val` y `test` contengan las cuatro clases,
además de revisar la estabilidad del término KL.

## Reejecución con sesiones exportadas pendientes

Se revisaron las sesiones existentes fuera de `source_splits.csv`. Se
incorporaron únicamente sesiones etiquetadas ya exportadas, sin crear etiquetas
ni modificar audio:

- `ed27d6e2-2e73-4a57-aa19-e870021120d6`: calidad 2, asignada a `val`.
- `f466e11a-efde-4bc2-a9ec-2bddc5afe2f9`: calidad 5, asignada a `test`.

La sesión de calidad 3 continúa únicamente en `train`; por ello, el criterio
de cobertura completa de cuatro clases todavía no se cumple. Además, las
sesiones disponibles proceden del flujo simulado y no demuestran todavía
rendimiento sobre fallos reales de una máquina.

Se generó el dataset inmutable `segments_5s_v5`:

```text
Ventanas totales: 273
train: 181
val: 58  (calidades 2, 4)
test: 34 (calidades 2, 4, 5)
Colas incompletas: 0
Contexto de train no vacío: 181/181
Dimensión del contexto: 28
```

La nueva ejecución quedó en:

`runs/rtsp/training_data/training_context_rebalanced_v5/train/2026-12-11_15-53-24_386678/classification/cnn`

Configuración: CNN1D-VAE con contexto, CPU, 3 épocas, batch 1, semilla 42,
`reconstruction_weight=0` y sin promoción automática.

| Conjunto | Accuracy | F1 macro | Balanced accuracy | Muestras |
|---|---:|---:|---:|---:|
| Validación | 0.3793 | 0.2444 | 0.5000 | 58 |
| Test | 0.0294 | 0.0167 | 0.0115 | 34 |

El mejor checkpoint fue la época 2. La matriz de validación ya incluye soporte
para las clases 2 y 4, pero las clases 3 y 5 siguen sin soporte en `val`; en
`test`, la clase 5 solo tiene una muestra. El término KL vuelve a crecer de
forma importante durante el entrenamiento. Por tanto, el checkpoint no se
promociona y `scores_calibrated=false` y
`validated_for_real_machine_faults=false` permanecen correctamente falsos.

## Segunda reejecución con alineación por ventana

La auditoría de `monitor_socket` encontró tres sesiones con audio completo que
no estaban exportadas a `raw`. El socket repetía `positionSeconds=0` y mezclaba
calidades, pero `aligned_training.jsonl` conservaba la etiqueta y el contexto
para cada ventana. Se modificó `SocketSessionExporter` para preferir ese
artefacto alineado cuando existe, sin propagar una etiqueta a ventanas que no
la tienen.

Sesiones incorporadas:

- `18baa0c8-9dc5-4de3-b639-8ccb27a31103`: 5 ventanas de calidad 4, `val`.
- `85596ee0-37ac-4204-b225-67c5cb84b482`: 83 ventanas de calidad 4/5, `test`.
- `7baaf71b-d908-4aa8-b358-5d423ad7da1d`: excluida porque mezcla calidad 1,
  3 y 5, y la clase 1 no pertenece al clasificador de cuatro clases.

Se generó `segments_5s_v6` con:

```text
Ventanas utilizables: 361
train: 181  (2, 3, 4, 5)
val: 63     (2, 4)
test: 117   (2, 4, 5)
Colas incompletas: 0
Contexto de train no vacío: 181/181
Dimensión del contexto: 28
```

El entrenamiento alineado quedó en:

`runs/rtsp/training_data/training_context_aligned_v6/train/2026-12-11_16-05-10_825044/classification/cnn`

El mejor checkpoint fue la época 2:

| Conjunto | Accuracy | F1 macro | Balanced accuracy | Muestras |
|---|---:|---:|---:|---:|
| Validación | 0.3651 | 0.2255 | 0.4259 | 63 |
| Test | 0.0342 | 0.0242 | 0.0232 | 117 |

La clase 5 ya tiene soporte suficiente en `test`, pero la clase 3 continúa sin
soporte en `val/test`. El modelo no se promociona; los scores siguen sin
calibrar y la ejecución no valida fallos reales de máquina. La suite completa
posterior al cambio terminó con `511 passed, 1 skipped`.

## Implementación del siguiente paso

La auditoría no encontró una sesión independiente de calidad 3 para `val` o
`test`. La única sesión adicional contiene conjuntamente las clases 1, 3 y 5;
se mantiene excluida porque dividirla entre particiones produciría fuga y la
clase 1 no pertenece al clasificador de cuatro clases.

Como control de seguridad, `Integration/socket_training_coordinator.py` ahora
evalúa `_promotion_blockers(metrics.json)` antes de llamar a
`checkpoint_callback`. La promoción automática queda bloqueada si:

- `val` o `test` carecen de soporte para cualquiera de las clases configuradas.
- `scores_calibrated` no es `true`.
- `validated_for_real_machine_faults` no es `true`.

El entrenamiento exploratorio continúa permitido para producir métricas, pero
un resultado como v6 no puede sustituir el checkpoint activo. La prueba de
esta regla está en `test_promotion_gate_requires_complete_evaluation_support_and_flags`.

Suite final: `511 passed, 1 skipped`.

## Estado del siguiente paso

La auditoría posterior no encontró nuevas sesiones utilizables. Las únicas
carpetas pendientes en `monitor_socket` no tienen audio completo. La sesión
`7baaf71b-d908-4aa8-b358-5d423ad7da1d` contiene calidades `1, 3 y 5` dentro de
la misma captura y permanece excluida; no se puede repartir entre `val` y
`test` ni introducir la clase 1 en este clasificador.

Por tanto, el siguiente paso queda bloqueado por falta de datos externos, no
por un fallo del código. Actualmente la clase 3 solo aparece en `train`:

```text
train: clases 2, 3, 4, 5
val:   clases 2, 4
test:  clases 2, 4, 5
```

La puerta de promoción permanece activa y evita sustituir el checkpoint hasta
que `val` y `test` tengan soporte para las cuatro clases y se cumplan las
banderas de calibración y validación real.

La especificación de captura pendiente queda documentada en
`tarea-08-captura-sesiones-calidad-3.md`.
