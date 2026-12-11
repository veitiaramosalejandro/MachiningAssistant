# Tarea 06 — Dataset supervisado sin fuga

## Estado

Completada y validada. El dataset está listo para un entrenamiento controlado
con audio estéreo y contexto CNC sincronizado.

## Cambios realizados

- Se actualizó `runs/rtsp/training_data/source_splits.csv` para asignar
  sesiones completas a `train`, `val` y `test`.
- No se dividieron ventanas de una misma sesión entre conjuntos.
- Se construyeron `segments_5s_v3` y `segments_5s_v4` a partir de las 11
  grabaciones exportadas. La versión v4 es la utilizada en el entrenamiento
  controlado y conserva las versiones anteriores.
- Se mantuvieron las etiquetas de calidad registradas; no se generaron ni
  modificaron etiquetas.
- Se añadió compatibilidad del exportador con el `MachiningContextDto`
  actualizado: nombres camelCase, enums numéricos y campos programados,
  ajustados y reales de spindle/feed.
- Los campos `adjustedSpindleRpm` y `adjustedFeedMmPerMin` se conservan cuando
  llegan en el DTO, pero no se calculan si faltan.

## Distribución creada

| Conjunto | Sesiones | Ventanas de 5 s |
|---|---:|---:|
| train | 4 | 181 |
| val | 1 | 22 |
| test | 6 | 33 |
| Total | 11 | 236 |

La distribución de etiquetas registradas es:

- `train`: calidad 2, 3, 4 y 5.
- `val`: calidad 4.
- `test`: calidad 2 y 4.

Las clases poco representadas (`3` y `5`) solo aparecen en `train` porque
actualmente existe una única grabación para cada una. Esto permite validar sin
fuga, pero no ofrece una evaluación completa de esas clases.

## Validación realizada

- `build_segments.py` terminó correctamente.
- Ventanas completas: `236`.
- Colas incompletas: `0`.
- División: `train=181`, `val=22`, `test=33`.
- Fuga por `source_recording_id`: ninguna.
- `quality_status`: `annotated_constant` en las 236 ventanas.

## Problema encontrado y corregido

La primera auditoría produjo `machine_state_status=unannotated` porque el
exportador leía únicamente `machineState`. El contrato de MachiningMonitor
separa los dos enums:

- `MachineState.Running = 2` representa ejecución del controlador.
- `MachineActivity.Machining = 3` representa actividad física de mecanizado.

El campo histórico del dataset se refiere a la segunda categoría. Se corrigió
`SocketSessionExporter` para leer `machineActivity=3` como `machining`, sin
convertir estados no confirmados.

Además, cuando varios contextos comparten exactamente la misma posición, un
snapshot final `Idle` ya no borra el snapshot anterior de mecanizado.

La primera auditoría, antes de esta corrección, rechazaba el entrenamiento:

```text
Eligible original machining windows: train=0, val=0, test=0
```

No se ha rellenado `machine_state=machining` artificialmente.

## Siguiente acción necesaria

Se han vuelto a exportar las sesiones existentes con el adaptador corregido y
`load_recorded_quality()` ya acepta las 236 ventanas:

```text
classes = ['2', '3', '4', '5']
train = 181
val = 22
test = 33
```

El contexto histórico exportado no contiene todavía valores
`adjustedSpindleRpm`/`adjustedFeedMmPerMin`; por tanto, esos valores no se han
inventado. El encoder sí utiliza los campos disponibles (ajuste de feed y
spindle, diámetro y dientes de herramienta, operación, material, estrategia y
tipo de herramienta), generando un vector de `28` características por ventana.

El preflight multimodal confirmó:

```text
train_rows = 181
context_nonempty = 181
context_dim = 28
```

## Validación final

- Pruebas del coordinador, bridge y encoder: `19 passed`.
- Suite raíz después del cambio: `507 passed, 1 skipped`.
- Dataset utilizado: `runs/rtsp/training_data/segments_5s_v4`.

## Siguiente tarea

La tarea siguiente, documentada en `tarea-07-entrenamiento-controlado-contexto.md`,
es ejecutar un entrenamiento controlado con contexto, guardar métricas y
revisar la matriz de confusión. No se debe promocionar el checkpoint
automáticamente.
