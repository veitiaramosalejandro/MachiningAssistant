# Tarea 06 — Dataset supervisado sin fuga

## Estado

Completada y validada. El dataset está listo para un entrenamiento controlado
audio-only.

## Cambios realizados

- Se actualizó `runs/rtsp/training_data/source_splits.csv` para asignar
  sesiones completas a `train`, `val` y `test`.
- No se dividieron ventanas de una misma sesión entre conjuntos.
- Se construyó `runs/rtsp/training_data/segments_5s` a partir de las 11
  grabaciones exportadas.
- Se mantuvieron las etiquetas de calidad registradas; no se generaron ni
  modificaron etiquetas.
- El primer dataset se dejó en modo audio-only porque los contextos actuales
  no contienen todavía los campos CNC necesarios para entrenar con contexto.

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

Los campos `AdjustedRpm` y `AdjustedMmPerMin` continúan fuera del contexto
disponible, por lo que la primera ejecución debe mantenerse en modo audio-only.

## Validación final

- Pruebas del coordinador y bridge: `14 passed`.
- Suite raíz después del cambio: `506 passed, 1 skipped`.
- Dataset verificado: `runs/rtsp/training_data/segments_5s_v3`.

## Siguiente tarea

Ejecutar un entrenamiento controlado audio-only, guardar métricas y revisar la
matriz de confusión. No se debe promocionar el checkpoint automáticamente.
