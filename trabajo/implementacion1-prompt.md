Voy a tratar esto como una integración completa, no como un simple cambio de checkpoint. Primero haré una auditoría de solo lectura del flujo actual: `machining_monitor_socket.py` → bridge → colas de entrenamiento/inferencia → `StreamingClassifier` → `fourclass_data.py`, además del productor C# y los datasets/checkpoints. Después te entregaré el diagnóstico y, si el contrato actual permite implementarlo sin inventar campos, aplicaré los cambios, ejecutaré pruebas aisladas y separaré claramente lo probado de lo que aún requiere una CNC real.

La auditoría inicial revela que el checkout ya tiene cambios locales no realizados por mí en `fourclass_data.py`, `quality_context.py`, `machining_monitor_socket.py`, `fourclass_training.py` y pruebas. Los conservaré y trabajaré encima con cuidado. También confirmaré el contrato C# directamente antes de tocar el protocolo; no asumiré que el prompt coincide exactamente con los payloads que produce el servicio.

El contrato C# confirma que `analysis.data` lleva un `MachiningContext` completo directamente en `data`, con `sessionId`, `sequence`, `kind=context`, `positionSeconds` y `aiMode`; no existe un wrapper `Context/Events` en el contrato actual. También confirma que `qualityClassification` es un enum numérico 0–7, donde 0 es `Unclassified` y 6/7 son `Off`/`Empty`.

He localizado los primeros incumplimientos concretos: `aiMode=0` todavía inicia el worker RTSP; los resultados `analysis.result` generan un `requestId` nuevo sin conservar el request del contexto; el bridge solo admite checkpoints con overrides aunque el modelo no los tenga; y la ruta de entrenamiento automático fuerza overrides por defecto. Voy a corregir estos puntos junto con la trazabilidad y los metadatos de alineación, manteniendo los cambios locales existentes.

Compact conversation

Voy a continuar desde la inspección ya realizada: primero cerraré las dos regresiones detectadas y revisaré los puntos exactos del entrenamiento donde puede existir fuga de información. Después aplicaré cambios acotados al contrato real, añadiré pruebas de los tres `aiMode` y ejecutaré la batería existente más una prueba aislada de audio/contexto.

La inspección confirma dos problemas reales antes de tocar el flujo: `read_message` todavía imprime diagnósticos (aunque redactados) y el logger de errores está desactivado; además, el entrenamiento con contexto conserva los overrides en algunas rutas, lo que permite fuga de target. También confirma que el productor C# envía el `MachiningContext` directamente en `data` y que `analysis.result` no tiene consumidor C# definido en este repositorio, así que mantendré la correlación del protocolo y marcaré la salida como shadow/diagnostic-only.

Ya están aplicados los cambios principales: `aiMode=0` queda registrado sin iniciar FFmpeg ni consumir audio; la salida asíncrona conserva `requestId` y `sessionId`; el mapeo del operador acepta 0–7; el contexto de entrenamiento separa `observed_context` de `context` sin overrides/valores ajustados; y el checkpoint nuevo incluye contrato, targets, versión de dataset, calibración y estado de validación. Ahora ejecutaré pruebas para detectar incompatibilidades del código existente y corregirlas antes de añadir comprobaciones nuevas.

La prueba mostró una incompatibilidad importante que ya corregí: algunas llamadas internas de prueba omitían `aiMode`, mientras que el contrato C# tiene `Learn=1` como valor por defecto; el bridge ahora usa ese valor solo cuando el payload ya fue invocado directamente sin normalización. También incorporé `firstFrame` y detección de discontinuidades para no unir audio de una reconexión con una ventana anterior.

La batería completa quedó en `533 passed, 1 skipped, 2 failed`; esos dos fallos no son del modelo sino de un valor por defecto divergente: el servidor Python usa `17444`, mientras que las pruebas y el contrato operativo del Analyzer esperan `7444`. Lo ajustaré para que el comando por defecto coincida con el puerto real y repetiré toda la batería.

Las pruebas nuevas de `aiMode=0`, correlación de resultados, enum 0–7, descarte por contexto ausente y discontinuidad de audio pasan. El código también compila. Antes del cierre voy a repetir la suite completa con el puerto corregido y verificaré directamente el metadata del checkpoint demostrativo y del dataset existente para no presentar datos sintéticos como evidencia de producción.

La suite completa ya está en `535 passed, 1 skipped`. La inspección de artefactos confirma que `models/cnn-quality-demo.pt` es sintético, sin contexto y sin calibración; además, el dataset existente tiene 437 ventanas con etiqueta generada `Excellent`, por lo que no lo consideraré evidencia de etiquetas reales del operador. Haré ahora una prueba aislada de ejecución que cubra los tres modos con una ventana estéreo PCM de 220.500 frames y contexto directo del contrato.

La prueba aislada confirmó el contrato esperado: 220.500 frames por ventana; `aiMode=0` no consume audio; `aiMode=1` produce una ventana elegible con `quality_score=3` y contexto alineado; `aiMode=2` devuelve una predicción shadow con `firstFrame=0`, `endFrame=220500` y overrides explícitamente no disponibles. Además, el checkpoint demo ahora se rechaza en el bridge de producción y solo queda utilizable para compatibilidad offline.

Detecté una condición necesaria para el flujo real: el CLI obligaba a cargar un checkpoint incluso para iniciar una sesión `aiMode=1`, lo que impedía capturar el primer dataset real desde cero. Voy a permitir iniciar el servidor sin modelo para captura/aprendizaje; las sesiones `aiMode=2` de producción sí exigirán un checkpoint mediante una validación explícita.

El último fallo era solo de compatibilidad del orden de argumentos que el entrypoint ya tenía probado; quedó corregido. La prueba específica de entrypoint/socket pasa (`27 passed`). Haré una última ejecución completa para cerrar con un resultado reproducible y después entregaré los límites reales restantes.

## Resultado

Implementé el flujo multimodal RTSP + contexto CNC con comportamiento diferenciado para `aiMode=0`, `1` y `2`.

Cambios principales:

- `aiMode=0`: registra la sesión, pero no inicia FFmpeg, no persiste audio y no ejecuta modelo.
- `aiMode=1`: captura audio/contexto, alinea ventanas completas de 5 segundos, conserva la etiqueta del operador y entrena en worker separado.
- `aiMode=2`: ejecuta inferencia ordenada por sesión en segundo plano, sin bloquear recepción.
- Ventanas estrictas de `220500` frames, PCM estéreo, 44.1 kHz.
- Alineación mediante `sessionId`, `positionSeconds` y `firstFrame`; las reconexiones descartan colas incompletas.
- Etiquetas soportadas:

  `0 Unclassified`, `1 Non-conforming`, `2 Deficient`, `3 Conforming`, `4 Good`, `5 Excellent`, `6 Off`, `7 Empty`.

- Separación entre contexto observado, features del modelo y targets de calidad/spindle/feed.
- Eliminada la fuga de `AdjustmentPercent` y valores ajustados hacia las features.
- Checkpoints nuevos guardan arquitectura, entradas, normalizador, clases, targets, contexto, versión de dataset, calibración y métricas.
- Los checkpoints sintéticos/demo se rechazan en `monitor-socket`.
- Las predicciones se marcan como `diagnosticOnly`/shadow hasta validación real.
- Los overrides no disponibles se publican como `null`; nunca se inventan.
- El servidor puede iniciar sin checkpoint para comenzar una captura `aiMode=1`.

Archivos principales:

- [machining_monitor_socket.py](D:/proyecto/source/repos/MachiningAssistant/Integration/machining_monitor_socket.py:653)
- [socket_training_bridge.py](D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_bridge.py:328)
- [fourclass_training.py](D:/proyecto/source/repos/MachiningAssistant/fourclass_training.py:127)
- [classification_streaming.py](D:/proyecto/source/repos/MachiningAssistant/classification_streaming.py:67)
- [fourclass_data.py](D:/proyecto/source/repos/MachiningAssistant/Dataset/Preprocessing/fourclass_data.py:27)
- [README de Integration](D:/proyecto/source/repos/MachiningAssistant/Integration/README.md:111)

## Verificación realizada

- `536 passed, 1 skipped`
- `compileall: PASS`
- Prueba aislada con los tres modos:
  - `aiMode=0`: 0 chunks, 0 predicciones.
  - `aiMode=1`: ventana elegible, `quality_score=3`, contexto alineado.
  - `aiMode=2`: predicción shadow, frames `0–220500`, overrides no disponibles.
- `models/cnn-quality-demo.pt` fue inspeccionado y rechazado para producción: es sintético, audio-only y no calibrado.

## Comandos

Capturar datos reales desde cero:

```powershell
& .venv\Scripts\python.exe main.py `
  --mode monitor-socket `
  --device cpu `
  --training-root runs\rtsp\web_sessions `
  --training-data-root runs\rtsp\training_data `
  --training-with-context `
  --no-auto-promote
```

Entrenar con datos exportados:

```powershell
& .venv\Scripts\python.exe main.py `
  --mode train `
  --task classification `
  --model cnn `
  --quality-target recorded `
  --data-dir <prepared> `
  --csv <prepared>\segments.csv `
  --with-context `
  --context-data-dir runs\rtsp\training_data\raw `
  --no-predict-overrides `
  --device cpu `
  --epochs 20
```

Activar también las cabezas de spindle/feed solamente cuando existan targets observados válidos:

```powershell
--predict-overrides
```

## Pendiente antes de producción

Todavía no puede afirmarse que el modelo sea productivo. Falta:

- Capturar suficientes ventanas reales etiquetadas por operadores.
- Separar trabajos/máquinas entre train, validation y test.
- Entrenar un checkpoint nuevo con esos datos.
- Calibrar confianza.
- Validar métricas por máquina y operación.
- Probar la conexión real RTSP + TLS con una CNC.
- Confirmar cómo MachiningMonitor consumirá `analysis.result`.

El siguiente paso correcto es ejecutar una captura real `aiMode=1` y revisar `aligned_training.jsonl` antes de entrenar.

