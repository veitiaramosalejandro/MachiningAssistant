Entendido: amplío la revisión a todo el código, no solo a los archivos citados en `primera-implementacion.md`. Primero estoy levantando el mapa real de funciones, puntos de entrada, contratos y pendientes; luego comprobaré si lo descrito en el documento coincide con el código actual y separaré lo terminado de lo que aún no está demostrado.

La revisión está mostrando que `primera-implementacion.md` refleja una capa funcional real, pero no demuestra todavía que el proyecto esté listo: hay código de transporte, captura, exportación, entrenamiento y promoción, mientras que la prueba E2E real y el entrenamiento con datos válidos siguen siendo puntos separados. Voy a ejecutar ahora las pruebas específicas del socket y del coordinador, y después la suite completa para actualizar el estado con evidencia actual.

La evidencia actual ya difiere del documento: las pruebas focalizadas dan `22 passed, 1 failed`; el fallo es concreto, porque `read_message()` imprime el mensaje redactado aunque la prueba exige diagnóstico silencioso. Además, `pytest -q` en la raíz ni siquiera completa la colección: hay seis colisiones de nombres entre `CNN1D-VAE/tests` y `LSTM-VAE/tests`. Lo registraré como deuda de validación del proyecto, no como fallo del flujo de entrenamiento sin más.

Compact conversation

## Resultado de la revisión

El proyecto está avanzado, pero todavía no está listo para considerarse terminado ni para una integración productiva. La base principal —socket TLS, recepción RTSP, captura, ventanas de audio de 5 segundos, exportación y entrenamiento diferido— existe y funciona parcialmente.

No he modificado ningún archivo.

La documentación de referencia es [primera-implementacion.md](/D:/proyecto/source/repos/MachiningAssistant/trabajo/primera-implementacion.md:1).

### Estado comprobado

| Área | Estado |
|---|---|
| Socket Monitor/TLS | Parcialmente operativo |
| Captura RTSP | Implementada, con problemas de compatibilidad Windows |
| `aiMode=1` | Captura y exporta datos, pero también ejecuta inferencia innecesariamente |
| `aiMode=2` | Implementado, pero no validado con una sesión completa |
| Exportación de dataset | Implementada |
| División train/validation/test | Bloqueada: actualmente todas las sesiones están en `train` |
| Entrenamiento automático | Preparado, pero no ha completado un ciclo válido |
| Promoción del modelo | Existe, pero sin suficientes controles de calidad |
| Contexto CNC | Hay sesiones con campos obligatorios ausentes |
| Pruebas | Hay fallos importantes y errores de colección |
| Documentación | Parte está desactualizada respecto al código |

## Resultados de las pruebas

Ejecuté las pruebas con el entorno `.venv` del proyecto:

- Pruebas de integración principales: **22 correctas, 1 fallida**.
- `pytest -q tests`: **487 correctas, 16 fallidas, 1 omitida**.
- `pytest -q`: no completa la colección por conflictos entre módulos de pruebas CNN/LSTM con los mismos nombres.
- `CNN1D-VAE/tests`: **47 correctas, 1 fallida**.
- `LSTM-VAE/tests`: **51 correctas, 1 fallida**.

Los fallos principales son:

1. Lectura de la salida de FFmpeg incompatible con Windows en [rtsp_audio.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/rtsp_audio.py:148).
2. Uso de `SIGKILL` y grupos de procesos no compatibles con Windows en [rtsp_multi.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/rtsp_multi.py:159).
3. Desfase entre la API esperada por las pruebas multimodales y la implementación actual.
4. Problemas de selección automática de CUDA en pruebas.
5. Conflictos de nombres al ejecutar simultáneamente las pruebas CNN y LSTM.
6. Diferencias numéricas estrictas al restaurar logits desde checkpoints.
7. El socket imprime mensajes en consola cuando la prueba espera una política de logging silenciosa en [machining_monitor_socket.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/machining_monitor_socket.py:374).

## Hallazgos críticos

### 1. `aiMode=1` todavía ejecuta inferencia

La documentación establece que:

- `aiMode=1`: captura supervisada y entrenamiento.
- `aiMode=2`: inferencia y publicación de `analysis.result`.

Sin embargo, [socket_training_bridge.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_bridge.py:738) ejecuta predicciones al recibir audio incluso durante `aiMode=1`.

Esto se refleja en los datos actuales: una sesión de aprendizaje contiene ventanas etiquetadas y predicciones simultáneamente.

Debe corregirse la separación:

- `aiMode=1`: guardar audio, contexto y etiqueta real.
- `aiMode=2`: inferir y enviar `analysis.result`.
- Nunca utilizar las predicciones del modelo como etiquetas de entrenamiento.

### 2. El entrenamiento está bloqueado por la división del dataset

El archivo `source_splits.csv` contiene las sesiones únicamente en `train`.

El coordinador exige que existan datos independientes para:

- `train`
- `validation`
- `test`

La lógica está en [socket_training_coordinator.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_coordinator.py:345).

Por eso las sesiones terminan en estados como `waiting_for_dataset` y no se completa el entrenamiento.

### 3. Falta contexto CNC obligatorio

Varias sesiones muestran errores similares a:

```text
Missing RTSP CNC features: AdjustedRpm, AdjustedMmPerMin
```

Esto significa que el productor real no está enviando todos los campos que espera el modelo multimodal.

Antes de entrenar con contexto hay que decidir una de estas opciones:

- Corregir el productor para que envíe esos campos.
- Mapearlos únicamente si existe una equivalencia real documentada.
- Entrenar explícitamente en modo audio-only.

No se deben inventar valores ni sustituir campos sin validar su significado.

### 4. La promoción del modelo es demasiado permisiva

El sistema puede promover un modelo después de encontrar los artefactos de entrenamiento, pero no existe todavía una puerta de calidad suficientemente estricta.

En [fourclass_training.py](/D:/proyecto/source/repos/MachiningAssistant/fourclass_training.py:526) se indica que las métricas no están calibradas para fallos reales de máquina.

La promoción debe depender, como mínimo, de:

- Métricas de validación y test.
- `macro-F1`.
- Matriz de confusión.
- Distribución de clases.
- Ausencia de fuga entre sesiones.
- Compatibilidad del modelo con el esquema de contexto.
- Comparación contra el modelo actualmente activo.
- Posibilidad de rollback.

### 5. La compatibilidad Windows no está terminada

La ejecución actual depende de mecanismos Unix:

- `select.select()` sobre pipes de procesos.
- `os.killpg()`.
- `signal.SIGKILL`.

Esto explica buena parte de los fallos de RTSP y puede afectar al funcionamiento real en Windows.

Debe implementarse una estrategia específica para Windows:

- Lectura de stdout de FFmpeg mediante hilo dedicado o mecanismo asíncrono compatible.
- Terminación controlada del proceso y sus hijos.
- Diferenciación entre Windows y Linux.
- Pruebas de timeout, reconexión, proceso bloqueado y proceso terminado prematuramente.

### 6. El flujo E2E real todavía no está demostrado

Existe un proceso escuchando en `0.0.0.0:7444`, pero eso solo demuestra que el servidor está iniciado.

No se ha demostrado todavía, con una prueba completa y aislada:

```text
analysis.start
   ↓
analysis.data
   ↓
audio RTSP
   ↓
ventana completa de 5 segundos
   ↓
analysis.result
```

Tampoco se ha completado de forma verificable:

```text
aiMode=1
   ↓
analysis.stop
   ↓
exportación
   ↓
dataset válido
   ↓
entrenamiento
   ↓
validación
   ↓
promoción
```

No se enviaron mensajes al servidor activo porque eso modificaría sesiones reales sin autorización explícita.

### 7. La documentación y el código no están sincronizados

Por ejemplo, [Integration/README.md](/D:/proyecto/source/repos/MachiningAssistant/Integration/README.md:94) todavía contiene afirmaciones que no reflejan exactamente el comportamiento actual del entrenamiento automático y de los estados de sesión.

Hay que actualizar la documentación después de cerrar el contrato definitivo.

## Alternativas de finalización

### Alternativa recomendada: socket Monitor + CNN1D-VAE

Finalizar primero:

- Socket TLS.
- RTSP.
- Captura supervisada.
- Dataset.
- Entrenamiento CNN.
- Inferencia mediante `aiMode=2`.

Dejar gRPC y rutas secundarias fuera del primer criterio de aceptación.

Es la opción con menor riesgo porque es el flujo que ya tiene más código integrado.

### Alternativa simplificada: audio-only

Eliminar temporalmente la dependencia del contexto CNC y terminar primero:

- Captura de audio.
- Etiquetas `qualityClassification`.
- Entrenamiento.
- Inferencia.

Ventaja: reduce el bloqueo del contexto. Desventaja: se pierde información relevante del proceso de mecanizado.

### Alternativa completa

Mantener audio, contexto CNC, CNN/LSTM, gRPC y todos los caminos RTSP.

Es la opción más escalable, pero no recomendable como primera entrega porque aumenta mucho la superficie de pruebas y los contratos que deben mantenerse.

## Plan de tareas recomendado

### Fase 0 — Cerrar alcance y contratos

1. Confirmar que el flujo principal será `monitor-socket + CNN1D-VAE`.
2. Documentar definitivamente `aiMode=0`, `1`, `2` y `3`.
3. Definir el contrato exacto de:
   - `analysis.start`
   - `analysis.data`
   - `analysis.stop`
   - `analysis.result`
4. Confirmar el origen y significado de:
   - `AdjustedRpm`
   - `AdjustedMmPerMin`
   - timestamps
   - `positionSeconds`
   - `qualityClassification`
5. Preparar fixtures reales anonimizados, sin datos inventados.

### Fase 1 — Estabilizar la ejecución

1. Impedir inferencia durante `aiMode=1`.
2. Corregir la política de logging del socket.
3. Definir si los estados de entrenamiento se publicarán por socket o solo mediante metadata.
4. Resolver la lectura de FFmpeg en Windows.
5. Resolver la terminación de procesos en Windows.
6. Corregir los conflictos de colección de pruebas CNN/LSTM.
7. Hacer que las pruebas de CUDA sean deterministas.
8. Corregir los contratos de las pruebas multimodales.

**Criterio de aceptación:** las pruebas de integración y las pruebas raíz no deben tener fallos funcionales.

### Fase 2 — Preparar correctamente el dataset

1. Revisar todas las sesiones de `runs/rtsp/training_data/raw`.
2. Excluir sesiones sin audio completo.
3. Crear una división independiente por sesión:

```text
train
validation
test
```

4. Evitar que ventanas de una misma sesión aparezcan en varios conjuntos.
5. Garantizar que las clases de validation/test existan en train.
6. Generar un manifiesto con:
   - sesión
   - duración
   - número de ventanas
   - etiqueta
   - contexto disponible
   - división asignada
7. Resolver definitivamente el modo con contexto o audio-only.

**Criterio de aceptación:** dataset reproducible, sin fuga entre sesiones y con los tres conjuntos disponibles.

### Fase 3 — Entrenamiento controlado

1. Ejecutar entrenamiento con una configuración realista, no únicamente con una época de prueba.
2. Guardar:
   - `best.pt`
   - `metrics.json`
   - `test_predictions.csv`
   - matriz de confusión
   - manifiesto de datos
   - configuración
   - semilla
   - dispositivo
   - normalizador
   - esquema de contexto
3. Medir:
   - macro-F1
   - precisión por clase
   - recall por clase
   - matriz de confusión
   - número de ejemplos por clase
4. Comparar contra el checkpoint actual.
5. No promover modelos automáticamente hasta definir umbrales.

### Fase 4 — Registro y promoción del modelo

1. Versionar cada modelo entrenado.
2. Mantener el modelo activo anterior.
3. Promover únicamente modelos que superen los criterios definidos.
4. Validar compatibilidad de:
   - sample rate
   - ventana de 5 segundos
   - normalizador
   - clases
   - contexto
5. Añadir rollback.
6. Hacer que cada `aiMode=2` registre la versión del modelo usada.

### Fase 5 — Pruebas E2E aisladas

Crear una prueba aislada que verifique:

1. Conexión TLS.
2. `analysis.start`.
3. Recepción de contexto.
4. Recepción de audio RTSP controlado.
5. Ventanas completas de 5 segundos.
6. `analysis.result`.
7. `analysis.stop`.
8. Exportación.
9. Entrenamiento con datos de prueba.
10. Fallos de:
    - audio incompleto
    - etiqueta desconocida
    - contexto ausente
    - reconexión RTSP
    - timeout
    - secuencias desordenadas

Esta prueba debe utilizar fixtures aislados, no sesiones reales del usuario.

### Fase 6 — Integración con MachiningMonitor

Cuando el E2E aislado esté correcto:

1. Probar con el productor real.
2. Verificar campos y tiempos reales.
3. Verificar audio proveniente de la grabación correcta.
4. Medir latencia.
5. Medir ventanas perdidas o duplicadas.
6. Validar la publicación de `analysis.result`.
7. No ejecutar comandos sobre el CNC.
8. Hacer la prueba durante una ventana autorizada y observada.

### Fase 7 — Documentación y operación

Actualizar:

- `trabajo/primera-implementacion.md`
- `trabajo/resumen.md`
- `Integration/README.md`
- configuración de ejecución
- variables de entorno
- certificados
- procedimiento de arranque
- procedimiento de recuperación
- retención de datos
- estados de entrenamiento
- procedimiento de rollback
- diagnóstico de errores

## Prioridad

### P0 — Bloqueantes inmediatos

- Separación real entre `aiMode=1` y `aiMode=2`.
- Compatibilidad Windows de RTSP y procesos.
- Corrección de la suite de pruebas.
- Contrato definitivo del contexto CNC.
- Política de logging y secretos.

### P1 — Datos y entrenamiento

- División train/validation/test.
- Dataset reproducible.
- Entrenamiento real.
- Métricas y criterios de aceptación.

### P2 — Modelo productivo

- Registro de versiones.
- Promoción controlada.
- Rollback.
- E2E aislado.

### P3 — Integración final

- Prueba con MachiningMonitor real.
- Observabilidad.
- Documentación operativa.
- Preparación para despliegue.

## Definición de terminado

El proyecto debería considerarse listo cuando se cumpla todo lo siguiente:

- `pytest -q` completa la colección sin conflictos.
- Las pruebas de `tests`, CNN y LSTM están verdes o tienen excepciones justificadas.
- Existe un dataset con train, validation y test independientes.
- Se ha ejecutado al menos un entrenamiento completo.
- Hay métricas reproducibles y criterios de calidad definidos.
- `aiMode=1` nunca publica inferencias.
- `aiMode=2` genera resultados correctamente.
- Existe una prueba E2E aislada satisfactoria.
- Se ha probado el flujo con el productor real.
- El modelo activo tiene versión, manifiesto y rollback.
- No se utilizan predicciones como etiquetas.
- No se exponen credenciales en logs.
- La documentación coincide con el código.

## Siguiente tarea recomendada

La primera tarea que pondría en tu sistema sería:

**“Estabilizar el contrato `aiMode` y corregir los bloqueos de validación del proyecto”**

Subtareas:

1. Separar completamente captura y predicción.
2. Corregir logging del socket.
3. Resolver RTSP y terminación de procesos en Windows.
4. Corregir la colección de pruebas.
5. Alinear las pruebas multimodales con la implementación.
6. Definir el contrato real de contexto CNC.
7. Ejecutar nuevamente toda la validación.

Después de esa tarea, la siguiente debe ser la preparación del dataset con divisiones independientes y sin fuga entre sesiones.

