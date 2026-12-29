Voy a revisar `trabajo-nuevo.md` junto con el contrato actual del socket `localhost:7444`, el puente de captura y el flujo de preparación/entrenamiento del operator guide. La recomendación distinguirá qué puede hacerse durante el streaming —captura y validación— y qué debe seguir siendo un proceso batch para evitar entrenar con etiquetas o contextos incompletos.

## Recomendación

Sí se puede adaptar `localhost:7444`, pero recomiendo que `aiMode=1` active un modo de captura supervisada, no entrenamiento directo dentro del socket.

El flujo debería ser:

```text
analysis.start(aiMode=1)
        ↓
captura de audio + contextos + qualityClassification
        ↓
finalización y validación de la sesión
        ↓
dataset train/val/test
        ↓
entrenamiento batch del CNN1D-VAE
        ↓
evaluación y publicación controlada del nuevo checkpoint
```

El `operator-guide.pdf` establece que el streaming sirve para producir ventanas de audio y resultados; el entrenamiento se realiza después sobre un dataset validado. [D:/proyecto/source/repos/MachiningAssistant/docs/operator-guide.pdf](D:/proyecto/source/repos/MachiningAssistant/docs/operator-guide.pdf)

## Adaptación propuesta del socket

En [socket_training_bridge.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_bridge.py:739), cuando `aiMode=1`, el servicio debería crear una sesión de aprendizaje con estos archivos:

```text
session/
  audio.wav
  contexts.json
  events.json
  metadata.json
  aligned_training.jsonl
  session.manifest.json
```

Cambios importantes:

1. Guardar un `audio.wav` continuo además de las ventanas de 5 segundos.
2. Mantener todos los `analysis.data` en una línea temporal, no únicamente el último contexto recibido.
3. Convertir `qualityClassification` en anotaciones:

```json
{
  "timestamp_seconds": 0,
  "machine_state": "machining",
  "quality": 5
}
```

4. Usar únicamente `qualityClassification` como etiqueta real. Nunca utilizar `predicted_label` de `live_predictions.jsonl`.
5. Resolver la etiqueta por ventana:
   - sin etiqueta: excluir;
   - dos calidades dentro de la ventana: `mixed`, excluir;
   - etiqueta constante durante los 5 segundos: elegible.
6. Ejecutar una finalización al recibir `analysis.stop`, porque el audio y el contexto pueden llegar con distinto retraso.

Actualmente el bridge escribe la ventana usando `latest_context`; para entrenamiento debe resolver el contexto por `positionSeconds` de la ventana. Si no, una ventana podría recibir por error el contexto de otra parte del streaming.

## Corrección necesaria del contexto

La sesión anterior recibió:

```text
actualSpindleRpm
actualFeedMmPerMin
```

pero el adaptador espera:

```text
AdjustedRpm
AdjustedMmPerMin
```

No recomiendo mapearlos automáticamente sin confirmación del contrato del productor. Hay dos opciones:

- ampliar el contrato del socket para enviar explícitamente `AdjustedRpm` y `AdjustedMmPerMin`;
- entrenar inicialmente solo con audio y mantener esos campos como ausentes.

Para entrenar con contexto, el productor debe indicar claramente qué representan esos valores y en qué reloj temporal están expresados.

## Entrenamiento posterior

Después de finalizar varias sesiones independientes, el dataset debe quedar separado por origen:

```csv
recording_id,source_recording_id,split
session_001,session_001,train
session_002,session_002,val
session_003,session_003,test
```

No se deben dividir ventanas de la misma sesión entre `train`, `val` y `test`.

Después se ejecutaría:

```powershell
$py = ".\.venv\Scripts\python.exe"

& $py Dataset\Preprocessing\prepare_dataset.py `
  --data-dir plant_training\raw `
  --split-csv plant_training\source_splits.csv `
  --output-dir plant_training\prepared `
  --pointer plant_training\current_dataset.json

& $py tools\check_dataset.py `
  --data-dir plant_training\prepared `
  --target recorded

& $py main.py `
  --mode train `
  --task classification `
  --model cnn `
  --quality-target recorded `
  --csv plant_training\prepared\segments.csv `
  --epochs 1 `
  --device cpu `
  --output-dir plant_training\runs
```

Para incluir contexto:

```powershell
& $py main.py `
  --mode train `
  --task classification `
  --model cnn `
  --with-context `
  --context-data-dir plant_training\raw `
  --quality-target recorded `
  --csv plant_training\prepared\segments.csv `
  --epochs 1 `
  --device cpu `
  --output-dir plant_training\runs
```

## Alternativas

| Alternativa | Recomendación |
|---|---|
| Entrenamiento directo por cada ventana recibida | No recomendado: riesgo de corrupción, olvido catastrófico y ausencia de validación |
| Captura durante socket y entrenamiento batch posterior | Recomendada |
| Captura y entrenamiento automático al alcanzar suficientes ventanas | Posible después, con un proceso separado, bloqueo de checkpoint y evaluación obligatoria |

La mejor opción es implementar primero un exportador/finalizador, por ejemplo:

```text
tools/export_socket_session.py
```

Ese comando convertiría una sesión `runs/rtsp/monitor_socket/<sessionId>` en el formato `plant_training/raw/<recordingId>` del PDF. Después se ejecutan `prepare_dataset.py`, `check_dataset.py` y `main.py --mode train`.

La sesión actual sirve como prueba de recepción y anotación, pero no como dataset final: le falta contexto válido y una separación independiente de validación y test.

El contenido de [trabajo-nuevo.md](/D:/proyecto/source/repos/MachiningAssistant/trabajo-nuevo.md:7) coincide con esta separación entre captura, preparación y entrenamiento.

