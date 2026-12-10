Voy a contrastar el procedimiento del `operator-guide.pdf` con la sesión real y `live_predictions.jsonl`. Separaré lo que el documento define como flujo de aprendizaje de lo que esta sesión únicamente hizo como inferencia, para darte los pasos exactos y los requisitos que faltan.

El primer intento apuntó a una ruta interna incorrecta del skill; lo corrijo y continúo con la lectura del PDF y la evidencia de la sesión.

El PDF aclara un punto importante: el streaming no entrena el modelo en vivo. El streaming produce ventanas/predicciones; después hay que convertir la grabación guardada, el contexto temporal y las anotaciones de calidad en un dataset con `train/val/test`, y recién entonces ejecutar `main.py --mode train`. Voy a comprobar qué artefactos de esta sesión pueden reutilizarse directamente y qué transformación falta.

Según el operator guide, el streaming no entrena el modelo en tiempo real. El flujo correcto es:

`streaming → grabación + contexto + anotaciones → dataset → entrenamiento batch`

El PDF define que cada ejemplo debe contener:

1. Una ventana completa de audio de 5 segundos.
2. Un contexto temporal.
3. Una etiqueta de calidad validada.
4. Un `source_recording_id` independiente para separar `train`, `val` y `test`.

[D:/proyecto/source/repos/MachiningAssistant/docs/operator-guide.pdf](D:/proyecto/source/repos/MachiningAssistant/docs/operator-guide.pdf)

### Situación de tu sesión

La sesión `ed27d6e2-2e73-4a57-aa19-e870021120d6` produjo:

- 36 ventanas de audio.
- 36 predicciones.
- Etiquetas recibidas desde el contexto: `EXCELLENT`, `COMPLIANT`, `GOOD` y `POOR`.
- Ninguna ventana válida para entrenamiento porque el contexto falló.
- El checkpoint usado es sintético y sus predicciones no deben utilizarse como etiquetas reales.

`live_predictions.jsonl` solamente contiene predicciones del modelo, no ground truth. No debes usar `predicted_label` como etiqueta de entrenamiento, porque estarías entrenando el modelo con sus propias predicciones.

[D:/proyecto/source/repos/MachiningAssistant/runs/rtsp/monitor_socket/ed27d6e2-2e73-4a57-aa19-e870021120d6/live_predictions.jsonl](D:/proyecto/source/repos/MachiningAssistant/runs/rtsp/monitor_socket/ed27d6e2-2e73-4a57-aa19-e870021120d6/live_predictions.jsonl)

### Flujo recomendado

#### 1. Preparar los datos del streaming

Para cada grabación debes crear una estructura similar a:

```text
plant_training/
  source_splits.csv
  raw/
    session_train/
      audio_000000.wav
      metadata.json
      contexts.json
      events.json
    session_val/
      audio_000000.wav
      metadata.json
      contexts.json
      events.json
    session_test/
      audio_000000.wav
      metadata.json
      contexts.json
      events.json
```

El audio debe ser PCM16, estéreo, 44.100 Hz. Cada sesión debe representar una fuente independiente. No utilices ventanas de la misma sesión en `train`, `val` y `test`.

#### 2. Crear las anotaciones

`events.json` debe usar el reloj del WAV:

```json
{
  "schema_version": 1,
  "time_reference": "wav_seconds",
  "annotations": [
    {
      "timestamp_seconds": 0,
      "machine_state": "machining",
      "quality": 5
    },
    {
      "timestamp_seconds": 60,
      "machine_state": "machining",
      "quality": 2
    }
  ]
}
```

La correspondencia es:

```text
EXCELLENT       = 5
GOOD            = 4
COMPLIANT       = 3
POOR            = 2
NON-COMPLIANT   = 1
```

La etiqueta permanece activa hasta que llegue otra anotación. Si una ventana contiene dos calidades diferentes, debe quedar excluida como `mixed`. Una anotación exactamente en `5.000` segundos pertenece a la ventana siguiente.

#### 3. Crear la separación de fuentes

```csv
recording_id,source_recording_id,split
session_train,session_train,train
session_val,session_val,val
session_test,session_test,test
```

#### 4. Preparar y comprobar el dataset

En PowerShell:

```powershell
$py = ".\.venv\Scripts\python.exe"

& $py Dataset\Preprocessing\prepare_dataset.py `
  --data-dir plant_training\raw `
  --split-csv plant_training\source_splits.csv `
  --output-dir plant_training\prepared `
  --pointer plant_training\current_dataset.json `
  --dry-run
```

Si el resumen es correcto:

```powershell
& $py Dataset\Preprocessing\prepare_dataset.py `
  --data-dir plant_training\raw `
  --split-csv plant_training\source_splits.csv `
  --output-dir plant_training\prepared `
  --pointer plant_training\current_dataset.json
```

Después:

```powershell
& $py tools\check_dataset.py `
  --data-dir plant_training\prepared `
  --target recorded
```

Debe mostrar ejemplos válidos en `train`, `val` y `test`, sin fuentes compartidas y con suficientes ventanas anotadas.

#### 5. Entrenar el CNN1D-VAE

Primero realiza una prueba de una época:

```powershell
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

Si vas a entrenar usando también el contexto CNC:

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

El entrenamiento debe generar:

```text
best.pt
last.pt
final.pt
metrics.json
test_predictions.csv
```

Después valida el checkpoint:

```powershell
& $py Validation\verify_classification.py `
  --model cnn `
  --checkpoint plant_training\runs\<run>\classification\cnn\best.pt `
  --output-dir plant_training\runs\<run>\held_out_check
```

Debes revisar `ACC`, precisión, recall, F1 y la matriz de confusión.

### Qué falta para usar esta sesión

La sesión tiene audio y calidad, pero el contexto enviado usa:

```text
actualSpindleRpm
actualFeedMmPerMin
```

Mientras que el adaptador actual espera:

```text
AdjustedRpm
AdjustedMmPerMin
```

Por eso `aligned_training.jsonl` no contiene contextos válidos y las ventanas no son aptas para `--with-context`. Debes corregir esa transformación o entrenar inicialmente solo con audio. Además, esta sesión sola no proporciona fuentes independientes suficientes para `train`, `val` y `test`.

La conclusión es: puedes reutilizar el audio y las etiquetas de esta sesión, pero primero debes exportarlos al formato `raw/` del PDF, corregir el contexto y combinarla con otras sesiones independientes antes de entrenar.

[D:/proyecto/source/repos/MachiningAssistant/runs/rtsp/monitor_socket/ed27d6e2-2e73-4a57-aa19-e870021120d6/session.metadata.json](D:/proyecto/source/repos/MachiningAssistant/runs/rtsp/monitor_socket/ed27d6e2-2e73-4a57-aa19-e870021120d6/session.metadata.json)

