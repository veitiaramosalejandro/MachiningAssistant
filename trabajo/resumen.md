Sí, ahora entiendo tu objetivo. La idea es válida:

> Un servicio recibe audio + contexto CNC, aprende con datos etiquetados y después devuelve predicciones por el mismo socket.

La clave es separar dos momentos:

```text
Modo aprendizaje:
audio + contexto + qualityClassification
        ↓
guardar ejemplos y entrenar un nuevo modelo

Modo predicción:
audio + contexto
        ↓
modelo activo
        ↓
resultado por socket
```

## Qué representa cada dato

Durante el aprendizaje:

- `X`: audio de 5 segundos + contexto CNC.
- `y`: `qualityClassification`.

Por ejemplo:

```text
Audio 0–5 s
Contexto 0–5 s
qualityClassification = GOOD = 4
```

El modelo aprende que esa combinación corresponde a la clase `GOOD`.

Importante: el modelo no puede aprender correctamente solo con audio y contexto. Necesita saber cuál era la respuesta correcta mediante `qualityClassification`. No se debe utilizar la predicción anterior del modelo como etiqueta.

## Flujo propuesto del servicio

### 1. Comienza una sesión de aprendizaje

```json
{
  "type": "analysis.start",
  "payload": {
    "sessionId": "...",
    "aiMode": 1
  }
}
```

`aiMode=1` significa que la sesión se utilizará para generar datos de entrenamiento.

### 2. Llegan contexto y audio

El servicio recibe:

```text
analysis.data
audio PCM
```

El contexto debe incluir:

```json
{
  "positionSeconds": 0,
  "qualityClassification": 4,
  "machineState": "machining",
  "parameters": {}
}
```

El audio se divide en ventanas completas de 5 segundos.

### 3. El servicio guarda los ejemplos

Cada ejemplo debería quedar conceptualmente así:

```text
audio:       0–5 segundos
contexto:    0–5 segundos
etiqueta:    GOOD / 4
sessionId:   ...
sourceId:    ...
```

Si falta la etiqueta, falta el contexto o hay dos etiquetas distintas dentro de la misma ventana, esa ventana no debe utilizarse.

### 4. Finaliza la sesión

Al recibir:

```json
{
  "type": "analysis.stop"
}
```

el servicio debe:

1. cerrar la grabación;
2. validar las ventanas;
3. guardar el dataset;
4. comprobar si ya existen datos suficientes para `train`, `val` y `test`;
5. poner una tarea de entrenamiento en cola si corresponde.

No debería bloquear el socket ejecutando todo el entrenamiento directamente.

### 5. Se entrena una nueva versión

Un proceso independiente ejecuta:

```text
preparar dataset
entrenar CNN1D-VAE
evaluar métricas
guardar best.pt
```

Mientras tanto, el servicio puede seguir usando el modelo anterior para responder predicciones.

### 6. Se publica el nuevo modelo

Solo si el nuevo modelo supera las validaciones:

```text
modelo anterior → modelo nuevo
```

A partir de ese momento, las siguientes sesiones de predicción usan el nuevo checkpoint.

## Qué debe responder el socket

Durante una sesión de predicción, por cada ventana completa:

```json
{
  "type": "analysis.result",
  "payload": {
    "sessionId": "...",
    "startSeconds": 0,
    "endSeconds": 5,
    "predictedLabel": "GOOD",
    "confidence": 0.87,
    "modelVersion": "..."
  }
}
```

Durante el entrenamiento, debería responder estados separados:

```json
{
  "type": "training.status",
  "payload": {
    "sessionId": "...",
    "state": "training",
    "progress": 42
  }
}
```

Y al terminar:

```json
{
  "type": "training.completed",
  "payload": {
    "modelVersion": "...",
    "checkpoint": "best.pt",
    "macroF1": 0.81
  }
}
```

Estos mensajes de entrenamiento siguen siendo una ampliación propuesta: los
estados actuales se persisten en `session.metadata.json` y se actualizan por el
coordinador en segundo plano, pero todavía no se publican como frames
`training.status`/`training.completed` por el socket.

## Resumen sencillo

Tu servicio debe comportarse como un sistema con dos funciones:

- `aiMode=1`: recopila ejemplos etiquetados para que el modelo aprenda.
- `aiMode=2` o modo predicción: utiliza el modelo ya entrenado y devuelve resultados.

No es que el streaming no pueda participar en el aprendizaje. Sí participa, pero primero debe guardar datos válidos y después entrenar un modelo nuevo en segundo plano. Esta separación es la recomendada en [para-entrenamientos.md](/D:/proyecto/source/repos/MachiningAssistant/trabajo/para-entrenamientos.md:3).

