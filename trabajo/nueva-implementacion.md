Sí, es posible y encaja con el problema actual. Voy a contrastarlo con el `docker-compose.yml` y el flujo real de `aiMode=1/2` para separar qué puede dividirse en contenedores y qué contrato de datos debe mantenerse. No modificaré archivos ni reiniciaré servicios.

Sí, es posible y, para este caso, es una arquitectura recomendable. Pero el `docker-compose.yml` actual todavía ejecuta todo dentro de un único contenedor:

- recepción del socket;
- captura de audio y contexto;
- inferencia;
- entrenamiento;
- promoción del modelo.

Además, actualmente el contenedor arranca en modo captura si `MODEL_CHECKPOINT` está vacío y desactiva el entrenamiento automático desde [docker/entrypoint.sh](/D:/proyecto/source/repos/MachiningAssistant/docker/entrypoint.sh:24). También arranca con `--no-auto-promote`, por lo que un modelo entrenado no pasa automáticamente a ser el modelo de inferencia.

## Arquitectura recomendada

```text
MachiningMonitor
       |
       v
[1. machining-receiver]
       |
       |-- aiMode=1 --> almacenamiento de audio/contexto
       |                    |
       |                    v
       |             [2. machining-trainer]
       |                    |
       |                    v
       |             modelo versionado
       |
       |-- aiMode=2 --> [3. machining-inference]
                              |
                              v
                       analysis.result
                              |
                              v
                    machining-receiver
                              |
                              v
                       MachiningMonitor
```

### 1. Contenedor receptor

Sería el único expuesto al puerto `7444`.

Responsabilidades:

- aceptar `analysis.start`;
- recibir audio y contexto;
- validar `sessionId`, `aiMode` y `machineId`;
- para `aiMode=1`, guardar los datos;
- para `aiMode=2`, reenviar audio y contexto al contenedor de inferencia;
- recibir la predicción y devolverla al cliente original como `analysis.result`.

Debe conservar la correlación:

```text
sessionId
requestId
sequence
positionSeconds
```

### 2. Contenedor de entrenamiento

Procesaría únicamente sesiones `aiMode=1`.

El flujo sería:

1. recibe una sesión finalizada;
2. exporta el audio y las anotaciones;
3. prepara las ventanas de cinco segundos;
4. usa el contexto CNC como entrada adicional cuando corresponda;
5. utiliza `quality` como objetivo supervisado;
6. entrena el modelo;
7. guarda el checkpoint en una carpeta versionada;
8. publica un evento como:

```json
{
  "event": "model.ready",
  "model": "cnn",
  "version": "20261227T120000Z",
  "checkpoint": "/models/versions/20261227T120000Z/best.pt"
}
```

El código actual ya tiene una base para este flujo en [socket_training_coordinator.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_coordinator.py:418). Actualmente el entrenamiento se ejecuta después de `analysis.stop`, dentro del mismo proceso.

### 3. Contenedor de inferencia

Procesaría únicamente sesiones `aiMode=2`.

Responsabilidades:

- cargar un checkpoint válido al iniciar;
- recibir audio PCM y contexto;
- mantener una cola ordenada por `sessionId`;
- producir las predicciones;
- devolver los resultados al receptor.

El código actual ya tiene una cola independiente para inferencia en [socket_inference_coordinator.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_inference_coordinator.py:18). Cada sesión `aiMode=2` se procesa en orden y fuera del hilo principal de recepción.

## Qué habría que corregir del diseño actual

El problema actual es que `SocketTrainingBridge` mezcla las dos funciones:

```text
recepción + entrenamiento + inferencia
```

En [socket_training_bridge.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_bridge.py:300), el mismo objeto mantiene:

- `predictor`;
- sesiones;
- almacenamiento;
- `InferenceCoordinator`;
- `TrainingCoordinator`;
- promoción del checkpoint.

Para separarlo en contenedores habría que extraer contratos independientes:

- API o cola para enviar sesiones al entrenamiento;
- API o socket interno para enviar audio a inferencia;
- registro de modelos;
- mecanismo para notificar que existe una nueva versión;
- respuesta de inferencia asociada a `sessionId`.

## Almacenamiento compartido

En Docker Compose se podría utilizar:

```yaml
volumes:
  machining-runs:
  machining-models:
```

El receptor tendría acceso a `machining-runs`, el entrenador tendría acceso de lectura/escritura a ambos y el servicio de inferencia tendría acceso de solo lectura a `machining-models`.

El modelo nunca debería escribirse directamente sobre `best.pt` mientras el contenedor de inferencia lo está leyendo. Es mejor usar versiones:

```text
/models/versions/20261227T120000Z/best.pt
/models/versions/20261227T130000Z/metrics.json
/models/current.json
```

El entrenador escribe una versión nueva y actualiza `current.json` de forma atómica. El inferidor carga solamente modelos completos.

## Alternativas

### Alternativa A: mantener un solo contenedor

Es la modificación más pequeña. El código ya contiene `InferenceCoordinator` y `TrainingCoordinator`.

Ventajas:

- menor complejidad;
- no requiere comunicación interna entre contenedores;
- las respuestas ya vuelven directamente por el mismo socket.

Inconvenientes:

- el entrenamiento consume CPU y memoria del servicio de respuestas;
- un fallo durante entrenamiento puede afectar al socket;
- la promoción del modelo requiere recargarlo dentro del mismo proceso;
- el Compose actual desactiva el entrenamiento si `MODEL_CHECKPOINT` está vacío.

### Alternativa B: tres contenedores

Es la opción que recomiendo para el objetivo que describes.

Ventajas:

- el receptor permanece estable;
- el entrenamiento puede consumir recursos sin bloquear inferencias;
- el inferidor solo carga modelos válidos;
- se pueden escalar entrenamiento e inferencia por separado;
- permite versionar y auditar cada modelo.

Inconvenientes:

- requiere crear contratos internos;
- hay que resolver correlación de respuestas;
- hay que implementar recarga o reinicio controlado del modelo.

### Alternativa C: receptor + inferencia y entrenador separado

Es un punto intermedio: el receptor e inferencia comparten proceso, pero el entrenamiento se ejecuta aparte.

Es más sencilla que tres contenedores y evita que el entrenamiento bloquee tanto el servicio, pero conserva parte del acoplamiento actual.

## Recomendación

Para producción utilizaría tres servicios:

```text
machining-receiver
machining-trainer
machining-inference
```

Con una cola interna —Redis Streams, RabbitMQ o inicialmente una cola HTTP interna— y un volumen de modelos versionados.

El orden correcto sería:

1. `aiMode=1` recibe y almacena datos.
2. `analysis.stop` publica una tarea de entrenamiento.
3. `machining-trainer` entrena y publica un checkpoint.
4. `machining-inference` valida y carga ese checkpoint.
5. `aiMode=2` utiliza exclusivamente el modelo cargado.
6. `machining-receiver` entrega `analysis.result` al cliente.

Importante: no basta con añadir tres servicios al YAML. El código actual no tiene todavía un receptor desacoplado ni un protocolo interno entre entrenamiento e inferencia; habría que implementarlos.

El siguiente paso debería ser definir el contrato interno de estos tres servicios y después adaptar el Compose. No he modificado archivos ni reiniciado contenedores.

