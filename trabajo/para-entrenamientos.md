Voy a revisar `recomendacion.md` y el flujo actual de `analysis.stop` para decirte con precisión qué se puede automatizar, qué condiciones debe comprobar y qué límites tiene el entrenamiento automático desde el socket.

Sí, técnicamente se puede, pero no recomiendo que cada `analysis.stop` ejecute inmediatamente el entrenamiento.

La opción segura sería:

```text
analysis.stop
   ↓
finalizar y validar sesión
   ↓
añadirla al conjunto acumulado
   ↓
comprobar si existen train/val/test válidos
   ↓
encolar entrenamiento en un proceso separado
```

El socket no debería quedarse bloqueado entrenando. Actualmente `on_stop` solo marca la sesión como detenida y devuelve `stopped` en [socket_training_bridge.py](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_bridge.py:790). Si se lanzara el entrenamiento dentro de esa función, podría bloquear la respuesta del socket, la liberación del RTSP y la siguiente sesión.

## Condiciones para lanzar el entrenamiento

Solo debería encolarse si:

- `aiMode == 1`.
- La sesión tiene audio completo.
- Las ventanas tienen `qualityClassification` válida.
- No existen etiquetas `mixed` o ausentes.
- El contexto es válido si se usa `--with-context`.
- El conjunto acumulado tiene fuentes independientes para `train`, `val` y `test`.
- `tools/check_dataset.py --target recorded` finaliza correctamente.
- No existe otro entrenamiento activo.

No se debe entrenar usando `predicted_label` de `live_predictions.jsonl`; esas son predicciones del modelo, no etiquetas reales. El procedimiento debe seguir el flujo del PDF: dataset validado, entrenamiento batch y evaluación posterior. [D:/proyecto/source/repos/MachiningAssistant/docs/operator-guide.pdf](D:/proyecto/source/repos/MachiningAssistant/docs/operator-guide.pdf)

## Arquitectura recomendada

Añadiría un `TrainingWorker` separado:

```text
Socket 7444
  └── analysis.stop
        ├── finaliza sesión
        ├── genera manifest
        ├── valida dataset
        └── training_queue.jsonl

TrainingWorker
  ├── prepara dataset
  ├── ejecuta main.py --mode train
  ├── ejecuta verify_classification.py
  ├── comprueba métricas
  └── publica best.pt solo si supera el umbral
```

El modelo que está atendiendo inferencias debe continuar usando el checkpoint actual mientras se entrena el nuevo. El nuevo `best.pt` solo debe sustituirse después de comprobar ACC, macro-F1, recall por clase y matriz de confusión.

## Configuración

No dejaría el comportamiento automático implícito. Usaría una configuración explícita, por ejemplo:

```text
AUTO_TRAIN_ON_AI_STOP=false
TRAINING_MIN_LABELED_WINDOWS=120
TRAINING_REQUIRE_CONTEXT=true
TRAINING_MODEL=cnn
TRAINING_DEVICE=cpu
```

Así se puede habilitar gradualmente sin que cualquier sesión `aiMode=1` inicie un proceso pesado.

La recomendación de [recomendacion.md](/D:/proyecto/source/repos/MachiningAssistant/recomendacion.md:140) es compatible con esto: captura durante el socket y entrenamiento automático posterior mediante un proceso separado, con bloqueo del checkpoint y evaluación obligatoria.

Conclusión: sí se puede automatizar después de `analysis.stop`, pero debe ser `stop → validar → encolar`, no `stop → entrenar directamente`. El siguiente paso concreto sería implementar el finalizador de sesión y el `TrainingWorker` con estados `queued`, `training`, `trained` y `rejected`.

