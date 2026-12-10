Voy a convertir esto en un flujo completo y verificable: `aiMode=1` quedará dedicado a captura/entrenamiento supervisado y `aiMode=2` a inferencia y respuestas por socket. Primero revisaré `resumen.md` y el estado actual del repositorio para no perder lo ya implementado; después ajustaré finalización, dataset, cola de entrenamiento y estados del socket, y lo probaré con sesiones aisladas.

Compact conversation

Voy a completar la integración en el código existente y validar el flujo con pruebas aisladas. La separación será estricta: `aiMode=1` captura datos etiquetados y encola el entrenamiento al recibir `analysis.stop`; `aiMode=2` solo ejecuta inferencia y publica `analysis.result` por el mismo socket.

La primera capa ya quedó implementada: el servicio ahora espera a que termine el audio antes de procesar `analysis.stop`, exporta sesiones `aiMode=1` al formato de `segments_5s`, encola el entrenamiento fuera del bucle del socket y añade publicación de resultados `analysis.result` para `aiMode=2`. Ahora estoy verificando compatibilidad con las pruebas existentes y corrigiendo cualquier contrato roto.

La validación focalizada pasó: `20 passed` para puente, coordinador y servidor TLS. También añadí la configuración de PyCharm con entrenamiento automático al detener una sesión, pero el entrenamiento solo avanzará cuando existan datos suficientes y particiones `train/val/test` sin fuga entre grabaciones. Haré ahora la comprobación de regresión del conjunto del proyecto.

Quedó preparado el flujo completo:

- `aiMode=1`: captura audio, contexto y `qualityClassification`; al recibir `analysis.stop`, detiene primero el audio y encola el entrenamiento en segundo plano.
- `aiMode=2`: ejecuta inferencia cada ventana completa de 5 segundos y devuelve `analysis.result` por el socket.
- Mapeo aplicado: `NON-COMPLIANT=1`, `POOR=2`, `COMPLIANT=3`, `GOOD=4`, `EXCELLENT=5`.
- El entrenamiento nunca usa predicciones del modelo ni `event.quality` como etiquetas.
- Se exportan sesiones a `runs/rtsp/training_data/raw/<sessionId>`.
- El estado queda en `session.metadata.json`: `queued`, `exporting`, `waiting_for_dataset`, `training`, `completed`, `promoted` o `failed`.
- El modelo entrenado se promociona para nuevas sesiones `aiMode=2`.

Archivos principales:

- [socket_training_coordinator.py](D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_coordinator.py)
- [socket_training_bridge.py](D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_bridge.py:849)
- [machining_monitor_socket.py](D:/proyecto/source/repos/MachiningAssistant/Integration/machining_monitor_socket.py:638)
- [main.py](D:/proyecto/source/repos/MachiningAssistant/main.py:120)
- Configuración local de PyCharm: [.idea/runConfigurations/main_monitor_socket.xml](D:/proyecto/source/repos/MachiningAssistant/.idea/runConfigurations/main_monitor_socket.xml)

Ejecuta desde PyCharm `main_monitor_socket` o desde PowerShell:

```powershell
& .venv\Scripts\python.exe main.py `
  --mode monitor-socket `
  --model cnn `
  --checkpoint models\cnn-quality-demo.pt `
  --device cpu `
  --training-with-context `
  --auto-train-on-stop `
  --auto-promote
```

Antes de que entrene realmente, `source_splits.csv` debe contener grabaciones independientes en `train`, `val` y `test`. Además, el conjunto `train` necesita al menos dos calificaciones diferentes y, por defecto, 120 ventanas etiquetadas.

Validación realizada: `20 passed` en socket, puente y coordinador. La suite general obtuvo `488 passed`, con 15 fallos existentes en pruebas multimodales, CUDA y RTSP sobre Windows, fuera de estos archivos modificados.

