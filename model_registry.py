"""Load RTSP model runtimes through built-in or local plugin factories.

Plugins define ``register_models(register_model)`` and register factories with
``register_model(name, factory)``. A factory receives ``(checkpoint, task,
device)`` and returns ModelRuntime. All streamers consume 44100 Hz, two-channel
PCM16 counts through ``push(pcm, sample_rate=44100)`` and expose processed_frames
and pending_frames. Result rows use the existing classification or reconstruction
schema, including each window's frame and time boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from numbers import Integral
from pathlib import Path
import re
import sys
from typing import Any, Callable
from uuid import uuid4

from classification_streaming import StreamingClassifier
from Integration.simulate_monitor import load_engine as load_classifier


PROJECT_ROOT = Path(__file__).resolve().parent
BUILTIN_FAMILIES = {'cnn': 'CNN1D-VAE', 'lstm': 'LSTM-VAE'}
TASKS = ('classification', 'reconstruction')
MODEL_NAME = re.compile(r'[A-Za-z][A-Za-z0-9_-]*\Z', re.ASCII)


@dataclass
class ModelRuntime:
    engine: Any
    streamer: Any
    model_family: str
    task: str
    window_frames: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError('ModelRuntime task must be classification or reconstruction')
        if not isinstance(self.model_family, str) or not self.model_family.strip():
            raise ValueError('ModelRuntime needs a nonempty model_family')
        if self.window_frames is None:
            self.window_frames = getattr(self.engine, 'valid_frames', None)
        if self.window_frames is None:
            self.window_frames = getattr(getattr(self.engine, 'config', None), 'sequence_length', None)
        if isinstance(self.window_frames, bool) or not isinstance(self.window_frames, Integral) or self.window_frames < 1:
            raise ValueError('ModelRuntime needs a positive window_frames or an engine window length')
        self.window_frames = int(self.window_frames)
        self.metadata = dict(self.metadata)

    @property
    def device(self):
        return str(self.metadata.get('device', getattr(self.engine, 'device', 'unknown')))

    @property
    def class_names(self):
        return list(self.metadata.get('class_names', getattr(self.engine, 'class_names', [])))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot import Python module: {path}')
    module = importlib.util.module_from_spec(spec)
    # Dataclasses and other module-aware Python tools need this during execution.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_reconstruction(model, checkpoint, device='auto'):
    """Reuse the original VAE engine while restoring its temporary import names."""
    folder = PROJECT_ROOT / BUILTIN_FAMILIES[model]
    previous = {name: sys.modules.get(name) for name in ('model', 'data')}
    try:
        sys.modules['model'] = _load_module(f'_rtsp_{model}_model', folder / 'model.py')
        sys.modules['data'] = _load_module(f'_rtsp_{model}_data', folder / 'data.py')
        runtime = _load_module(f'_rtsp_{model}_runtime', folder / 'runtime.py')
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    engine = runtime.VAEEngine.from_checkpoint(checkpoint, device=device)
    return engine, runtime.StreamingPredictor(engine)


def _builtin_factory(model, context_provider=None):
    def factory(checkpoint, task, device):
        if task == 'classification':
            engine = load_classifier(model, checkpoint, device=device)
            # Context-aware socket models receive a session-bound provider in
            # SocketTrainingBridge.  The registry keeps the provider optional
            # so loading the engine itself does not fail before the session is
            # created.
            streamer = StreamingClassifier(engine, context_provider=context_provider)
        else:
            engine, streamer = load_reconstruction(model, checkpoint, device=device)
        return ModelRuntime(engine, streamer, BUILTIN_FAMILIES[model], task)
    return factory


def load_runtime(model, checkpoint, task, device='auto', plugins=(), context_provider=None):
    """Build a fresh registry and load one model, without sharing model instances.

    Local .py plugins execute when loaded. Registering a built-in name or another
    plugin's name twice is an error; registrations never carry into a later call.
    Plugin metadata can supply device, class_names, model_status,
    normalizer_provenance, synthetic_only or label_semantics when the engine does
    not expose the corresponding existing-model attributes.
    """
    if not isinstance(model, str) or not MODEL_NAME.fullmatch(model):
        raise ValueError('Model id must start with an English letter and contain only letters, digits, _ or -')
    model = model.lower()
    if task not in TASKS:
        raise ValueError('Task must be classification or reconstruction')
    registry: dict[str, Callable] = {}

    def register_model(name, factory):
        if not isinstance(name, str) or not MODEL_NAME.fullmatch(name):
            raise ValueError('Registered model id must start with an English letter and contain only letters, digits, _ or -')
        name = name.lower()
        if name in registry:
            raise ValueError(f'Model id is already registered: {name}')
        if not callable(factory):
            raise TypeError(f'Model factory must be callable: {name}')
        registry[name] = factory

    for name in BUILTIN_FAMILIES:
        register_model(name, _builtin_factory(name, context_provider=context_provider))
    for filename in plugins or ():
        path = Path(filename).expanduser().resolve()
        if path.suffix.lower() != '.py' or not path.is_file():
            raise ValueError(f'Model plugin must be an existing local .py file: {path}')
        module = _load_module(f'_rtsp_model_plugin_{uuid4().hex}', path)
        register = getattr(module, 'register_models', None)
        if not callable(register):
            raise ValueError(f'Model plugin must define register_models(register_model): {path}')
        register(register_model)
    if model not in registry:
        raise ValueError(f'Unknown model id {model!r}; registered models: {", ".join(registry)}')
    runtime = registry[model](Path(checkpoint).expanduser().resolve(), task, device)
    if not isinstance(runtime, ModelRuntime):
        raise TypeError(f'Model factory {model!r} must return ModelRuntime')
    if runtime.task != task:
        raise ValueError(f'Model factory {model!r} returned task {runtime.task!r}, expected {task!r}')
    if not callable(getattr(runtime.streamer, 'push', None)):
        raise TypeError(f'Model factory {model!r} must provide a streamer.push method')
    if any(not hasattr(runtime.streamer, field) for field in ('processed_frames', 'pending_frames')):
        raise TypeError(f'Model factory {model!r} streamer needs processed_frames and pending_frames')
    return runtime
