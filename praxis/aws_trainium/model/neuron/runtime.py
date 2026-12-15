import os
from pathlib import Path

REQUIRED_FALLBACK_ENV = {
    'TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION': '1', 'NEURON_FALLBACK_ENABLED': '0',
    'TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS': '1',
    'TORCH_NEURONX_CONTIGUOUS_FALLBACK_FATAL': '1'}


def fallback_disabled():
    return all(os.environ.get(key) == value for key, value in REQUIRED_FALLBACK_ENV.items())


def configure_native_runtime(cache_dir):
    if not fallback_disabled() or os.environ.get('NEURON_CC_FLAGS') != '--auto-cast=none -O1':
        raise RuntimeError('Require disabled fallback and fixed --auto-cast=none -O1')
    root = Path(cache_dir)
    settings = {'TORCH_NEURONX_DEBUG_DIR': str(root / 'artifacts')}
    for name, suffix in (('NEFF_CACHE_DIR', 'neff'), ('NEFF_LOCAL_CACHE_DIR', 'local'), ('HLO_CACHE_DIR', 'hlo')):
        key = 'TORCH_NEURONX_' + name
        settings[key] = os.environ.get(key) or str(root / suffix)
    for key, path in settings.items():
        Path(path).mkdir(parents=True, exist_ok=True)
        os.environ[key] = path
    return settings
