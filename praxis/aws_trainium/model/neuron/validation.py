from collections.abc import Mapping
import math
import numbers
import torch


def require_finite(value, path='result'):
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and (not torch.isfinite(value).all()):
            raise FloatingPointError(f'Neuron policy returned nonfinite values at {path}')
    elif isinstance(value, Mapping):
        for key, item in value.items():
            require_finite(item, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite(item, f'{path}[{index}]')
    elif isinstance(value, numbers.Real) and (not math.isfinite(value)):
        raise FloatingPointError(f'Neuron policy returned a nonfinite scalar at {path}')
