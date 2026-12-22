from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
import importlib
import threading
import torch
_DEPTH = ContextVar('video_action_neuron_guard_depth', default=0)
_REPORT = ContextVar('video_action_neuron_guard_report', default=None)
_LOCK = threading.RLock()
_FALLBACK_LIBRARY = None
_CPU_ONLY_OPS = {'aten::linalg_qr', 'aten::_linalg_svd', 'aten::_linalg_eigh', 'aten::linalg_cholesky_ex', 'aten::linalg_inv_ex', 'aten::linalg_lu_factor_ex', 'aten::linalg_ldl_factor_ex', 'aten::_linalg_slogdet', 'aten::_linalg_det', 'aten::cholesky_inverse', 'aten::triangular_solve', 'aten::linalg_eig'}

def _deny_cpu_op(name, *args, **kwargs):
    raise RuntimeError(f'Forbidden native Neuron CPU fallback operation: {name}')

def _install_known_cpu_denials():
    global _FALLBACK_LIBRARY
    if _FALLBACK_LIBRARY is not None:
        return
    library = torch.library.Library('aten', 'IMPL', 'PrivateUse1')
    for qualified in sorted(_CPU_ONLY_OPS):
        name = qualified.split('::', 1)[1]
        packet = getattr(torch.ops.aten, name)
        for overload in packet.overloads():
            operator = getattr(packet, overload)
            library.impl(operator, partial(_deny_cpu_op, qualified), allow_override=True)
    _FALLBACK_LIBRARY = library

def _forbid_raw_host_layout_copy(*args, **kwargs):
    raise RuntimeError('Forbidden Neuron noncontiguous-layout CPU fallback')

def _sdk_control():
    import torch_neuronx
    cast_policy = importlib.import_module('torch_neuronx.python_ops.cast_policy')
    cast_policy._write_to_noncontiguous_neuron_cpu_fallback = _forbid_raw_host_layout_copy
    _install_known_cpu_denials()
    return (torch_neuronx, lambda: torch.neuron.current_stream().synchronize())

@contextmanager
def native_compute_guard():
    depth = _DEPTH.get()
    if depth:
        token = _DEPTH.set(depth + 1)
        try:
            yield _REPORT.get()
        finally:
            _DEPTH.reset(token)
        return
    with _LOCK:
        sdk, synchronize = _sdk_control()
        report = {'fallback_ops': [], 'executed_ops': [], 'synchronized': False}
        depth_token = _DEPTH.set(1)
        report_token = _REPORT.set(report)
        try:
            sdk.clear_op_tracking()
            yield report
            synchronize()
            report['synchronized'] = True
            report['fallback_ops'] = list(sdk.get_fallback_ops())
            report['executed_ops'] = list(sdk.get_executed_ops())
            if report['fallback_ops']:
                raise RuntimeError('Neuron computation used CPU fallback; result rejected: ' + ', '.join((str(name) for name in report['fallback_ops'])))
        finally:
            _REPORT.reset(report_token)
            _DEPTH.reset(depth_token)
