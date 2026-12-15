import torch
from praxis.aws_trainium.model.contract import CHUNK_TOKENS, ENCODER_TAP_BLOCKS, MAX_HISTORY, TRUNK_DIM
from contextlib import contextmanager

def project_tap(module, feat):
    if module.tap_norm_scale is not None:
        mean_sq = torch.mean(feat ** 2, dim=-1, keepdim=True, dtype=torch.float32)
        normalized = (feat.float() * torch.rsqrt(mean_sq + 0.0001)).to(feat.dtype)
        feat = (normalized * module.tap_norm_scale).to(feat.dtype)
    return module.tap_proj(feat)

class ActionProjectionCache:
    # Taps arrive left-padded to the depth-3 layout (ActionExpert.forward), so the
    # reused prefix always spans every history slot.
    prefix_rows = MAX_HISTORY * CHUNK_TOKENS

    def __init__(self, *, target_rows=CHUNK_TOKENS, tap_count=len(ENCODER_TAP_BLOCKS)):
        self.target_rows, self.tap_count = target_rows, tap_count
        self.phase = 0
        self._text, self._taps = None, []

    def close(self):
        self.phase = -1
        self._text, self._taps = None, []

    @contextmanager
    def step(self, *, phase):
        if phase != self.phase + 1 or phase not in (1, 2):
            raise RuntimeError('Action projection requires collect then reuse')
        self.phase, self._next, self._text_done = phase, 0, False
        try:
            yield self
            if not self._text_done or self._next != self.tap_count:
                raise RuntimeError('Incomplete action projection step')
        finally:
            if phase == 2:
                self.close()

    def project_text(self, module, globals_):
        if self._text_done:
            raise RuntimeError('Duplicate action globals')
        self._text_done = True
        if self.phase == 1:
            value = module.text_proj(globals_)
            with torch.inference_mode(False):
                self._text = value.clone()
            return value
        return self._text

    def project_tap(self, module, index, feat):
        if index != self._next or not self._text_done:
            raise RuntimeError('Action taps must be consumed in order')
        if feat.shape[1:] != (self.prefix_rows + self.target_rows, TRUNK_DIM):
            raise ValueError('Action tap geometry changed')
        if self.phase == 1:
            value = project_tap(module, feat)
            with torch.inference_mode(False):
                self._taps.append(value[:, :self.prefix_rows].clone())
        else:
            value = project_tap(module, feat[:, self.prefix_rows:])
            value = torch.cat((self._taps[index], value), dim=1)
        self._next += 1
        return value
