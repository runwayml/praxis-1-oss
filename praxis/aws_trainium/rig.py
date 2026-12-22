"""The bimanual rig session of the Trainium pipeline.

:class:`TrainiumBimanualSession` is :class:`praxis.bimanual.BimanualServeSession`
with one change in :meth:`~TrainiumBimanualSession.prepare`: the current frame
is encoded only when its latent is the anchor of the call, without a window
(a cold start, a refill: ``stream.anchor_frame()`` is None). With a window the
anchor is the window start and the cleans are the window; on Trainium both
come from the precompute, and no input of the call reads the current frame.

The Neuron worker group runs one operation at a time, so on a plan hit the
encode of the current frame would wait for the trunk of the plan and delay the
action expert. The inputs of every call keep their bits: the skipped latent
is never read. ``_boundary_latents`` keeps None for a call that did not encode
its current frame; ``prepare`` reads only its length.

``prepare`` is a copy of the praxis method with that change. Keep it in step
with :meth:`praxis.bimanual.BimanualServeSession.prepare`.
"""

from __future__ import annotations

import numpy as np
import torch

from praxis import bimanual
from praxis.robot_io import text_encoder_prompt


class TrainiumBimanualSession(bimanual.BimanualServeSession):
    """The bimanual serve session; ``prepare`` skips the unused current-frame encode."""

    def prepare(
        self, obs: dict, executed_rows: int | None = None
    ) -> bimanual.BimanualChunkInputs:
        """Update the context from ``obs`` and return the inputs of this chunk.

        ``executed_rows`` (real-time chunking) is the number of rows that the
        robot ran since the previous call, off the chunk grid. The stream then
        appends that many stack rows (:meth:`_append_rows`). None keeps the
        chunk grid.
        """
        if bool(obs.get("reset_context") or obs.get("__reset_context__")):
            self.restart()
        override = obs.get("task") or obs.get("prompt")
        if override:
            if isinstance(override, bytes):
                override = override.decode("utf-8", "replace")
            new = str(override).strip()
            if new and new != self.prompt:
                self.prompt = new
        pose16 = bimanual.extract_pose16(obs)
        stacks = bimanual.view_stacks(obs)
        cur_clip = self._clip({v: s[-1:] for v, s in stacks.items()})
        if self.stateless:
            self.restart()
        elif executed_rows is not None:
            self._append_rows(obs, stacks, int(executed_rows))
        elif self._boundary_latents:
            need = self.stream.expected_next_rows
            if any(s.shape[0] < need + 1 for s in stacks.values()):
                self.restart()
            else:
                clip = self._clip({v: s[-(need + 1) : -1] for v, s in stacks.items()})
                self.stream.append_executed(clip, bimanual.pose16_history(obs, need))
        cleans = self.stream.cleans(self.encode)
        d = len(cleans)
        af = self.stream.anchor_frame()
        # The change: the latent of the current frame is the anchor only
        # without a window. With a window no input reads it.
        cur: torch.Tensor | None = (
            self.encode(cur_clip).detach() if af is None else None
        )
        self._boundary_latents = [*self._boundary_latents, cur][-self._cap :]
        self._boundary_poses = [*self._boundary_poses, pose16][-self._cap :]
        anchor = cur if af is None else self.encode(af)
        bp = self.stream.boundary_poses() if d else None
        if d == 0:
            poses = pose16[None].astype(np.float32)
        elif bp is not None:
            poses = np.concatenate([bp, pose16[None]], axis=0).astype(np.float32)
        else:
            n = min(d + 1, len(self._boundary_poses))
            poses = np.stack(self._boundary_poses[-n:], axis=0).astype(np.float32)
        proprio, proprio_all = bimanual.proprio_tensors(poses, self.stats, self.device)
        return bimanual.BimanualChunkInputs(
            anchor=anchor,
            cleans=cleans,
            boundary_poses=poses,
            proprio=proprio,
            proprio_all=proprio_all,
            depth=d,
            pose_now=pose16,
            chunk_index=self.chunk_index,
            prompt=text_encoder_prompt(self.prompt),
        )
