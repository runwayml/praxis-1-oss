"""Diagnostic graph-boundary variant of the unchanged distributed K/V math.

Owned projection/packing and all-gather execute in two compiled regions. The
base query graph, cache lifecycle, BF16 layout, FP32 Euler and complete finish
boundary are inherited unchanged. This is not a new packing or precision path.
"""
from .distributed_action_context import DistributedActionContext


class SplitDistributedActionContext(DistributedActionContext):
    """Expose owned producer and gather separately to the stage profiler."""

    def prepare(self, *, trunk_features, global_tokens, projection_cache):
        # Instance dispatch is intentional: profiling wraps these two entry
        # points, never this outer method, so stage spans are not nested.
        local = self.prepare_owned(trunk_features=trunk_features,
            global_tokens=global_tokens, projection_cache=projection_cache)
        return self.gather(local)

    def prepare_proof(self, *, trunk_features, global_tokens, projection_cache):
        """Return the actual gather input using the same two timed regions."""
        local = self.prepare_owned(trunk_features=trunk_features,
            global_tokens=global_tokens, projection_cache=projection_cache)
        gathered = self.gather(local)
        return local, gathered

    def witness(self, *, batch_size=1):
        return dict(super().witness(batch_size=batch_size),
            producer_partition='owned_then_gather',
            producer_compiled_boundaries=[
                'original owned projection, full-row K/V, RoPE/RMS and BF16 packing',
                'one BF16 all-gather of the unchanged flat rank record and reshape'],
            query_compiled_boundary='unchanged single-buffer full-head query/self/MLP graph',
            proof_compiled_boundaries='same owned and gather regions as timed prepare; no extra-output proof graph')
