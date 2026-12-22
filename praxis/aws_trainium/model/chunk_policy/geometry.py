"""policy positions in main's unchanged physical text/anchor/clean/target layout."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyGeometry:
    height: int
    width: int
    text_tokens: int
    depth: int

    def __post_init__(self):
        if any(type(v) is not int for v in (self.height, self.width, self.text_tokens, self.depth)):
            raise ValueError('Geometry values must be integers')
        if self.height not in (8, 9) or self.width != 39 or self.text_tokens < 1 or self.depth not in range(4):
            raise ValueError('Require policy h8/h9, width39, nonempty text and depth0..3')

    @property
    def spatial_tokens(self):
        return self.height * self.width

    @property
    def global_tokens(self):
        return 4 + self.text_tokens + self.spatial_tokens

    @property
    def chunk_tokens(self):
        return 6 * self.spatial_tokens

    @property
    def clean_frames(self):
        return 6 * self.depth

    @property
    def noised_frames(self):
        return 6 * (self.depth + 1)

    def video_positions(self, frames, first_frame, *, decoder=False):
        import torch
        factor = 2 if decoder else 1
        spatial = (1 + torch.arange(self.height * factor)[:, None] * 360
                   + torch.arange(self.width * factor)[None, :])
        times = (torch.arange(frames) + first_frame) * 129600
        return (times[:, None] + spatial.flatten()[None]).flatten()

    def source_positions(self, *, decoder=False):
        """All main slots; clean/future slots share training RoPE coordinates.

        Physical globals remain registers/text/anchor. Reordering those tokens
        also reorders their positions, so every attention sees the same set.
        """
        import torch
        registers = torch.zeros(4, dtype=torch.int64)
        if decoder:
            return torch.cat((registers, self.video_positions(24, 0, decoder=True)))[None]
        return torch.cat((registers,
            129600 + torch.arange(1, self.text_tokens + 1),
            self.video_positions(1, 0), self.video_positions(18, 2),
            self.video_positions(24, 2)))[None]

    def target_positions(self, *, decoder=False):
        import torch
        globals_ = 4 if decoder else self.global_tokens
        chunk = self.chunk_tokens * (4 if decoder else 1)
        clean = 0 if decoder else self.depth
        target = globals_ + ((0 if decoder else 3) + self.depth) * chunk
        indices = torch.cat((torch.arange(globals_ + clean * chunk),
                             torch.arange(target, target + chunk)))
        return self.source_positions(decoder=decoder).index_select(1, indices)


def configure_geometry(geometry):
    """Bind only shapes, before main modules capture their contract constants.

    Feature flags, precision and optimization dispatch policy are untouched.
    Every native worker serves one static spatial/text geometry.
    """
    from praxis.aws_trainium.model import contract
    if not isinstance(geometry, PolicyGeometry):
        raise TypeError('Require PolicyGeometry')
    previous = getattr(contract, '_chunk_policy_geometry', None)
    identity = (geometry.height, geometry.width, geometry.text_tokens)
    if previous is not None and previous != identity:
        raise RuntimeError('Use a fresh worker for another spatial/text geometry')
    import sys
    if previous is None and 'praxis.aws_trainium.model.architecture.core' in sys.modules:
        raise RuntimeError('Configure policy geometry before importing model architecture')
    contract._chunk_policy_geometry = identity
    contract.LATENT_HEIGHT, contract.LATENT_WIDTH = geometry.height, geometry.width
    contract.TEXT_TOKENS = geometry.text_tokens
    contract.TEXT_SHAPE = (1, geometry.text_tokens, contract.TEXT_DIM)
    contract.ANCHOR_SHAPE = (1, 192, 1, geometry.height, geometry.width)
    contract.HISTORY_SHAPE = contract.FUTURE_SHAPE = (1, 192, 6, geometry.height, geometry.width)
    contract.DECODER_SHAPE = (1, 48, 6, 2 * geometry.height, 2 * geometry.width)
    contract.CHUNK_TOKENS = geometry.chunk_tokens
    contract.ENCODER_GLOBAL_TOKENS = geometry.global_tokens
    contract.DECODER_CHUNK_TOKENS = 4 * geometry.chunk_tokens
    contract.ENCODER_SOURCE_TOKENS = geometry.global_tokens + 7 * geometry.chunk_tokens
    contract.DECODER_SOURCE_TOKENS = 4 + 16 * geometry.chunk_tokens
    return geometry
