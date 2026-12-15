"""Torch-free definitions of the fixed streaming measurement protocol."""

WINDOW_FRAMES = 69
FRAME_ADVANCE = 24
FIRST_CHUNK = 3
CHUNKS = tuple(range(FIRST_CHUNK, 8))
STOPS = tuple(WINDOW_FRAMES + FRAME_ADVANCE * (chunk - FIRST_CHUNK) for chunk in CHUNKS)
ORDINARY_REPEATS = 20
HANDOFF_REPLAYS = 3
SUSTAINED_REPLAYS = 3
PREPARATION_PHASES = ('ingestion', 'prefill', 'early_setup')
PHASES = (*PREPARATION_PHASES, 'response', 'deferred')
EXTRAS = ('prefix_upload', 'final_upload', 'output_conversion')
RESPONSE_PARTS = ('frame_normalization', 'vae_final_update', 'proprio_setup', 'policy_sample')
ORDER = ('prefix_upload', *PREPARATION_PHASES,
         'final_upload', 'response', 'deferred', 'output_conversion')
EXPECTED_COUNTS = dict(warmup=len(CHUNKS) + 1, ordinary=ORDINARY_REPEATS,
                       handoff=HANDOFF_REPLAYS * len(CHUNKS),
                       sustained=SUSTAINED_REPLAYS * len(CHUNKS))
EXPECTED_REQUESTS = sum(EXPECTED_COUNTS.values())


def make_plan():
    """Return fresh request descriptors; validators share definitions, not this loop."""
    plan = []

    def add(mode, replay, chunks, reset_each):
        for index, chunk in enumerate(chunks):
            plan.append(dict(
                request_id=f'{mode}-{replay:02d}-chunk{chunk}',
                protocol_mode=mode, replay_index=replay, chunk=chunk,
                stop=WINDOW_FRAMES + FRAME_ADVANCE * (chunk - FIRST_CHUNK),
                bootstrap=chunk == FIRST_CHUNK, reset=reset_each or index == 0,
                session_id=f'{mode}-{replay:02d}' + (f'-chunk{chunk}' if reset_each else '')))

    add('warmup', 0, CHUNKS, False)
    add('warmup', 1, [FIRST_CHUNK + 1], True)
    for repeat in range(ORDINARY_REPEATS):
        add('ordinary', repeat, [FIRST_CHUNK + 1], True)
    for replay in range(HANDOFF_REPLAYS):
        add('handoff', replay, CHUNKS, True)
    for replay in range(SUSTAINED_REPLAYS):
        add('sustained', replay, CHUNKS, False)
    return plan
