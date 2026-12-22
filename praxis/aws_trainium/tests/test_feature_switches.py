"""The optimization switches of the ``neuron`` serve config block.

CPU only, no weights, no Neuron SDK: the checks of
``serve.config.neuron_settings`` and the ``contract.ENABLED_FEATURES`` values
that ``feature_overrides`` gives the workers.
"""

from __future__ import annotations

import pytest

from praxis.aws_trainium.model import contract
from praxis.aws_trainium.serve.config import (
    FEATURE_SWITCHES,
    feature_overrides,
    load_config,
    neuron_settings,
)

#: The baseline of an ablation: every switch of a code path off.
BASELINE = dict(
    qkv_kernel=False,
    moe_kernel="runway",
    moe_local_routing=False,
    decoder_cp=False,
    encoder_sp=False,
    encoder_gated_oproj_kernel=False,
    encoder_rope_norm_kernel=False,
    action_split_attention=False,
    action_layer_parallel_kv=False,
    action_kv_prefill=False,
)


def test_every_switch_sets_a_contract_feature() -> None:
    for name, (key, _) in FEATURE_SWITCHES.items():
        assert key in contract.ENABLED_FEATURES, name


def test_the_defaults_are_the_served_path() -> None:
    features = feature_overrides(neuron_settings({}))
    assert features == dict(
        qkv_projection_kernel=True,
        moe_kernel="nkilib_i",
        moe_local_lookup=True,
        decoder_cp8=True,
        encoder_sequence_parallel=True,
        encoder_gated_output_projection_kernel=False,
        encoder_rope_norm_kernel=False,
        action_split_attention=True,
        action_expert_layer_parallel=True,
        action_kv_prefill=True,
    )


def test_on_and_off_overrides(tmp_path) -> None:
    path = tmp_path / "serve.yaml"
    path.write_text("neuron:\n  decoder_cp: off\n")
    cfg = load_config(
        path,
        [
            "neuron.moe_kernel=runway",
            "neuron.encoder_sp=off",
            "neuron.moe_local_routing=off",
        ],
    )
    features = feature_overrides(neuron_settings(cfg))
    assert features["decoder_cp8"] is False
    assert features["moe_kernel"] == "runway"


@pytest.mark.parametrize(
    "steps",
    [
        # The cumulative order of the ablation: each step turns one group on.
        [
            {},
            dict(qkv_kernel=True),
            dict(moe_kernel="nkilib_i", moe_local_routing=True),
            dict(decoder_cp=True),
            dict(encoder_sp=True),
            dict(encoder_gated_oproj_kernel=True),
            dict(encoder_rope_norm_kernel=True),
            dict(action_split_attention=True),
            dict(action_layer_parallel_kv=True),
            dict(action_kv_prefill=True),
        ],
    ],
)
def test_the_ablation_order_validates(steps) -> None:
    n = dict(BASELINE)
    for step in steps:
        n.update(step)
        neuron_settings({"neuron": n})


@pytest.mark.parametrize(
    "switches, match",
    [
        (dict(decoder_cp=True), "decoder_cp needs neuron.qkv_kernel"),
        (dict(qkv_kernel=True, decoder_cp=True), "decoder_cp needs neuron.moe_kernel"),
        (dict(encoder_sp=True), "encoder_sp needs neuron.moe_kernel"),
        (dict(moe_local_routing=True), "moe_local_routing needs neuron.moe_kernel"),
        (
            dict(moe_kernel="nkilib_i", encoder_gated_oproj_kernel=True),
            "encoder_gated_oproj_kernel needs neuron.encoder_sp",
        ),
        (dict(action_layer_parallel_kv=True), "needs neuron.action_split_attention"),
        (dict(action_kv_prefill=True), "needs neuron.action_split_attention"),
        (dict(moe_kernel="dense"), "moe_kernel must be one of"),
        (dict(decoder_cp="yes"), "must be on or off"),
    ],
)
def test_unsupported_combinations_are_refused(switches, match) -> None:
    with pytest.raises(ValueError, match=match):
        neuron_settings({"neuron": dict(BASELINE, **switches)})
