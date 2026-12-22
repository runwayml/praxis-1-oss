"""Explicit, external checkpoint identities for the supported policy architecture.

Contracts contain data only: typed JSON comparisons and asset digests. They never
select Python classes, import modules, or change the model's numerical equations.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


# Version of the positional layout implemented by this policy. The external
# contract asserts that its checkpoint uses this layout; it cannot select another.
SUPPORTED_LAYOUT_STAMP = 20260924


def validate_layout_stamp(value):
    if type(value) is not int or value != SUPPORTED_LAYOUT_STAMP:
        raise ValueError('Checkpoint layout stamp is not supported by this policy architecture')


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _json_value(value):
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_json_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _json_value(item) for key, item in value.items())
    return False


def _typed_equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(
            _typed_equal(actual[key], value) for key, value in expected.items())
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _typed_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Contract JSON contains a duplicate key')
        result[key] = value
    return result


def _validate_document(value):
    required = {'schema_version', 'selected_head', 'head_dimensions', 'layout_stamp',
                'metadata_sha256', 'config_sha256', 'config_assertions', 'codec_identity'}
    if type(value) is not dict or set(value) != required:
        raise ValueError('Checkpoint contract fields differ from schema version 1')
    if type(value['schema_version']) is not int or value['schema_version'] != 1:
        raise ValueError('Unsupported checkpoint contract schema version')
    heads = value['head_dimensions']
    if type(heads) is not dict or len(heads) != 18:
        raise ValueError('Require the complete 18-head checkpoint inventory')
    for name, dims in heads.items():
        if (type(name) is not str or not name or '.' in name or '\x00' in name
                or type(dims) is not list or len(dims) != 2
                or any(type(dim) is not int or dim <= 0 for dim in dims)):
            raise ValueError('Invalid checkpoint head key or dimensions')
    selected = value['selected_head']
    if type(selected) is not str or selected not in heads or heads[selected] != [80, 20]:
        raise ValueError('Selected checkpoint head must have action/proprio dimensions 80/20')
    validate_layout_stamp(value['layout_stamp'])
    if not all(_digest(value[key]) for key in ('metadata_sha256', 'config_sha256')):
        raise ValueError('Checkpoint metadata and configuration require SHA256 digests')
    assertions = value['config_assertions']
    if type(assertions) is not list or not assertions:
        raise ValueError('Require explicit typed checkpoint configuration assertions')
    seen = set()
    for assertion in assertions:
        if type(assertion) is not dict or set(assertion) != {'path', 'expected'}:
            raise ValueError('Invalid checkpoint configuration assertion')
        path = assertion['path']
        if (type(path) is not list or not path or any(
                not (type(key) is str and bool(key) or type(key) is int and key >= 0)
                for key in path) or not _json_value(assertion['expected'])):
            raise ValueError('Invalid configuration assertion path or expected JSON value')
        if tuple(path) in seen:
            raise ValueError('Duplicate checkpoint configuration assertion path')
        seen.add(tuple(path))
    identity = value['codec_identity']
    if (type(identity) is not dict or set(identity) != {'pair', 'grammar', 'codec'}
            or any(type(item) is not str or not item for item in identity.values())
            or identity['pair'] != selected):
        raise ValueError('Require three nonempty codec identity strings bound to the selected head')


@dataclass(frozen=True)
class ConfigAssertion:
    path: tuple
    expected_json: str


@dataclass(frozen=True)
class CheckpointContract:
    selected_head: str
    layout_stamp: int
    metadata_sha256: str
    config_sha256: str
    _head_dimensions: tuple
    config_assertions: tuple
    _codec_identity_json: str
    sha256: str

    @property
    def head_dimensions(self):
        return dict(self._head_dimensions)

    @property
    def codec_identity(self):
        return json.loads(self._codec_identity_json)

    def validate_config(self, config):
        for index, assertion in enumerate(self.config_assertions):
            actual = config
            for key in assertion.path:
                if type(key) is str and type(actual) is dict and key in actual:
                    actual = actual[key]
                elif type(key) is int and type(actual) is list and key < len(actual):
                    actual = actual[key]
                else:
                    raise ValueError(f'Checkpoint configuration assertion {index} has no matching path')
            if not _typed_equal(actual, json.loads(assertion.expected_json)):
                raise ValueError(f'Checkpoint configuration assertion {index} differs')

    def validate_codec(self, codec):
        from collections.abc import Mapping
        if not isinstance(codec, Mapping):
            raise ValueError('Codec must be a mapping')
        for index, (key, expected) in enumerate(self.codec_identity.items()):
            if key not in codec or not _typed_equal(codec[key], expected):
                raise ValueError(f'Codec identity field {index} differs from the external contract')


def load_contract(path):
    """Read one explicit contract; no checkpoint discovery or identity fallback."""
    raw = Path(path).read_bytes()
    try:
        value = json.loads(raw, object_pairs_hook=_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('Invalid checkpoint contract JSON') from exc
    _validate_document(value)
    return CheckpointContract(
        selected_head=value['selected_head'], layout_stamp=value['layout_stamp'],
        metadata_sha256=value['metadata_sha256'], config_sha256=value['config_sha256'],
        _head_dimensions=tuple((name, tuple(dims)) for name, dims in value['head_dimensions'].items()),
        config_assertions=tuple(ConfigAssertion(tuple(item['path']), json.dumps(item['expected']))
                                for item in value['config_assertions']),
        _codec_identity_json=json.dumps(value['codec_identity']),
        sha256=hashlib.sha256(raw).hexdigest())
