import hashlib
import json
from pathlib import Path
MAX_PLAN_BYTES = 1024 * 1024

def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f'Duplicate ownership plan key: {name}')
        result[name] = value
    return result

def _reject_constant(value):
    raise ValueError(f'Nonfinite ownership plan number: {value}')

def read_ownership_document(path):
    if not isinstance(path, (str, Path)) or not str(path).strip() or '://' in str(path):
        raise ValueError('Expert ownership plan must be a nonempty local path')
    with Path(path).expanduser().open('rb') as stream:
        raw = stream.read(MAX_PLAN_BYTES + 1)
    if not raw or len(raw) > MAX_PLAN_BYTES:
        raise ValueError('Expert ownership plan must contain at most1MiB of JSON')
    value = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError('Expert ownership plan must be a JSON mapping')
    return value

def ownership_document_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
