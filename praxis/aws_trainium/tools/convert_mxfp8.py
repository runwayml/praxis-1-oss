"""Convert a praxis checkpoint to MXFP8 routed experts for the Neuron MX kernels.

The format is that of :mod:`praxis.aws_trainium.mxfp8`. Each of the 34 routed
expert weights becomes ``float8_e4m3fn`` values under its key plus ``uint8``
E8M0 scales under ``<key>_scale``. Every other tensor is copied byte for
byte, in the same shard. ``config.json`` is copied unchanged, and
``quantization_config.json`` marks the format. The output is a praxis
checkpoint directory that only the Trainium loader reads.

Usage (holds one shard in memory):
    python -m praxis.aws_trainium.tools.convert_mxfp8 --src checkpoints/praxis-1-yam \\
        --out checkpoints/praxis-1-yam-mxfp8
    python -m praxis.aws_trainium.tools.convert_mxfp8 --src ... --out ... --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch

from praxis.aws_trainium import mxfp8 as M

COPIED_FILES = ("config.json", "LICENSE", "README.md")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _index(path: Path) -> dict[str, str]:
    return json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]


def convert(src: Path, out: Path, *, log=print, routed_count: int = 34) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    weight_map = _index(src)
    routed = sorted(k for k in weight_map if M.is_routed_key(k))
    if len(routed) != routed_count:
        raise ValueError(
            f"Expected {routed_count} routed expert weights, found {len(routed)}"
        )
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    new_map, report, total = {}, {}, 0
    for shard in sorted(set(weight_map.values())):
        tick = time.time()
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as f:
            metadata = f.metadata()
            for key in f.keys():
                value = f.get_tensor(key)
                if key in routed:
                    if value.dtype != torch.bfloat16 or value.ndim != 3:
                        raise ValueError(f"{key}: expected a rank-3 BF16 routed weight")
                    q, s = M.quantize_mxfp8(value)
                    tensors[key], tensors[key + M.SCALE_SUFFIX] = q, s
                    report[key] = M.error_stats(value, q, s)
                    new_map[key + M.SCALE_SUFFIX] = shard
                else:
                    tensors[key] = value
                new_map[key] = shard
        save_file(tensors, str(out / shard), metadata=metadata)
        total += (out / shard).stat().st_size
        log(f"{shard}: {len(tensors)} tensors in {time.time() - tick:.0f} s")
        del tensors
    index = {
        "metadata": {"total_size": total},
        "weight_map": dict(sorted(new_map.items())),
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )
    for name in COPIED_FILES:
        if (src / name).exists():
            shutil.copyfile(
                src / name, out / name
            )  # copyfile: no xattrs on some mounts
    source_sha = _sha256(src / "model.safetensors.index.json")
    (out / M.CONFIG_NAME).write_text(
        json.dumps(M.quantization_config(routed, source_sha), indent=2) + "\n"
    )
    (out / "mxfp8_error_report.json").write_text(json.dumps(report, indent=2) + "\n")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{_sha256(p)}  {p.name}\n" for p in files))
    log(f"done in {time.time() - started:.0f} s: {out}")
    return report


def verify(src: Path, out: Path, *, log=print) -> list[str]:
    """Check the conversion: keys, dtypes, untouched tensors bit-identical, and each
    routed weight equal to a fresh quantization of the source with a small error."""
    from safetensors import safe_open

    if M.routed_format(out) != "mxfp8":
        return [f"{out} has no MXFP8 {M.CONFIG_NAME}"]
    src_map, out_map = _index(src), _index(out)
    routed = sorted(k for k in src_map if M.is_routed_key(k))
    expected = set(src_map) | {k + M.SCALE_SUFFIX for k in routed}
    failures = []
    if set(out_map) != expected:
        failures.append(f"key set differs: {sorted(set(out_map) ^ expected)[:5]}")
        return failures
    if (out / "config.json").read_bytes() != (src / "config.json").read_bytes():
        failures.append("config.json differs from the source")
    handles: dict[tuple[str, str], object] = {}

    def get(root: Path, mapping: dict, key: str) -> torch.Tensor:
        name = mapping[key]
        if (str(root), name) not in handles:
            handles[(str(root), name)] = safe_open(str(root / name), framework="pt")
        return handles[(str(root), name)].get_tensor(key)

    rel = []
    for key in sorted(src_map):
        a = get(src, src_map, key)
        if key not in routed:
            b = get(out, out_map, key)
            same = (
                a.dtype == b.dtype
                and a.shape == b.shape
                and torch.equal(
                    a.contiguous().reshape(-1).view(torch.uint8),
                    b.contiguous().reshape(-1).view(torch.uint8),
                )
            )
            if not same:
                failures.append(f"{key}: changed")
            continue
        q, s = get(out, out_map, key), get(out, out_map, key + M.SCALE_SUFFIX)
        if q.dtype != M.FP8_DTYPE or s.dtype != torch.uint8 or q.shape != a.shape:
            failures.append(
                f"{key}: layout {q.dtype} {tuple(q.shape)} / {s.dtype} {tuple(s.shape)}"
            )
            continue
        fresh_q, fresh_s = M.quantize_mxfp8(a)
        if not (
            torch.equal(fresh_s, s)
            and torch.equal(fresh_q.view(torch.uint8), q.view(torch.uint8))
        ):
            failures.append(
                f"{key}: stored values differ from a fresh quantization of the source"
            )
        stats = M.error_stats(a, q, s)
        rel.append(stats["rel_l2"])
        if stats["rel_l2"] > 0.05 or stats["cosine"] < 0.998:
            failures.append(f"{key}: error too large {stats}")
    log(
        f"verified {len(routed)} routed weights (rel_l2 {min(rel):.4f}..{max(rel):.4f}) and"
        f" {len(src_map) - len(routed)} untouched tensors; failures: {len(failures)}"
    )
    for failure in failures[:20]:
        log("  FAIL " + failure)
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--src", type=Path, required=True, help="BF16 praxis checkpoint directory"
    )
    ap.add_argument(
        "--out", type=Path, required=True, help="output checkpoint directory"
    )
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    src, out = args.src.expanduser().resolve(), args.out.expanduser().resolve()
    if src == out:
        raise SystemExit("--out must differ from --src")
    if not args.verify_only:
        if (out / "model.safetensors.index.json").exists():
            raise SystemExit(f"{out} holds a checkpoint; remove it first")
        convert(src, out)
    if not args.no_verify and verify(src, out):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
