"""Qualify the scalar active-KV attention of the installed SDK on one Neuron core.

The padded text of the Neuron policy runs the private ``_attention_cte`` of
``nkilib.core.attention.attention_cte`` with a ``kv_used_len`` scalar
(``model.neuron.scalar_flash_attention``). That function is internal to nkilib
and can change with the SDK. On an SDK other than the one of the README, run
this tool before serving: every case must pass.

Each case compares the kernel with the FP32 softmax attention over the first
``kv_used_len`` keys, on the head layout of one TP8 rank of the trunk (3 query
heads, 1 key/value head, head dim 128). The keys past ``kv_used_len`` hold
zeros, as ``scalar_text_keys`` writes them, or random values, which the kernel
must also ignore. The pass bound is 1 % relative L2 error.

Usage (on a Trainium host): python -m praxis.aws_trainium.tools.qualify_scalar_attention [--core 0]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CASES = (
    # (query rows, key rows, valid text tokens of capacity 64)
    (380, 380, 13),
    (380, 380, 1),
    (380, 380, 64),
    (1872, 2252, 13),
    (1872, 4124, 40),
    (128, 2252, 7),
)
BOUND = 0.01


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--platform-target", default="auto")
    ap.add_argument("--cache", type=Path, default=Path("outputs/neuron_cache/qualify"))
    args = ap.parse_args()
    from praxis.aws_trainium.environment import (
        apply_worker_environment,
        resolve_platform_target,
    )

    apply_worker_environment(
        args.cache.resolve(), resolve_platform_target(args.platform_target)
    )
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(args.core)
    import torch

    from praxis.aws_trainium.model.neuron import scalar_flash_attention as private

    module = __import__(
        "nkilib.core.attention.attention_cte", fromlist=["_attention_cte"]
    )
    call = private.make_scalar_flash_call()
    compiled = torch.compile(call, backend="neuron", fullgraph=True, dynamic=False)
    device = torch.device("neuron", 0)
    scale = 128**-0.5
    results = []
    gen = torch.Generator().manual_seed(1234)
    for nq, nk, valid in CASES:
        used = nk - 64 + valid
        q = torch.randn(3, nq, 128, generator=gen).bfloat16()
        k = torch.randn(1, nk, 128, generator=gen).bfloat16()
        v = torch.randn(1, nk, 128, generator=gen).bfloat16()
        ref = (
            torch.softmax(
                (q.float() @ k[:, :used].float().transpose(1, 2)) * scale, dim=-1
            )
            @ v[:, :used].float()
        )
        for tail in ("zeros", "random"):
            kk, vv = k.clone(), v.clone()
            if tail == "zeros":
                kk[:, used:] = 0
                vv[:, used:] = 0
            out = (
                compiled(
                    q.to(device),
                    kk.to(device),
                    vv.to(device),
                    scale,
                    torch.tensor([used], dtype=torch.int32).to(device),
                )
                .cpu()
                .float()
            )
            err = float((out - ref).norm() / ref.norm())
            ok = bool(torch.isfinite(out).all()) and err < BOUND
            results.append(dict(nq=nq, nk=nk, used=used, tail=tail, rel_l2=err, ok=ok))
            print(json.dumps(results[-1]), flush=True)
    passed = all(r["ok"] for r in results)
    print(
        json.dumps(
            dict(
                attention_cte=module.__file__,
                passed=passed,
            )
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
