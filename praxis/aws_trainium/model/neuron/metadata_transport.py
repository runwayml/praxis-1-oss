from datetime import timedelta
import time
import torch
import torch.distributed as dist
from praxis.aws_trainium.model.contract import WORLD_SIZE

PACKET_BYTES = 2048


def gather_broadcast(local, rank, group, timeout):
    slab = torch.empty((WORLD_SIZE, PACKET_BYTES), dtype=torch.uint8)
    rows = list(slab.unbind(0))
    deadline = time.monotonic() + timeout

    def wait(work):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or work.wait(timeout=timedelta(seconds=remaining)) is not True:
            raise TimeoutError('Metadata gather/broadcast timed out')

    wait(dist.gather(local, gather_list=rows if rank == 0 else None, dst=0,
                     group=group, async_op=True))
    wait(dist.broadcast(slab, src=0, group=group, async_op=True))
    return rows
