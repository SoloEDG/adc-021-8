"""Command-line entry for joint partition + shard contrastive training."""
import argparse
import json

import numpy as np

from .pairs import synthetic, read_jsonl
from .state import State
from .schedule import batches
from .partition import ParamLayout, PARAM_NAMES
from .partitioned import PartitionedTrainer
from .engine import reference
from .sharded_state import split_state, audit_unique_ownership
from .partition_checkpoint import save_partitioned, load_partitioned


def default_layout(world, hidden):
    # Deterministic unequal cuts; the final rank absorbs the remainder and a
    # tower may assign an empty interval to a rank when hidden < world.
    cuts = []
    base = hidden // world
    for r in range(world):
        lo = min(r * base, hidden)
        hi = hidden if r == world - 1 else min((r + 1) * base, hidden)
        cuts.append([lo, hi])
    parts = []
    for r in range(world):
        shards = {}
        for prefix in ('left', 'right'):
            for suffix in ('w1', 'b1', 'w2'):
                shards['%s_%s' % (prefix, suffix)] = cuts[r]
        parts.append({'rank': r, 'shards': shards})
    return ParamLayout.from_dict({'world': world, 'partitions': parts})


def main():
    p = argparse.ArgumentParser(description='Partitioned real-process contrastive training')
    p.add_argument('--input')
    p.add_argument('--layout', help='partition layout JSON document')
    p.add_argument('--pairs', type=int, default=1024)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--embedding', type=int, default=32)
    p.add_argument('--seed', type=int, default=127)
    p.add_argument('--scalar-rank', type=int, default=0)
    p.add_argument('--checkpoint')
    p.add_argument('--restore')
    args = p.parse_args()

    data = read_jsonl(args.input) if args.input else synthetic(
        args.pairs, 64, 48, seed=args.seed)
    if not data:
        raise ValueError('training requires at least one pair')
    if args.restore:
        state, _, loaded_layout, scalar_rank, _ = load_partitioned(args.restore)
        layout = loaded_layout
        if layout.world != args.workers:
            raise ValueError('restored layout world must match --workers')
        args.scalar_rank = scalar_rank
    else:
        state = State.fresh(len(data[0].left), len(data[0].right),
                            args.hidden, args.embedding, seed=args.seed)
        layout = (ParamLayout.from_json_file(args.layout) if args.layout
                  else default_layout(args.workers, args.hidden))
        if layout.world != args.workers:
            raise ValueError('layout world must match --workers')

    reports = []
    with PartitionedTrainer(args.workers) as trainer:
        for _ in range(args.steps):
            for batch in batches(data, args.batch):
                got, report = trainer.step(state, batch, layout,
                                           scalar_rank=args.scalar_rank)
                expected, _ = reference(state, batch)
                max_error = max(float(np.max(np.abs(got.params[k]
                                                    - expected.params[k])))
                                for k in PARAM_NAMES)
                if max_error > 1e-11:
                    raise AssertionError('partitioned update mismatch')
                reports.append({
                    'step': got.step,
                    'parameter_max_abs_error': max_error,
                    'gradient_max_abs_error': report['gradient_max_abs_error'],
                    'm_max_abs_error': report['m_max_abs_error'],
                    'v_max_abs_error': report['v_max_abs_error'],
                    'counts': report['counts'],
                    'resident_bytes': [e['resident_bytes_reported']
                                       for e in report['per_rank']],
                    'worker_traced_peak_bytes': report['worker_traced_peak_bytes'],
                    'wire_bytes_sent': report['wire_bytes_sent'],
                })
                state = got

    result = {'reports': reports,
              'reassembled_fingerprint': state.fingerprint(),
              'scalar_rank': args.scalar_rank}
    if args.checkpoint:
        shards = split_state(state, layout, args.scalar_rank)
        audit = audit_unique_ownership(shards, layout, state.params)
        save_partitioned(args.checkpoint, shards, layout, args.scalar_rank, audit)
        result['checkpoint'] = args.checkpoint
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
