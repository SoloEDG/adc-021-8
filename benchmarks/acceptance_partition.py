"""Full-size acceptance run for joint partition + shard training.

Spec workload: seed 127, 1024 occurrences, left/right dims 64/48, hidden 256,
embedding 32, four real processes. Unequal hidden intervals are interleaved
with unequal occurrence shards; one rank owns zero parameters on a tower and
one rank owns zero samples. Three consecutive steps are compared item by item
against the single-process full-batch reference at absolute error 1e-11.
"""
import json
import tracemalloc

import numpy as np

from contrastive.pairs import synthetic
from contrastive.state import State
from contrastive.partition import ParamLayout, PARAM_NAMES
from contrastive.partitioned import PartitionedTrainer
from contrastive.engine import reference
from contrastive.sharded_state import split_state, audit_unique_ownership


def build_layout():
    # Unequal cuts, different per tower, rank 2 empty on the left tower.
    left = [(0, 60), (60, 150), (150, 150), (150, 256)]
    right = [(0, 90), (90, 90), (90, 200), (200, 256)]
    parts = []
    for r in range(4):
        shards = {}
        for prefix, cuts in (('left', left), ('right', right)):
            lo, hi = cuts[r]
            for suffix in ('w1', 'b1', 'w2'):
                shards['%s_%s' % (prefix, suffix)] = [lo, hi]
        parts.append({'rank': r, 'shards': shards})
    return ParamLayout.from_dict({'world': 4, 'partitions': parts})


def main():
    rng_seed, n_pairs, dl, dr, hidden, emb = 127, 1024, 64, 48, 256, 32
    data = synthetic(n_pairs, dl, dr, seed=rng_seed)
    state = State.fresh(dl, dr, hidden, emb, seed=rng_seed)
    layout = build_layout()
    # Interleaved, unequal occurrence shards; rank 3 owns zero samples.
    counts = [300, 256, 468, 0]
    assert sum(counts) == n_pairs

    # Single-process reference scratch peak over one full-batch update.
    tracemalloc.start()
    ref_one, _ = reference(state, data)
    _, ref_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    observations = []
    max_overall = 0.0
    with PartitionedTrainer(4) as trainer:
        current = state
        for step in range(3):
            got, report = trainer.step(current, data, layout, counts=counts, scalar_rank=2)
            expected, ref_report = reference(current, data)
            errs = {}
            for name in PARAM_NAMES:
                errs[name] = {
                    'param': float(np.max(np.abs(got.params[name] - expected.params[name]))),
                    'm': float(np.max(np.abs(got.m[name] - expected.m[name]))),
                    'v': float(np.max(np.abs(got.v[name] - expected.v[name]))),
                }
            step_max = max(max(v.values()) for v in errs.values())
            max_overall = max(max_overall, step_max, report['gradient_max_abs_error'])
            assert got.step == expected.step == step + 1
            assert got.fingerprint() == report['reassembled_fingerprint']
            assert abs(got.log_scale - expected.log_scale) <= 1e-12
            assert abs(report['scale_gradient'] - ref_report['scale_gradient']) <= 1e-12
            shards = split_state(got, layout, scalar_rank=2)
            audit = audit_unique_ownership(shards, layout, got.params)
            observations.append({
                'step': step + 1,
                'max_abs_error': step_max,
                'gradient_max_abs_error': report['gradient_max_abs_error'],
                'loss': report['loss'],
                'reference_loss': report['reference_loss'],
                'per_name_errors': errs,
                'ownership': {k: audit['names'][k]['owners'] for k in PARAM_NAMES},
                'worker_peaks': report['worker_traced_peak_bytes'],
                'resident_bytes': [e['resident_bytes_reported'] for e in report['per_rank']],
                'layout_budgets': [e['layout_total_budget_bytes'] for e in report['per_rank']],
            })
            current = got

    scratch = {
        'reference_full_batch_peak_bytes': ref_peak,
        'worker_peak_bytes': observations[-1]['worker_peaks'],
        'worker_minus_reference': [p - ref_peak for p in observations[-1]['worker_peaks']],
    }
    verdict = {
        'threshold': 1e-11,
        'max_abs_error_three_steps': max_overall,
        'passes_threshold': bool(max_overall <= 1e-11),
        'scratch': scratch,
        'scratch_within_reference': all(p <= ref_peak for p in observations[-1]['worker_peaks']),
        'observations': observations,
    }
    print(json.dumps(verdict, indent=2, default=float))
    assert verdict['passes_threshold'], 'numeric equivalence failed'
    assert verdict['scratch_within_reference'], 'worker scratch exceeds reference'


if __name__ == '__main__':
    main()
