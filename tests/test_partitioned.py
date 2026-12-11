import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contrastive.pairs import synthetic
from contrastive.state import State, commit
from contrastive.partition import ParamLayout, slice_array, PARAM_NAMES
from contrastive.sharded_state import (split_state, reassemble, shard_commit,
                                       audit_unique_ownership)
from contrastive.partitioned import PartitionedTrainer
from contrastive.engine import reference
from contrastive.partition_checkpoint import save_partitioned, load_partitioned


def layout_world4(hidden, left_cuts=None, right_cuts=None):
    # Default cuts: rank 3 gets nothing on the left tower (zero-parameter rank
    # for that tower); right tower has its empty rank at 1; all unequal.
    left_cuts = left_cuts or [(0, hidden // 4), (hidden // 4, hidden // 2),
                              (hidden // 2, hidden), (hidden, hidden)]
    right_cuts = right_cuts or [(0, hidden // 3), (hidden // 3, hidden // 3),
                                (hidden // 3, 3 * hidden // 4),
                                (3 * hidden // 4, hidden)]
    parts = []
    for r in range(4):
        shards = {}
        for prefix, cuts in (('left', left_cuts), ('right', right_cuts)):
            lo, hi = cuts[r]
            for suffix in ('w1', 'b1', 'w2'):
                shards['%s_%s' % (prefix, suffix)] = [lo, hi]
        parts.append({'rank': r, 'shards': shards})
    return ParamLayout.from_dict({'world': 4, 'partitions': parts})


class LayoutRules(unittest.TestCase):
    def test_intervals_must_cover_without_gap(self):
        bad = {'world': 2, 'partitions': [
            {'rank': 0, 'shards': {k: [0, 2] for k in
             ['left_w1', 'left_b1', 'left_w2', 'right_w1', 'right_b1', 'right_w2']}},
            {'rank': 1, 'shards': {k: [3, 8] for k in
             ['left_w1', 'left_b1', 'left_w2', 'right_w1', 'right_b1', 'right_w2']}},
        ]}
        with self.assertRaises(ValueError):
            ParamLayout.from_dict(bad).validate_against_params(State.fresh(4, 3, 8, 2).params)

    def test_tower_layers_must_share_cuts(self):
        data = {'world': 2, 'partitions': [
            {'rank': 0, 'shards': {'left_w1': [0, 2], 'left_b1': [0, 3],
                                   'left_w2': [0, 2], 'right_w1': [0, 4],
                                   'right_b1': [0, 4], 'right_w2': [0, 4]}},
            {'rank': 1, 'shards': {'left_w1': [2, 8], 'left_b1': [3, 8],
                                   'left_w2': [2, 8], 'right_w1': [4, 8],
                                   'right_b1': [4, 8], 'right_w2': [4, 8]}},
        ]}
        with self.assertRaises(ValueError):
            ParamLayout.from_dict(data)

    def test_empty_interval_is_a_defined_owner_of_zero_arrays(self):
        layout = layout_world4(8)
        state = State.fresh(4, 3, 8, 2)
        shards = split_state(state, layout)
        self.assertEqual(shards[3].params['left_w1'].size, 0)
        self.assertEqual(shards[1].params['right_w2'].size, 0)
        # Zero-length intervals still have a determinate, layout-checked shape.
        self.assertEqual(shards[3].params['left_b1'].shape, (0,))
        self.assertEqual(shards[3].params['left_w2'].shape, (0, 2))


class SplitReassemble(unittest.TestCase):
    def test_round_trip_is_identical_and_ownership_unique(self):
        state = State.fresh(6, 5, 16, 4, seed=3)
        layout = layout_world4(16)
        shards = split_state(state, layout, scalar_rank=3)
        report = audit_unique_ownership(shards, layout, state.params)
        self.assertEqual(report['scalar_owner'], 3)
        for name in PARAM_NAMES:
            owners = report['names'][name]['owners']
            self.assertEqual(len(owners), len(set(owners)))
            self.assertEqual(sum(report['names'][name]['elements_owned'].values()),
                             state.params[name].size)
        rebuilt = reassemble(shards, layout, 3)
        self.assertEqual(rebuilt.fingerprint(), state.fingerprint())

    def test_resident_bytes_match_layout_budget_plus_scalars(self):
        state = State.fresh(6, 5, 16, 4, seed=3)
        layout = layout_world4(16)
        shards = split_state(state, layout, scalar_rank=0)
        for rank, shard in enumerate(shards):
            array_bytes = 8 * sum(shard.params[k].size
                                  + shard.m[k].size + shard.v[k].size
                                  for k in PARAM_NAMES)
            scalar_bytes = 8 * (3 if rank == 0 else 1)
            self.assertEqual(shard.resident_total_bytes(), array_bytes + scalar_bytes)
            self.assertLessEqual(shard.resident_param_bytes(),
                                 layout.resident_array_bytes(rank, state.params) + 1)

    def test_shard_commit_matches_full_commit_elementwise(self):
        state = State.fresh(6, 5, 16, 4, seed=9)
        layout = layout_world4(16)
        data = synthetic(13, 6, 5, seed=2)
        full, report = reference(state, data)
        shards = split_state(state, layout, scalar_rank=2)
        new_shards = []
        for shard in shards:
            grad = {}
            for name in PARAM_NAMES:
                iv = layout.slice_bounds(name, shard.rank)
                grad[name] = slice_array(report['gradients'][name], name, iv)
            new_shards.append(shard_commit(shard, grad, report['scale_gradient']))
        # The single temperature value is broadcast at commit to every rank.
        new_scale = new_shards[2].log_scale
        for shard in new_shards:
            shard.log_scale = new_scale
        assembled = reassemble(new_shards, layout, 2)
        for name in PARAM_NAMES:
            np.testing.assert_allclose(assembled.params[name], full.params[name], atol=0.0)
            np.testing.assert_allclose(assembled.m[name], full.m[name], atol=0.0)
            np.testing.assert_allclose(assembled.v[name], full.v[name], atol=0.0)
        self.assertEqual(assembled.log_scale, full.log_scale)


class PartitionedEndToEnd(unittest.TestCase):
    def test_interleaved_plans_three_ways_two_steps(self):
        dl, dr, hidden, emb = 12, 9, 16, 5
        state = State.fresh(dl, dr, hidden, emb, seed=41)
        data = synthetic(23, dl, dr, seed=42)
        layout = layout_world4(hidden)
        plans = [[0, 7, 9, 7], [23, 0, 0, 0], [5, 0, 11, 7]]
        current = state
        with PartitionedTrainer(4) as trainer:
            for counts in plans:
                got, report = trainer.step(current, data, layout, counts=counts, scalar_rank=1)
                expected, ref_report = reference(current, data)
                self.assertEqual(got.step, expected.step)
                self.assertLessEqual(report['param_max_abs_error'], 1e-11)
                self.assertLessEqual(report['m_max_abs_error'], 1e-11)
                self.assertLessEqual(report['v_max_abs_error'], 1e-11)
                self.assertLessEqual(report['gradient_max_abs_error'], 1e-11)
                # Reassembly of the actual shards is internally bit-stable;
                # comparison with the reference follows the public tolerance.
                self.assertEqual(got.fingerprint(), report['reassembled_fingerprint'])
                for name in PARAM_NAMES:
                    np.testing.assert_allclose(got.params[name], expected.params[name],
                                               atol=1e-11, rtol=0)
                for entry in report['per_rank']:
                    self.assertEqual(entry['resident_bytes_reported'],
                                     entry['layout_total_budget_bytes'])
                    self.assertEqual(entry['prepared_fingerprint'],
                                     entry['exported_fingerprint'])
                current = got

    def test_invalid_layout_and_counts_rejected(self):
        state = State.fresh(6, 5, 16, 4)
        data = synthetic(10, 6, 5)
        layout = layout_world4(16)
        with PartitionedTrainer(4) as trainer:
            with self.assertRaises(ValueError):
                trainer.step(state, data, layout, counts=[5, 5, 0])
            other = layout_world4(16, right_cuts=[(0, 4), (4, 8), (8, 12), (12, 16)],
                                  left_cuts=[(0, 4), (4, 8), (8, 12), (12, 16)])
            # Rebuilding with a different world size must be refused.
            small = ParamLayout.from_dict({'world': 2, 'partitions': [
                {'rank': 0, 'shards': {k: [0, 8] for k in
                 ['left_w1', 'left_b1', 'left_w2', 'right_w1', 'right_b1', 'right_w2']}},
                {'rank': 1, 'shards': {k: [8, 16] for k in
                 ['left_w1', 'left_b1', 'left_w2', 'right_w1', 'right_b1', 'right_w2']}},
            ]})
            with self.assertRaises(ValueError):
                trainer.step(state, data, small)
            self.assertTrue(other is not None)

    def test_empty_batch_is_a_no_step(self):
        state = State.fresh(6, 5, 16, 4, seed=1)
        layout = layout_world4(16)
        with PartitionedTrainer(4) as trainer:
            got, report = trainer.step(state, [], layout, counts=[0, 0, 0, 0])
        self.assertEqual(got.fingerprint(), state.fingerprint())
        self.assertTrue(report['skipped'])
        self.assertEqual(got.step, 0)

    def test_worker_failure_publishes_no_new_step(self):
        state = State.fresh(6, 5, 16, 4, seed=5)
        before = state.fingerprint()
        data = synthetic(11, 6, 5)
        layout = layout_world4(16)
        with PartitionedTrainer(4) as trainer:
            with self.assertRaises(RuntimeError):
                trainer.step(state, data, layout, counts=[3, 2, 6, 0], crash_rank=2)
            self.assertEqual(state.fingerprint(), before)
            got, _ = trainer.step(state, data, layout, counts=[3, 2, 6, 0])
            expected, _ = reference(state, data)
            for name in PARAM_NAMES:
                np.testing.assert_allclose(got.params[name], expected.params[name],
                                           atol=1e-11, rtol=0)

    def test_zero_sample_owner_is_still_necessary(self):
        # Ranks 1-3 hold zero samples but still own parameter intervals;
        # crashing one of them must abort the whole step.
        state = State.fresh(6, 5, 16, 4, seed=8)
        before = state.fingerprint()
        data = synthetic(11, 6, 5)
        layout = layout_world4(16)
        with PartitionedTrainer(4) as trainer:
            with self.assertRaises(RuntimeError):
                trainer.step(state, data, layout, counts=[11, 0, 0, 0], crash_rank=3)
            self.assertEqual(state.fingerprint(), before)
            # Group was recycled; a retry on a fresh group still converges.
            got, report = trainer.step(state, data, layout, counts=[11, 0, 0, 0])
            self.assertLessEqual(report['param_max_abs_error'], 1e-11)

    def test_partitioned_checkpoint_round_trip_and_continue(self):
        state = State.fresh(6, 5, 16, 4, seed=6)
        data = synthetic(17, 6, 5)
        layout = layout_world4(16)
        with PartitionedTrainer(4) as trainer:
            stepped, report = trainer.step(state, data, layout, counts=[4, 4, 5, 4], scalar_rank=2)
        shards = split_state(stepped, layout, 2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'partitioned.json')
            fp = save_partitioned(path, shards, layout, 2)
            assembled, loaded_shards, loaded_layout, scalar_rank, audit = load_partitioned(path)
            self.assertEqual(fp, stepped.fingerprint())
            self.assertEqual(assembled.fingerprint(), stepped.fingerprint())
            self.assertEqual(scalar_rank, 2)
            self.assertEqual(audit['scalar_owner'], 2)
            # Continue with a different occurrence plan; topology still valid.
            with PartitionedTrainer(4) as trainer:
                got, _ = trainer.step(assembled, data, loaded_layout,
                                      counts=[0, 17, 0, 0], scalar_rank=scalar_rank)
            expected, _ = reference(stepped, data)
            for name in PARAM_NAMES:
                np.testing.assert_allclose(got.params[name], expected.params[name],
                                           atol=1e-11, rtol=0)
            self.assertAlmostEqual(got.log_scale, expected.log_scale, places=12)

    def test_partitioned_checkpoint_tampering_rejected(self):
        state = State.fresh(6, 5, 16, 4, seed=6)
        data = synthetic(9, 6, 5)
        layout = layout_world4(16)
        with PartitionedTrainer(4) as trainer:
            stepped, _ = trainer.step(state, data, layout, counts=[3, 2, 2, 2])
        shards = split_state(stepped, layout, 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'p.json')
            save_partitioned(path, shards, layout, 0)
            text = Path(path).read_text().replace('adam-partitioned-v1', 'adam-broken-v0', 1)
            Path(path).write_text(text)
            with self.assertRaises(ValueError):
                load_partitioned(path)

    def test_audit_rejects_array_that_overflows_its_interval(self):
        state = State.fresh(6, 5, 16, 4, seed=2)
        layout = layout_world4(16)
        shards = split_state(state, layout)
        # Forge a wider array than the rank's assigned interval.
        victim = shards[0]
        name = 'left_w1'
        iv = layout.slice_bounds(name, 0)
        forged = np.zeros((6, iv.length + 3))
        victim.params[name] = forged
        with self.assertRaises(ValueError):
            audit_unique_ownership(shards, layout, state.params)


if __name__ == '__main__':
    unittest.main()
