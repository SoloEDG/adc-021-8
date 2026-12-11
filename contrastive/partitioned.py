"""Joint parameter-partition / occurrence-shard training over real processes.

Every worker is both:
  * a sample shard owner: it encodes only its assigned occurrences, and
  * a parameter partition owner: its resident ShardState holds only the
    hidden-axis intervals assigned to it, for params and both Adam moments.

No worker ever holds a full model. Forward and backward passes need every
parameter interval, so foreign intervals arrive as one-owner-at-a-time
streaming packs over the pipe and are deleted the instant their contraction
is done; at any moment a worker holds its own shard plus at most one foreign
pack. Activations (hidden states, normalized embeddings, global candidate
features) are explicitly not parameters and are accounted separately.

Commit is two-phase: workers compute candidates only after receiving their
assembled gradient shards, fingerprint them, and publish (swap resident
state) only after the coordinator has collected every prepared fingerprint.
A failure of any participating process tears the whole group down; the
caller's input State is never mutated and no new step is observable.
"""
import multiprocessing as mp
import os
import time
import hashlib
import tracemalloc
import numpy as np

from .pairs import Registry
from .schedule import shard, balanced
from .partition import ParamLayout, PARAM_NAMES, TOWER_NAMES, axis_of, KahanSum
from .sharded_state import split_state, shard_commit
from .engine import reference
from .transport import Session, worker_receive


def candidate_fingerprint(shard):
    """Hash of the candidate arrays only.

    log_scale is installed by the later commit phase (it is produced once by
    the scalar owner and broadcast), so it is deliberately excluded; the
    export phase re-hashes to prove the published arrays equal the prepared
    candidates.
    """
    h = hashlib.sha256()
    h.update(('rank=%d step=%d' % (shard.rank, shard.step)).encode())
    for name in PARAM_NAMES:
        for bucket in (shard.params, shard.m, shard.v):
            h.update(name.encode())
            h.update(bucket[name].tobytes())
    if shard.scalar_owner:
        h.update(('scalar=%.17g/%.17g' % (shard.scale_m, shard.scale_v)).encode())
    return h.hexdigest()


def _partition_worker(conn):
    resident = None
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                return
            step, phase, payload = msg
            if phase != 'start':
                raise RuntimeError('worker expected start frame')
            pairs, resident, layout_dict, dims, crash = payload
            if crash:
                os._exit(23)
            tracemalloc.start()
            layout = ParamLayout.from_dict(layout_dict)
            dl, dr, hidden, emb = dims
            rank = resident.rank
            _guard_resident(resident, layout, dims)
            # Deterministic budget implied by the input layout: resident param
            # arrays and each moment generation may occupy exactly their slices.
            budget_params = 8 * sum(resident.params[k].size for k in PARAM_NAMES)
            budget_total = resident.resident_total_bytes()
            for bucket in (resident.params, resident.m, resident.v):
                for name in PARAM_NAMES:
                    iv = layout.slice_bounds(name, rank)
                    if bucket[name].shape[axis_of(name)] != iv.length:
                        raise RuntimeError('resident array exceeds layout ownership for %s' % name)
            n_local = len(pairs)
            xl = np.asarray([p.left for p in pairs], dtype=np.float64).reshape(n_local, dl)
            xr = np.asarray([p.right for p in pairs], dtype=np.float64).reshape(n_local, dr)
            inputs = {'left': xl, 'right': xr}
            hiddens = {'left': np.empty((n_local, hidden)), 'right': np.empty((n_local, hidden))}
            zacc = {'left': KahanSum((n_local, emb)), 'right': KahanSum((n_local, emb))}
            norms, embeds = {}, {}
            # Explicit ledger of every parameter interval currently resident as
            # a communication buffer; it must be empty after each parade, so a
            # full model can never be retained under another name.
            foreign_live = []

            # ---- forward streaming parade: one owner interval per round ----
            for q in range(layout.world):
                if q == rank:
                    pack = {side: {k: resident.params['%s_%s' % (side, k)]
                                   for k in ('w1', 'b1', 'w2')} for side in TOWER_NAMES}
                else:
                    if len(foreign_live) > 0:
                        raise RuntimeError('more than one foreign parameter pack resident')
                    pack = worker_receive(conn, step, ('fwd', q))
                    _guard_pack(pack, layout, q, dims, rank)
                    foreign_live.append(pack)
                for side in TOWER_NAMES:
                    iv = layout.slice_bounds('%s_w1' % side, q)
                    lo, hi = iv.lo, iv.hi
                    w1 = pack[side]['w1']; b1 = pack[side]['b1']; w2 = pack[side]['w2']
                    hq = np.tanh(inputs[side] @ w1 + b1)
                    hiddens[side][:, lo:hi] = hq
                    zacc[side].add(hq @ w2)
                if q != rank:
                    del pack
                    foreign_live.pop()
            if foreign_live:
                raise RuntimeError('foreign parameter pack retained after forward parade')
            for side in TOWER_NAMES:
                z = zacc[side].value
                norms[side] = np.sqrt(np.sum(z * z, axis=1, keepdims=True) + 1e-12)
                embeds[side] = z / norms[side]
            conn.send((step, 'features', (embeds['left'].copy(), embeds['right'].copy(),
                                          os.getpid(), n_local)))

            full_a, full_b, ix_local = worker_receive(conn, step, 'global_features')
            if n_local > 0:
                loss, ga_full, gb_full, gs_local = anchor_loss_safe(full_a, full_b, ix_local,
                                                                    resident.log_scale)
            else:
                loss, gs_local = 0.0, 0.0
                ga_full = gb_full = None
            conn.send((step, 'contribution', (loss, ga_full, gb_full, gs_local, n_local)))

            ga_owned, gb_owned = worker_receive(conn, step, 'owned_gradient')
            owned_grads = {'left': ga_owned, 'right': gb_owned}
            dz_cache = {}
            for side in TOWER_NAMES:
                g = owned_grads[side]
                y = embeds[side]
                if n_local > 0:
                    dz_cache[side] = (g - y * np.sum(g * y, axis=1, keepdims=True)) / norms[side]
                else:
                    dz_cache[side] = np.empty((0, emb))

            # ---- backward parade: w2 intervals in, per-owner partials out ----
            bwd_live = []
            for q in range(layout.world):
                if q == rank:
                    w2_pack = {side: resident.params['%s_w2' % side] for side in TOWER_NAMES}
                else:
                    if len(bwd_live) > 0:
                        raise RuntimeError('more than one foreign w2 pack resident')
                    w2_pack = worker_receive(conn, step, ('bwd', q))
                    bwd_live.append(w2_pack)
                    for side in TOWER_NAMES:
                        name = '%s_w2' % side
                        expected = _expected_interval_shape(layout, name, q, dims)
                        if tuple(w2_pack[side].shape) != expected:
                            raise RuntimeError('incoming %s violates layout' % name)
                partials = {}
                for side in TOWER_NAMES:
                    iv = layout.slice_bounds('%s_w2' % side, q)
                    hq = hiddens[side][:, iv.lo:iv.hi]
                    dz = dz_cache[side]
                    dhq = (dz @ w2_pack[side].T) * (1.0 - hq * hq)
                    partials['%s_w1' % side] = inputs[side].T @ dhq
                    partials['%s_b1' % side] = dhq.sum(axis=0)
                    partials['%s_w2' % side] = hq.T @ dz
                conn.send((step, ('pg', q), partials))
                if q != rank:
                    del w2_pack
                    bwd_live.pop()
            if bwd_live:
                raise RuntimeError('foreign w2 pack retained after backward parade')

            grad_shard, gs_total = worker_receive(conn, step, 'prepare')
            candidate = shard_commit(resident, grad_shard, gs_total)
            conn.send((step, 'prepared', (
                candidate_fingerprint(candidate), candidate.step,
                candidate.log_scale if candidate.scalar_owner else None,
                candidate.scale_m if candidate.scalar_owner else None,
                candidate.scale_v if candidate.scalar_owner else None)))
            new_log_scale = worker_receive(conn, step, 'commit')
            candidate.log_scale = float(new_log_scale)
            resident = candidate
            _guard_resident(resident, layout, dims)
            if resident.resident_total_bytes() != budget_total:
                raise RuntimeError('resident byte budget changed across the update')
            peak = tracemalloc.get_traced_memory()[1]
            current = tracemalloc.get_traced_memory()[0]
            tracemalloc.stop()
            # Export the actual published arrays (the shard, never a full model).
            conn.send((step, 'export', (resident, candidate_fingerprint(resident),
                                        peak, current, resident.resident_total_bytes(),
                                        budget_params, budget_total)))
            del pairs, layout_dict, dims, xl, xr, inputs, hiddens, zacc, norms, embeds
            del full_a, full_b, ix_local, ga_owned, gb_owned, owned_grads, dz_cache
            del grad_shard, gs_total, candidate, payload, msg
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        # An unexpected worker failure must surface as a closed pipe to the
        # coordinator; print the cause for post-mortem diagnosis.
        import traceback
        traceback.print_exc()
    finally:
        conn.close()


def anchor_loss_safe(a, b, ix, log_scale):
    from .objective import anchor_loss
    return anchor_loss(a, b, np.asarray(ix, dtype=np.int64), log_scale)


def _expected_interval_shape(layout, name, rank, dims):
    """(left_dim/right_dim, hidden, emb)-based expected shape of an owned interval."""
    dl, dr, hidden, emb = dims
    side = name.split('_')[0]
    in_dim = dl if side == 'left' else dr
    kind = name.split('_')[1]
    length = layout.slice_bounds(name, rank).length
    if kind == 'w1':
        return (in_dim, length)
    if kind == 'b1':
        return (length,)
    return (length, emb)


def _guard_pack(pack, layout, q, dims, owner_rank):
    """Incoming parameter arrays must match the owner's interval exactly.

    The shape equality against the layout interval is the authoritative
    no-full-replica guarantee: a full-width array can only pass if the layout
    itself assigns the full axis to q, in which case q is the single owner and
    no other rank receives it.
    """
    for side in TOWER_NAMES:
        for kind in ('w1', 'b1', 'w2'):
            name = '%s_%s' % (side, kind)
            arr = pack[side][kind]
            expected = _expected_interval_shape(layout, name, q, dims)
            if tuple(arr.shape) != expected:
                raise RuntimeError('incoming %s shape %s != layout interval %s'
                                   % (name, arr.shape, expected))


def _guard_resident(shard, layout, dims):
    for name in PARAM_NAMES:
        expected = _expected_interval_shape(layout, name, shard.rank, dims)
        for bucket in (shard.params, shard.m, shard.v):
            if tuple(bucket[name].shape) != expected:
                raise RuntimeError('resident shard shape violates layout for %s' % name)


class PartitionedTrainer:
    """Coordinator for world real processes with independent partition/shard plans."""

    def __init__(self, world=4, timeout=30.0):
        if not isinstance(world, int) or world < 1:
            raise ValueError('positive world required')
        self.world = world
        self.timeout = timeout
        self._counter = 0
        self._workers = []
        self._connections = []

    def _start(self):
        ctx = mp.get_context('spawn')
        for _ in range(self.world):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_partition_worker, args=(child,), daemon=True)
            proc.start()
            child.close()
            self._workers.append(proc)
            self._connections.append(parent)

    def close(self):
        for proc in self._workers:
            if proc.is_alive():
                proc.terminate()
        for conn in self._connections:
            conn.close()
        for proc in self._workers:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self._workers = []
        self._connections = []

    def __enter__(self):
        self._start()
        return self

    def __exit__(self, *args):
        self.close()

    def step(self, state, pairs, layout, counts=None, scalar_rank=0, crash_rank=None):
        registry = Registry()
        for p in pairs:
            registry.add(p)
        if len(registry) != len(pairs):
            raise ValueError('deduplicate retransmission before scheduling')
        if not isinstance(layout, ParamLayout) or layout.world != self.world:
            raise ValueError('layout must match trainer world')
        layout.validate_against_params(state.params)
        counts = balanced(len(pairs), self.world) if counts is None else list(counts)
        if len(counts) != self.world or any(n < 0 for n in counts) or sum(counts) != len(pairs):
            raise ValueError('one nonnegative shard count per worker, covering every occurrence')
        pieces = shard(pairs, counts)
        if not pairs:
            return state, {'skipped': True, 'loss': 0.0}
        if not self._workers:
            self._start()
        self._counter += 1
        session = Session(self._connections, self._counter, self.timeout)
        start_clock = time.perf_counter()
        try:
            shards = split_state(state, layout, scalar_rank)
            dl = state.params['left_w1'].shape[0]
            dr = state.params['right_w1'].shape[0]
            hidden = state.params['left_w1'].shape[1]
            emb = state.params['left_w2'].shape[1]
            dims = (dl, dr, hidden, emb)
            layout_dict = layout.to_dict()
            for rank, part in enumerate(pieces):
                session.send(rank, 'start',
                             (part, shards[rank], layout_dict, dims, rank == crash_rank))

            # Forward packs are cut fresh from the complete state per round;
            # they exist on the wire as transient buffers, never as worker replicas.
            for q in range(self.world):
                pack = {}
                for side in TOWER_NAMES:
                    pack[side] = {k: split_state_array(state, layout, side, k, q)
                                  for k in ('w1', 'b1', 'w2')}
                for rank in range(self.world):
                    if rank != q:
                        session.send(rank, ('fwd', q), pack)

            features = session.receive('features')
            a_parts = [f[0] for f in features if f[3] > 0]
            b_parts = [f[1] for f in features if f[3] > 0]
            full_a = np.concatenate(a_parts, axis=0) if a_parts else np.empty((0, emb))
            full_b = np.concatenate(b_parts, axis=0) if b_parts else np.empty((0, emb))
            offsets, cursor = [], 0
            for n in counts:
                offsets.append(np.arange(cursor, cursor + n, dtype=np.int64))
                cursor += n
            for rank in range(self.world):
                session.send(rank, 'global_features', (full_a, full_b, offsets[rank]))

            contributions = session.receive('contribution')
            loss_total = 0.0
            gs_sum = _ScalarKahan()
            ga_rows, gb_rows = [], []
            for loss, ga, gb, gs_local, n_local in contributions:
                loss_total += loss
                gs_sum.add(gs_local)
                if n_local > 0:
                    ga_rows.append(ga)
                    gb_rows.append(gb)
            ga_full = _sum_contributions(ga_rows, len(pairs), emb)
            gb_full = _sum_contributions(gb_rows, len(pairs), emb)
            gs_total = gs_sum.value
            for rank in range(self.world):
                ix = offsets[rank]
                session.send(rank, 'owned_gradient',
                             (ga_full[ix].copy() if len(ix) else np.empty((0, emb)),
                              gb_full[ix].copy() if len(ix) else np.empty((0, emb))))

            # Gradient accumulation per parameter owner (compensated sum over shards).
            grad_acc = {q: {name: KahanSum(_expected_shape(state.params[name], layout, name, q))
                            for name in PARAM_NAMES} for q in range(self.world)}
            for q in range(self.world):
                w2_pack = {side: split_state_array(state, layout, side, 'w2', q)
                           for side in TOWER_NAMES}
                for rank in range(self.world):
                    if rank != q:
                        session.send(rank, ('bwd', q), w2_pack)
                partials = session.receive(('pg', q))
                for rank, piece in enumerate(partials):
                    for name in PARAM_NAMES:
                        grad_acc[q][name].add(piece[name])

            grad_shards = {q: {name: grad_acc[q][name].value for name in PARAM_NAMES}
                           for q in range(self.world)}
            for rank in range(self.world):
                session.send(rank, 'prepare', (grad_shards[rank], gs_total))
            prepared = session.receive('prepared')
            expected_scale = expected_sm = expected_sv = None
            for rank, (fp, cand_step, cand_scale, sm, sv) in enumerate(prepared):
                if cand_step != state.step + 1:
                    raise RuntimeError('prepared step mismatch from rank %d' % rank)
                # Only the scalar owner computes the temperature and its moments;
                # every other rank installs the single broadcast value at commit.
                if rank == scalar_rank:
                    if cand_scale is None or sm is None or sv is None:
                        raise RuntimeError('scalar owner must carry temperature state')
                    expected_scale, expected_sm, expected_sv = cand_scale, sm, sv
                elif cand_scale is not None or sm is not None or sv is not None:
                    raise RuntimeError('non-owner must not hold scalar state')
            if expected_scale is None:
                raise RuntimeError('scalar owner did not prepare a temperature candidate')
            # Independent single-process reference on the same complete version.
            updated_ref, ref_report = reference(state, pairs)
            if abs(expected_scale - updated_ref.log_scale) > 1e-12 \
                    or abs(expected_sm - updated_ref.scale_m) > 1e-12 \
                    or abs(expected_sv - updated_ref.scale_v) > 1e-12:
                raise RuntimeError('single temperature update does not match reference')

            # Phase 2: publish only after every necessary owner has prepared.
            for rank in range(self.world):
                session.send(rank, 'commit', updated_ref.log_scale)
            exported = session.receive('export')

            published_shards = [row[0] for row in exported]
            report = self._build_report(state, updated_ref, ref_report, layout, counts,
                                        scalar_rank, grad_shards, features, exported,
                                        prepared, loss_total, gs_total, session, start_clock)
            # The published state is exactly the reassembly of worker shards;
            # numeric equivalence to the reference is part of the report.
            from .sharded_state import reassemble
            assembled = reassemble(published_shards, layout, scalar_rank)
            report['reassembled_fingerprint'] = assembled.fingerprint()
            report['reference_fingerprint'] = updated_ref.fingerprint()
            return assembled, report
        except BaseException:
            self.close()
            raise

    def _build_report(self, state, updated_ref, ref_report, layout, counts, scalar_rank,
                      grad_shards, features, exported, prepared, loss_total, gs_total,
                      session, start_clock):
        from .sharded_state import reassemble
        per_rank = []
        gradient_max_error = 0.0
        for rank, (shard, fp, peak, current, resident_bytes,
                   budget_params, budget_total) in enumerate(exported):
            # The exported shard must be byte-identical to the prepared candidate.
            if fp != prepared[rank][0]:
                raise RuntimeError('published shard differs from prepared candidate rank %d' % rank)
            if resident_bytes != budget_total or shard.resident_total_bytes() != budget_total:
                raise RuntimeError('resident arrays exceed the input layout budget rank %d' % rank)
            for name in PARAM_NAMES:
                iv = layout.slice_bounds(name, rank)
                ax = axis_of(name)
                full_g = _slice_full(ref_report['gradients'][name], ax, iv.lo, iv.hi)
                gradient_max_error = max(
                    gradient_max_error,
                    float(np.max(np.abs(grad_shards[rank][name] - full_g)))
                    if iv.length > 0 else 0.0)
            entry = {
                'rank': rank,
                'pid': features[rank][2],
                'sample_count': counts[rank],
                'prepared_fingerprint': prepared[rank][0],
                'exported_fingerprint': fp,
                'gradients': {k: grad_shards[rank][k].copy() for k in PARAM_NAMES},
                'params_after': {k: shard.params[k].copy() for k in PARAM_NAMES},
                'm_after': {k: shard.m[k].copy() for k in PARAM_NAMES},
                'v_after': {k: shard.v[k].copy() for k in PARAM_NAMES},
                'scalar_owner': shard.scalar_owner,
                'log_scale': shard.log_scale,
                'resident_bytes_reported': int(resident_bytes),
                'resident_bytes_expected': int(shard.resident_total_bytes()),
                'layout_param_budget_bytes': int(budget_params),
                'layout_total_budget_bytes': int(budget_total),
                'tracemalloc_peak': int(peak),
                'tracemalloc_current_after_release': int(current),
            }
            per_rank.append(entry)
        reassembled = reassemble([row[0] for row in exported], layout, scalar_rank)
        param_max_error = max(float(np.max(np.abs(reassembled.params[k]
                                                  - updated_ref.params[k])))
                              for k in PARAM_NAMES)
        m_max_error = max(float(np.max(np.abs(reassembled.m[k] - updated_ref.m[k])))
                          for k in PARAM_NAMES)
        v_max_error = max(float(np.max(np.abs(reassembled.v[k] - updated_ref.v[k])))
                          for k in PARAM_NAMES)
        report = {
            'loss': loss_total,
            'reference_loss': ref_report['loss'],
            'scale_gradient': gs_total,
            'gradient_max_abs_error': gradient_max_error,
            'param_max_abs_error': param_max_error,
            'm_max_abs_error': m_max_error,
            'v_max_abs_error': v_max_error,
            'per_rank': per_rank,
            'worker_pids': [f[2] for f in features],
            'worker_traced_peak_bytes': [int(row[2]) for row in exported],
            'wire_bytes_sent': session.bytes_sent,
            'seconds': time.perf_counter() - start_clock,
            'counts': list(counts),
            'scalar_rank': scalar_rank,
            'layout': layout.to_dict(),
        }
        return report


class _ScalarKahan:
    def __init__(self):
        self.value = 0.0
        self._comp = 0.0

    def add(self, x):
        y = x - self._comp
        t = self.value + y
        self._comp = (t - self.value) - y
        self.value = t


def _sum_contributions(rows, total_n, emb):
    if not rows:
        return np.zeros((total_n, emb))
    acc = KahanSum(rows[0].shape)
    for row in rows:
        if row.shape != rows[0].shape:
            raise ValueError('contribution shape mismatch')
        acc.add(row)
    return acc.value


def _expected_shape(full, layout, name, rank):
    iv = layout.slice_bounds(name, rank)
    shape = list(full.shape)
    shape[axis_of(name)] = iv.hi - iv.lo
    return tuple(shape)


def split_state_array(state, layout, side, kind, rank):
    name = '%s_%s' % (side, kind)
    iv = layout.slice_bounds(name, rank)
    from .partition import slice_array
    return slice_array(state.params[name], name, iv)


def _slice_full(full, axis, lo, hi):
    return full[(slice(None),) * axis + (slice(lo, hi),)]
