"""Per-rank sharded parameter/optimizer state and its assembly rules.

A ShardState never contains a full-tower parameter: every array is the
interval owned by its rank (or a zero-length array for an empty interval).
The two Adam moment generations follow the identical ownership as params.
log_scale is a *value* every rank needs for the shared objective; only the
scalar owner additionally holds scale_m / scale_v and performs the single
temperature update.
"""
from dataclasses import dataclass
import numpy as np
from .state import State
from .partition import (PARAM_NAMES, axis_of, slice_array, concat_arrays)


@dataclass
class ShardState:
    rank: int
    params: dict
    m: dict
    v: dict
    step: int
    log_scale: float
    scalar_owner: bool
    scale_m: float
    scale_v: float
    lr: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8

    def owned_names(self):
        return tuple(k for k in PARAM_NAMES if self.params[k].size > 0)

    def resident_param_bytes(self, bytes_per_element=8):
        return bytes_per_element * sum(a.size for a in self.params.values())

    def resident_total_bytes(self, bytes_per_element=8):
        """Params plus both Adam moment generations, plus public scalars."""
        arrays = (self.resident_param_bytes()
                  + bytes_per_element * sum(a.size for a in self.m.values())
                  + bytes_per_element * sum(a.size for a in self.v.values()))
        # Public scalar state actually held by this node.
        scalars = 8 * (1 + (2 if self.scalar_owner else 0))
        return arrays + scalars

    def scalar_payload(self):
        return {'log_scale': float(self.log_scale),
                'scale_m': float(self.scale_m) if self.scalar_owner else None,
                'scale_v': float(self.scale_v) if self.scalar_owner else None}


def split_state(state, layout, scalar_rank=0):
    if not 0 <= scalar_rank < layout.world:
        raise ValueError('scalar rank outside world')
    layout.validate_against_params(state.params)
    shards = []
    for rank in range(layout.world):
        p, m, v = {}, {}, {}
        for name in PARAM_NAMES:
            iv = layout.slice_bounds(name, rank)
            p[name] = slice_array(state.params[name], name, iv)
            m[name] = slice_array(state.m[name], name, iv)
            v[name] = slice_array(state.v[name], name, iv)
        shards.append(ShardState(
            rank, p, m, v, state.step, float(state.log_scale),
            rank == scalar_rank,
            state.scale_m if rank == scalar_rank else 0.0,
            state.scale_v if rank == scalar_rank else 0.0,
            state.lr, state.beta1, state.beta2, state.epsilon))
    return shards


def reassemble(shards, layout, scalar_rank=0):
    """Rebuild a complete State from rank shards; fail on any ownership gap."""
    if len(shards) != layout.world:
        raise ValueError('one shard per rank required')
    shards = sorted(shards, key=lambda s: s.rank)
    if [s.rank for s in shards] != list(range(layout.world)):
        raise ValueError('rank identity mismatch')
    params, m, v = {}, {}, {}
    for name in PARAM_NAMES:
        pieces_p, pieces_m, pieces_v = [], [], []
        for rank in range(layout.world):
            iv = layout.slice_bounds(name, rank)
            for bucket, pieces in ((shards[rank].params, pieces_p),
                                   (shards[rank].m, pieces_m),
                                   (shards[rank].v, pieces_v)):
                arr = bucket[name]
                expected = list(arr.shape)
                expected[axis_of(name)] = iv.length
                if list(arr.shape) != expected:
                    raise ValueError('shard shape mismatch for %s rank %d' % (name, rank))
            pieces_p.append(shards[rank].params[name])
            pieces_m.append(shards[rank].m[name])
            pieces_v.append(shards[rank].v[name])
        params[name] = concat_arrays(pieces_p, name)
        m[name] = concat_arrays(pieces_m, name)
        v[name] = concat_arrays(pieces_v, name)
    owner = shards[scalar_rank]
    if not owner.scalar_owner:
        raise ValueError('designated scalar rank does not own scalar state')
    scales = {s.log_scale for s in shards}
    if len(scales) != 1:
        raise ValueError('divergent log_scale across ranks')
    steps = {s.step for s in shards}
    if len(steps) != 1:
        raise ValueError('divergent step across ranks')
    return State(params, m, v, owner.step, float(owner.log_scale),
                 float(owner.scale_m), float(owner.scale_v),
                 owner.lr, owner.beta1, owner.beta2, owner.epsilon)


def audit_unique_ownership(shards, layout, full_params):
    """Verify every parameter/moment position has exactly one current owner.

    Returns a structured report; raises on any overlap, gap, or full replica.
    """
    report = {'world': layout.world, 'names': {}, 'scalar_owner': None}
    shards = sorted(shards, key=lambda s: s.rank)
    for name in PARAM_NAMES:
        full = full_params[name]
        ax = axis_of(name)
        nonempty_owners = []
        zero_holders = []
        for rank in range(layout.world):
            iv = layout.slice_bounds(name, rank)
            for bucket in ('params', 'm', 'v'):
                arr = getattr(shards[rank], bucket)[name]
                if arr.shape[ax] != iv.length:
                    raise ValueError('%s/%s rank %d length disagrees with layout'
                                     % (name, bucket, rank))
                if arr.size == 0 and iv.length != 0:
                    raise ValueError('owner of %s rank %d holds empty array' % (name, rank))
            if iv.length > 0:
                nonempty_owners.append(rank)
                # The held span must equal the assigned interval; it can only
                # reach the full axis when the layout assigns the whole axis
                # to this single rank.
                if arr_span(shards[rank].params[name], ax) != iv.length:
                    raise ValueError('rank %d array span disagrees with owned interval for %s'
                                     % (rank, name))
            else:
                zero_holders.append(rank)
        # Reconstruct coverage from intervals; disjointness/coverage already
        # enforced by layout validation, assert it here explicitly.
        covered = sum(layout.slice_bounds(name, r).length for r in nonempty_owners)
        if covered != full.shape[ax] or len(set(nonempty_owners)) != len(nonempty_owners):
            raise ValueError('ownership of %s is not an exact partition' % name)
        report['names'][name] = {'owners': tuple(nonempty_owners),
                                 'empty_ranks': tuple(zero_holders),
                                 'elements_owned': {r: shards[r].params[name].size
                                                    for r in nonempty_owners}}
    scalar_owners = [s.rank for s in shards if s.scalar_owner]
    if len(scalar_owners) != 1:
        raise ValueError('exactly one scalar owner required')
    report['scalar_owner'] = scalar_owners[0]
    return report


def arr_span(arr, axis):
    return arr.shape[axis]


def shard_commit(shard, gradients, scale_gradient):
    """Adam update on owned slices only; mirror state.commit bit-for-bit.

    gradients contains an entry for every PARAM_NAME, empty arrays where the
    rank owns no positions. scale_gradient is used solely by the scalar owner.
    """
    if set(gradients) != set(PARAM_NAMES):
        raise ValueError('incomplete shard gradient set')
    step = shard.step + 1
    p, m, v = {}, {}, {}
    for name in PARAM_NAMES:
        g = gradients[name]
        if g.shape != shard.params[name].shape or not np.isfinite(g).all():
            raise ValueError('bad shard gradient for %s' % name)
        m[name] = shard.beta1 * shard.m[name] + (1 - shard.beta1) * g
        v[name] = shard.beta2 * shard.v[name] + (1 - shard.beta2) * g * g
        p[name] = (shard.params[name]
                   - shard.lr * (m[name] / (1 - shard.beta1 ** step))
                   / (np.sqrt(v[name] / (1 - shard.beta2 ** step)) + shard.epsilon))
        if not (np.isfinite(p[name]).all() and np.isfinite(m[name]).all()
                and np.isfinite(v[name]).all()):
            raise ValueError('nonfinite shard candidate for %s' % name)
    log_scale, scale_m, scale_v = shard.log_scale, shard.scale_m, shard.scale_v
    if shard.scalar_owner:
        if not np.isfinite(scale_gradient):
            raise ValueError('scalar owner requires finite scale gradient')
        sm = shard.beta1 * shard.scale_m + (1 - shard.beta1) * scale_gradient
        sv = shard.beta2 * shard.scale_v + (1 - shard.beta2) * scale_gradient ** 2
        log_scale = (shard.log_scale
                     - shard.lr * (sm / (1 - shard.beta1 ** step))
                     / (np.sqrt(sv / (1 - shard.beta2 ** step)) + shard.epsilon))
        if not -12 <= log_scale <= 12:
            raise ValueError('temperature candidate outside supported range')
        scale_m, scale_v = sm, sv
    return ShardState(shard.rank, p, m, v, step, float(log_scale),
                      shard.scalar_owner, float(scale_m), float(scale_v),
                      shard.lr, shard.beta1, shard.beta2, shard.epsilon)
