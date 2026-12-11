"""Parameter partitioning layout for the two-tower encoder.

Partition axis is fixed by the public tower definition; only the half-open
[lo, hi) intervals are supplied by the caller.  Intervals of one parameter
name must be pairwise disjoint and cover the full hidden axis exactly once,
so every scalar position (and its two optimizer moments) has exactly one
owner.  Empty intervals are legal: the owning rank then holds zero parameters
for that name.

Axis convention (see towers.py):
    w1: shape (input_dim, hidden)  -> partition axis 1 (output/hidden columns)
    b1: shape (hidden,)            -> partition axis 0
    w2: shape (hidden, embedding)  -> partition axis 0 (hidden input rows)
"""
from dataclasses import dataclass
import json

PARAM_NAMES = ('left_w1', 'left_b1', 'left_w2',
               'right_w1', 'right_b1', 'right_w2')
TOWER_NAMES = ('left', 'right')


def axis_of(name):
    if name.endswith('_w1') or name.endswith('_b1'):
        return 1 if name.endswith('_w1') else 0
    if name.endswith('_w2'):
        return 0
    raise ValueError('unknown parameter name %r' % (name,))


def hidden_axis_length(name, full_shape):
    return full_shape[axis_of(name)]


@dataclass(frozen=True)
class Interval:
    rank: int
    lo: int
    hi: int

    @property
    def length(self):
        return self.hi - self.lo

    def as_tuple(self):
        return (self.rank, self.lo, self.hi)


@dataclass(frozen=True)
class ParamLayout:
    world: int
    # name -> tuple[Interval, ...] in ascending rank order
    intervals: dict

    @classmethod
    def from_dict(cls, data):
        world = int(data['world'])
        if world < 1:
            raise ValueError('world must be positive')
        raw = data['partitions']
        if len(raw) != world:
            raise ValueError('one partition entry per rank required')
        by_name = {name: [None] * world for name in PARAM_NAMES}
        seen_ranks = set()
        for entry in raw:
            rank = int(entry['rank'])
            if not 0 <= rank < world or rank in seen_ranks:
                raise ValueError('invalid or duplicated rank in layout')
            seen_ranks.add(rank)
            shards = entry['shards']
            unknown = set(shards) - set(PARAM_NAMES)
            if unknown:
                raise ValueError('unknown parameter names: %r' % (sorted(unknown),))
            for name, span in shards.items():
                if len(span) != 2:
                    raise ValueError('interval must be [lo, hi)')
                lo, hi = int(span[0]), int(span[1])
                if lo < 0 or hi < lo:
                    raise ValueError('invalid interval bounds')
                if by_name[name][rank] is not None:
                    raise ValueError('duplicate interval for %s rank %d' % (name, rank))
                by_name[name][rank] = Interval(rank, lo, hi)
        if seen_ranks != set(range(world)):
            raise ValueError('every rank must appear once')
        intervals = {}
        for name, slots in by_name.items():
            filled = tuple(slots) if all(s is not None for s in slots) else None
            if filled is None:
                missing = [r for r, s in enumerate(slots) if s is None]
                raise ValueError('rank %s missing interval for %s' % (missing, name))
            intervals[name] = filled
        layout = cls(world, intervals)
        layout._validate_tower_coherence()
        return layout

    def _validate_tower_coherence(self):
        for side in TOWER_NAMES:
            base = [(iv.lo, iv.hi) for iv in self.intervals['%s_w1' % side]]
            for name in ('%s_b1' % side, '%s_w2' % side):
                if [(iv.lo, iv.hi) for iv in self.intervals[name]] != base:
                    raise ValueError('layers of tower %r must share hidden-unit intervals' % side)

    @classmethod
    def from_json_file(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self):
        return {'world': self.world,
                'partitions': [{'rank': r,
                                'shards': {name: [iv.lo, iv.hi]
                                           for name, ivs in self.intervals.items()
                                           for iv in ivs if iv.rank == r}}
                               for r in range(self.world)]}

    def validate_against_params(self, params):
        if set(params) != set(PARAM_NAMES):
            raise ValueError('unexpected parameter set')
        for name, ivs in self.intervals.items():
            full = params[name]
            total = hidden_axis_length(name, full.shape)
            cursor = 0
            for iv in ivs:
                if iv.lo != cursor or iv.hi > total:
                    raise ValueError('intervals for %s must partition [0, %d) without gaps/overlap'
                                     % (name, total))
                cursor = iv.hi
            if cursor != total:
                raise ValueError('intervals for %s do not cover full axis' % name)
        # Hidden-unit coherence: w1 column j, b1[j] and w2 row j are the same
        # hidden unit, so the three layers of a tower must be cut identically.
        # The two towers may use different cuts (and different empty ranks).
        for side in TOWER_NAMES:
            base = self.intervals['%s_w1' % side]
            for name in ('%s_b1' % side, '%s_w2' % side):
                if [(iv.lo, iv.hi) for iv in self.intervals[name]] != \
                        [(iv.lo, iv.hi) for iv in base]:
                    raise ValueError('layers of tower %r must share hidden-unit intervals' % side)

    def intervals_for(self, rank):
        return {name: ivs[rank] for name, ivs in self.intervals.items()}

    def owner_ranks(self, name):
        return tuple(iv.rank for iv in self.intervals[name] if iv.length > 0)

    def ranks_with_any_parameter(self):
        out = set()
        for ivs in self.intervals.values():
            out.update(iv.rank for iv in ivs if iv.length > 0)
        return frozenset(out)

    def slice_bounds(self, name, rank):
        return self.intervals[name][rank]

    def num_elements(self, name, rank, full_params):
        iv = self.intervals[name][rank]
        if iv.length == 0:
            return 0
        shape = list(full_params[name].shape)
        shape[axis_of(name)] = iv.length
        n = 1
        for d in shape:
            n *= d
        return n

    def resident_array_bytes(self, rank, full_params, bytes_per_element=8):
        """Bytes of one generation (params only) held by a rank."""
        return bytes_per_element * sum(self.num_elements(name, rank, full_params)
                                       for name in PARAM_NAMES)


def slice_array(full, name, interval):
    """Return an owned COPY of the parameter interval (never a view)."""
    ax = axis_of(name)
    if interval.length == 0:
        return _empty_like(full, ax)
    return full[(slice(None),) * ax + (slice(interval.lo, interval.hi),)].copy()


def _empty_like(full, ax):
    import numpy as np
    shape = list(full.shape)
    shape[ax] = 0
    return np.empty(shape=tuple(shape), dtype=full.dtype)


def concat_arrays(pieces, name):
    """Inverse of slice_array: pieces ordered by rank, empties skipped."""
    import numpy as np
    nonempty = [a for a in pieces if a.shape[axis_of(name)] > 0]
    if not nonempty:
        raise ValueError('cannot concatenate only empty pieces')
    return np.concatenate(nonempty, axis=axis_of(name))


class KahanSum:
    """Compensated accumulator keeping segment-reduction error near one ULP.

    Used wherever a partitioned contraction sums per-rank partial products
    that the single-process reference computes inside one GEMM.
    """

    def __init__(self, shape):
        import numpy as np
        self.value = np.zeros(shape, dtype=np.float64)
        self.comp = np.zeros(shape, dtype=np.float64)

    def add(self, term):
        import numpy as np
        y = term - self.comp
        t = self.value + y
        self.comp = (t - self.value) - y
        self.value = t
        return self.value
