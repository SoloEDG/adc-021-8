"""Reassemblable full-step checkpoints for partitioned training.

The on-disk document keeps the per-rank shards exactly as owned, together with
the partition layout and scalar ownership. Loading reconstructs a complete
State through sharded_state.reassemble, so a checkpoint survives a different
process count as long as the embedded layout is internally valid. The write is
atomic and integrity protected like the legacy checkpoint.
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np

from .state import State
from .partition import ParamLayout, PARAM_NAMES
from .sharded_state import ShardState, reassemble, audit_unique_ownership


def _arrays_to_lists(shard):
    return {'rank': shard.rank,
            'params': {k: shard.params[k].tolist() for k in PARAM_NAMES},
            'm': {k: shard.m[k].tolist() for k in PARAM_NAMES},
            'v': {k: shard.v[k].tolist() for k in PARAM_NAMES},
            'step': shard.step,
            'log_scale': shard.log_scale,
            'scalar_owner': shard.scalar_owner,
            'scale_m': shard.scale_m,
            'scale_v': shard.scale_v,
            'lr': shard.lr, 'beta1': shard.beta1,
            'beta2': shard.beta2, 'epsilon': shard.epsilon}


def _lists_to_shards(blob):
    out = []
    for entry in blob:
        params = {k: np.asarray(entry['params'][k], dtype=np.float64) for k in PARAM_NAMES}
        m = {k: np.asarray(entry['m'][k], dtype=np.float64) for k in PARAM_NAMES}
        v = {k: np.asarray(entry['v'][k], dtype=np.float64) for k in PARAM_NAMES}
        out.append(ShardState(entry['rank'], params, m, v, entry['step'],
                              float(entry['log_scale']), bool(entry['scalar_owner']),
                              float(entry['scale_m']), float(entry['scale_v']),
                              entry['lr'], entry['beta1'], entry['beta2'], entry['epsilon']))
    return out


def save_partitioned(path, shards, layout, scalar_rank, audit=None):
    path = Path(path)
    layout = layout if isinstance(layout, ParamLayout) else ParamLayout.from_dict(layout)
    shards = sorted(shards, key=lambda s: s.rank)
    if [s.rank for s in shards] != list(range(layout.world)):
        raise ValueError('one shard per rank required')
    # Reassemble first: this rejects any ownership gap before touching disk.
    assembled = reassemble(shards, layout, scalar_rank)
    if audit is None:
        audit = audit_unique_ownership(shards, layout, assembled.params)
    data = {'format': 'adam-partitioned-v1',
            'world': layout.world,
            'scalar_rank': scalar_rank,
            'layout': layout.to_dict(),
            'ownership_audit': _jsonable_audit(audit),
            'step': assembled.step,
            'shards': [_arrays_to_lists(s) for s in shards],
            'assembled_fingerprint': assembled.fingerprint()}
    body = json.dumps(data, sort_keys=True, allow_nan=False)
    envelope = {'format': 'adam-partitioned-v1',
                'sha256': hashlib.sha256(body.encode()).hexdigest(),
                'document': data}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(envelope, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return assembled.fingerprint()


def load_partitioned(path):
    """Return (assembled State, shards, layout, scalar_rank)."""
    x = json.loads(Path(path).read_text())
    document = x['document']
    body = json.dumps(document, sort_keys=True, allow_nan=False)
    if x.get('format') != 'adam-partitioned-v1' \
            or x.get('sha256') != hashlib.sha256(body.encode()).hexdigest():
        raise ValueError('partitioned checkpoint integrity')
    layout = ParamLayout.from_dict(document['layout'])
    scalar_rank = int(document['scalar_rank'])
    shards = _lists_to_shards(document['shards'])
    assembled = reassemble(shards, layout, scalar_rank)
    if assembled.step != document['step']:
        raise ValueError('checkpoint step inconsistency')
    for s in shards:
        for name in PARAM_NAMES:
            for bucket in (s.params, s.m, s.v):
                if not np.isfinite(bucket[name]).all():
                    raise ValueError('nonfinite checkpoint values')
        if np.any([(s.v[name] < 0).any() for name in PARAM_NAMES]):
            raise ValueError('negative second moment in checkpoint')
    audit = audit_unique_ownership(shards, layout, assembled.params)
    if assembled.fingerprint() != document['assembled_fingerprint']:
        raise ValueError('reassembly fingerprint mismatch')
    return assembled, shards, layout, scalar_rank, audit


def _jsonable_audit(audit):
    out = {'world': audit['world'], 'scalar_owner': audit['scalar_owner'], 'names': {}}
    for name, info in audit['names'].items():
        out['names'][name] = {'owners': list(info['owners']),
                              'empty_ranks': list(info['empty_ranks']),
                              'elements_owned': {str(r): n
                                                 for r, n in info['elements_owned'].items()}}
    return out
