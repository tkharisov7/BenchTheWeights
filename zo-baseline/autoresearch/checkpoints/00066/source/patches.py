"""A patch describes changes to indexed rows of one or more received tensors."""
from dataclasses import dataclass
from collections import defaultdict
import numpy as np


@dataclass(frozen=True)
class Rows:
    name: str
    dst: tuple
    src: tuple
    signs: tuple
    axis: int = 0

    def apply(self, original, result):
        original = np.moveaxis(original,self.axis,0)
        result = np.moveaxis(result,self.axis,0)
        i, j = list(self.dst), list(self.src)
        multiplier = np.asarray(self.signs, dtype=original.dtype).reshape((-1,) + (1,) * (original.ndim-1))
        result[i] = original[j] * multiplier


@dataclass(frozen=True)
class Candidate:
    label: str
    parts: tuple
    priority: float
    structural: bool = False


def remap(name, indices, mapping, signs, axis=0):
    mask = (np.asarray(indices) != np.asarray(mapping)) | (np.asarray(signs) != 1)
    rows = np.asarray(indices, dtype=int)[mask]
    if not len(rows):
        return None
    order = np.argsort(rows)
    return Rows(name, tuple(map(int, rows[order])), tuple(map(int, np.asarray(mapping)[mask][order])),
                tuple(map(int, np.asarray(signs)[mask][order])), axis)


def combine(candidates):
    """Compose compatible sparse row edits. Reject conflicting writes."""
    mapping = defaultdict(dict)
    axes = {}
    for candidate in candidates:
        for part in candidate.parts:
            if axes.setdefault(part.name,part.axis) != part.axis:
                return None  # Axis edits on a shared tensor can be order dependent.
            rows = mapping[part.name]
            for i, j, sign in zip(part.dst, part.src, part.signs):
                if i in rows and rows[i] != (j, sign):
                    return None
                rows[i] = (j, sign)
    pieces = []
    for name, rows in sorted(mapping.items()):
        keys = tuple(sorted(rows))
        if len(set(rows[i][0] for i in keys)) != len(keys):
            return None
        pieces.append(Rows(name, keys, tuple(rows[i][0] for i in keys), tuple(rows[i][1] for i in keys), axes[name]))
    return tuple(pieces)


class Patches:
    def __init__(self, api, limit):
        self.api, self.limit = api, limit
        self.originals, self.counts, self.active = {}, {}, {}

    def original(self, name):
        if name not in self.originals:
            self.originals[name] = np.asarray(self.api.original(name))
        return self.originals[name]

    def count(self, part):
        if part not in self.counts:
            w = np.moveaxis(self.original(part.name),part.axis,0)
            d, s = list(part.dst), list(part.src)
            sign = np.asarray(part.signs, dtype=w.dtype).reshape((-1,) + (1,) * (w.ndim-1))
            self.counts[part] = int(np.count_nonzero(w[d] != sign*w[s]))
        return self.counts[part]

    def fits(self, parts):
        return parts is not None and sum(self.count(p) for p in parts) <= self.limit

    def install(self, parts):
        if not self.fits(parts):
            raise ValueError("Rejected a candidate exceeding the changed-element budget")
        target = {p.name: p for p in parts}
        # A decrease or a removal goes first so every intermediate save fits too.
        changed = [n for n in self.active.keys() | target.keys() if self.active.get(n) != target.get(n)]
        def change(n):
            old, new = self.active.get(n), target.get(n)
            return (self.count(new) if new else 0) - (self.count(old) if old else 0)
        for name in sorted(changed, key=lambda n: (change(n), n)):
            part = target.get(name)
            if part is None:
                self.api.drop(name)
                self.active.pop(name, None)
            else:
                initial = self.original(name)
                updated = initial.copy()
                part.apply(initial, updated)
                self.api.save(name, updated)
                self.active[name] = part
