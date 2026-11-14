"""Per-sample training weights from explicit metadata or a shot manifest; never inferred from title lists."""
import json
import math
from pathlib import Path

IDENTITY_FIELDS = ("key", "file", "pair_uid")


def positive(value, where):
    weight = float(value)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"{where}: weight {value!r} is not finite and positive")
    return weight


def explicit(record, where, default=None):
    if record is not None and record.get("weight") is not None:
        return positive(record["weight"], where)
    return default


def manifest_entries(document):
    if isinstance(document, list):
        return document
    for field in ("shots", "labels"):
        if isinstance(document.get(field), list):
            return document[field]
    raise ValueError("manifest has neither a list nor a 'shots'/'labels' list")


class ManifestWeights:
    def __init__(self, entries, source="manifest"):
        self.source = source
        self.records = []
        for entry in entries:
            name = next((entry[f] for f in IDENTITY_FIELDS if entry.get(f)), entry.get("title"))
            self.records.append((entry, explicit(entry, f"{source} {name}", 1.0)))

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls(manifest_entries(json.loads(path.read_text(encoding="utf-8"))), str(path))

    def lookup(self, identities=(), title=None, start=None):
        ids = {str(i) for i in identities if i}
        tiers = [("identity", [w for r, w in self.records if any(str(r.get(f)) in ids for f in IDENTITY_FIELDS
                                                               if r.get(f))])]
        if title is not None and start is not None:
            tiers.append(("title+start", [w for r, w in self.records if r.get("title") == title
                                          and r.get("start") is not None
                                          and abs(float(r["start"]) - float(start)) < 1e-6]))
        if title is not None:
            tiers.append(("title", [w for r, w in self.records if r.get("title") == title]))
        for tier, weights in tiers:
            if weights:
                if len(set(weights)) > 1:
                    raise ValueError(f"{self.source}: ambiguous {tier} match ids={sorted(ids)} title={title!r} "
                                     f"start={start!r} has different weights {sorted(set(weights))}")
                return weights[0]
        return 1.0
