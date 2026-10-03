"""CacheStore: fingerprint -> result, memory LRU (prompt2.md タスク4).

Disk eviction/spill is explicitly out of scope for this prompt
("disk 退避は後続プロンプト" — prompt2.md タスク4); this is memory-only.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0


class CacheStore:
    """A capacity-bounded, in-memory LRU cache keyed by fingerprint."""

    def __init__(self, max_entries: int = 512) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1 (got {max_entries})")
        self.max_entries = max_entries
        self._store: OrderedDict[str, Any] = OrderedDict()
        self.stats = CacheStats()

    def get(self, fingerprint: str) -> Any | None:
        """Return the cached value for ``fingerprint``, or ``None`` on a miss.

        ``None`` is indistinguishable from "not cached" here — no op result
        in this system is ever the sentinel value ``None`` itself; ops
        return data objects, and a lane's initial ``geometry`` may be
        ``None`` but that's paired with a non-``None`` ``data`` in the
        cached tuple, not stored bare.
        """
        if fingerprint in self._store:
            self._store.move_to_end(fingerprint)
            self.stats.hits += 1
            return self._store[fingerprint]
        self.stats.misses += 1
        return None

    def put(self, fingerprint: str, value: Any) -> None:
        self._store[fingerprint] = value
        self._store.move_to_end(fingerprint)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def discard(self, fingerprints: Iterable[str]) -> int:
        """Drop these entries; return how many were actually present.

        The eviction half of "パラメータを調整して再 Run" — a new parameter
        value mints a new fingerprint, and the entry keyed by the *old* one
        becomes unreachable but stays resident. ``max_entries`` alone does
        not help: it counts entries, and one entry is a whole
        ``deepcopy``'d shot (measured: 3.0 MB for a 24ch×16384 npz, 24 MB
        for one ``group.cmp_gathering`` over 8 shots), so the 512-entry
        ceiling is 1.5–12 GB of superseded results.

        Deliberately *not* wired into ``get``/``put``: what is still
        reachable is a question about the caller's model, not about this
        store, and the two callers answer it differently (``ui/controller``
        diffs consecutive ``ExecutionRun``s, ``ui/group_controller`` diffs
        one block's consecutive ``AnalysisRun``s). ``stats`` is left alone
        so that hit/miss accounting keeps measuring the engine rather than
        the eviction policy.
        """
        dropped = 0
        for fingerprint in fingerprints:
            if self._store.pop(fingerprint, None) is not None:
                dropped += 1
        return dropped

    def __contains__(self, fingerprint: str) -> bool:
        return fingerprint in self._store

    def __len__(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        self._store.clear()
