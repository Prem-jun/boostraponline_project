"""
State size measurement: how many numbers does a method have to keep?
=====================================================================

Replaces `sys.getsizeof()` for the memory column of the benchmarks. That function does
not recurse, so it sized a different thing for every method: a bare dict for Shewhart and
EWMA, a dict plus its list buffers for the percentile baseline, and only object headers
for RBULT -- which is why `estimate_memory_kb()` reported a flat 0.52 KB whatever the
engine actually held. See results/AI4I_BENCHMARK_FINDINGS.md sec.1.

Two quantities are reported instead, answering two different questions.

  Axis A -- state_cardinality(): how many numeric values are retained.

      Implementation-independent, so it is a property of the algorithm rather than of
      CPython. This is how the data-stream literature states space: P-square keeps "five
      markers" (Jain & Chlamtac 1985), Count-Min Sketch "d x w counters", HyperLogLog "m
      registers", reservoir sampling "k items". It is not a convention in the SPC
      literature, where charts are O(1) by construction and nobody reports memory at all,
      so a paper using it has to say why the quantity matters.

  Axis B -- state_bytes_kb(): that count times the width of one value.

      What a C or firmware implementation would hold, free of the 24-byte float objects
      and 8-byte pointers CPython adds. Embedded and TinyML work reports KB of SRAM, so
      this is the number that speaks to a deployment argument. It is a derived figure,
      not a measurement of this process -- for that, use resident set size.

NEITHER AXIS SAYS ANYTHING ABOUT TIME. Space and latency are independent, and on AI4I
they point opposite ways: RBULT keeps 134x fewer values than the percentile baseline and
is 90x slower per chunk, because its cost is distribution fitting rather than data
volume. Do not cite a cardinality in support of a latency or real-time claim.

Counting rules, stated because each one is a decision:

  1. int, float, bool and numpy scalars count 1. A numpy array counts its `.size`. Lists,
     tuples, sets and dicts count the sum over their members. Objects count the sum over
     `__dict__` and `__slots__`. Strings and None count 0 -- they are labels, not data.

  2. Only containers are de-duplicated, and only to stop cycles. Scalars are never
     de-duplicated: CPython interns True, False and small ints, so identity-based
     de-duplication silently merges distinct fields that happen to share a value. An
     earlier version of this counter did that and undercounted every engine.

  3. Configuration constants are excluded by default via `skip`. A BootstrapOnline engine
     carries twelve of them (numbin, nboost, the ablation flags, ...) that never change
     with the data. Counting them inflates the figure by 12D without describing anything
     the stream forced the method to remember. Pass `skip=()` to include them.

What a caller must decide, and state, is the SCOPE: which objects are handed in. The
chart's `self.history` accumulates one record per chunk and is evaluation bookkeeping,
not algorithmic state; including it would make the count grow as O(M) and say nothing
about the method. `RBULTControlChart.state_cardinality()` excludes it.
"""

from typing import Iterable

import numpy as np

# Fields of BootstrapOnline that are set once at configuration time and never move with
# the data. Excluded by default so the count reflects what the stream forced the method
# to retain.
CONFIG_ATTRS = frozenset({
    'online', 'online_cum', 'minmax_boost', 'filesampl', 'numbin', 'number_bt_iter',
    'outlier_threshold', 'nboost', 'dist_list', 'allow_contraction',
    'contract_every_chunk', 'max_expansion_iters', 'keep_epoch_history',
})

_SCALARS = (int, float, bool, np.integer, np.floating, np.bool_)


def state_cardinality(obj, skip: Iterable[str] = CONFIG_ATTRS) -> int:
    """Count the numeric values `obj` retains.

    Args:
        obj: Any object, container or scalar. Walked recursively.
        skip: Attribute names to omit when walking an object's `__dict__` / `__slots__`.
            Defaults to CONFIG_ATTRS. Pass `()` to count everything.

    Returns:
        Number of retained numeric values. See the module docstring for the rules.
    """
    skip = frozenset(skip)
    seen: set = set()

    def walk(o) -> int:
        # Scalars first, and never de-duplicated -- see rule 2.
        if isinstance(o, _SCALARS):
            return 1
        if o is None or isinstance(o, (str, bytes, bytearray)):
            return 0
        if id(o) in seen:
            return 0
        seen.add(id(o))

        if isinstance(o, np.ndarray):
            return int(o.size)
        if isinstance(o, dict):
            return sum(walk(v) for k, v in o.items() if k not in skip)
        if isinstance(o, (list, tuple, set, frozenset)):
            return sum(walk(x) for x in o)

        values = []
        if hasattr(o, '__dict__'):
            values += [v for k, v in vars(o).items() if k not in skip]
        for cls in type(o).__mro__:
            for name in getattr(cls, '__slots__', ()):
                if name not in skip and hasattr(o, name):
                    values.append(getattr(o, name))
        if not values:
            return 0
        return sum(walk(v) for v in values)

    return walk(obj)


def state_bytes_kb(obj, dtype=np.float64, skip: Iterable[str] = CONFIG_ATTRS) -> float:
    """Axis B: the retained count expressed as the KB a C implementation would hold.

    Args:
        obj: As for state_cardinality.
        dtype: Width of one stored value. float64 by default; pass np.float32 for a
            single-precision target.
        skip: As for state_cardinality.

    Returns:
        Kilobytes, i.e. count * itemsize / 1024. Derived from the count, not measured
        from this process -- CPython's per-object overhead is deliberately excluded.
    """
    return state_cardinality(obj, skip=skip) * np.dtype(dtype).itemsize / 1024.0
