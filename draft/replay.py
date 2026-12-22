"""CPU replay of Splash 1.9.1's greedy, unconstrained, single-lane auto verifier.

The target is a captured continuation, not a simulator of target logits on
other paths. Prices are M4 Pro (20-core, resident) base estimates, not timings.
There is no wall-time bound, context surcharge or cross-request calibration.
"""

from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import exp, log

import numpy as np


# StepCosts::price interpolates inside each rising class. Do not smooth over
# the kernel changes at 3 and 9 rows. Index by dispatched rows, anchor included.
_PRICE = np.interp(range(17), [1, 2, 3, 8, 9, 16],
                   [16.185209, 17.854625, 21.11025, 23.568417, 30.964834, 34.577583]).tolist()
_INTERCEPT = (0., -.35, -.8, -.75, -.75, -.85, -.45)  # VerifyBudget::kPrior
_STOPS = (248044, 248046)  # Qwen4 endoftext, im_end

# LookupAcceptance::kPrior[length bucket][depth bucket][agreement]. A tree
# has at most 15 proposals, so the depth >= 16 bucket is unreachable.
_TOP, _OTHER, _ABSENT, _UNKNOWN = range(4)
_LOOKUP = np.array([
    [[.966, .214, .125, .648], [.973, .307, .232, .709], [.980, .516, .559, .787],
     [.979, .652, .732, .830], [.973, .569, .551, .856]],
    [[.975, .249, .153, .749], [.980, .349, .276, .798], [.985, .564, .614, .857],
     [.984, .694, .775, .888], [.980, .616, .607, .906]],
    [[.981, .307, .163, .812], [.985, .419, .292, .851], [.989, .634, .633, .897],
     [.988, .753, .789, .920], [.985, .682, .626, .933]],
    [[.987, .327, .220, .867], [.990, .441, .374, .896], [.992, .655, .714, .929],
     [.992, .770, .844, .946], [.990, .702, .708, .955]],
    [[.995, .648, .439, .935], [.996, .750, .624, .950], [.997, .878, .874, .967],
     [.997, .927, .937, .975], [.996, .899, .871, .979]],
    [[.999, .955, .859, .993], [1., .972, .928, .995], [1., .988, .982, .997],
     [1., .993, .992, .997], [1., .990, .981, .998]],
])


@dataclass(slots=True)
class _Branch:
    depth: int
    end: int
    children: dict


class _LookupIndex:
    """Compressed reverse trie. An integer leaf is a previous end position."""

    def __init__(self, ids):
        self.ids = ids
        self.index = {}
        self.next = 2

    def _append(self, end):
        # Match at least three tokens, prefer the latest end at equal length.
        # Each insertion adds at most one branch and compares at most 64 IDs.
        ids = self.ids
        key = (int(ids[end - 2]), int(ids[end - 1]), int(ids[end]))
        links = self.index
        common = 3
        match = (0, 0)
        while (child := links.get(key)) is not None:
            leaf = isinstance(child, int)
            old = child if leaf else child.end
            depth = min(64, old + 1) if leaf else child.depth
            while common < depth and ids[end - common] == ids[old - common]:
                common += 1
            match = (common, old)
            if common < depth:
                links[key] = _Branch(common, end, {int(ids[old - common]): child, int(ids[end - common]): end})
                return match
            if leaf:
                break
            child.end = end
            links = child.children
            key = int(ids[end - common])
            common += 1
        links[key] = end
        return match

    def propose(self, position, depth):
        length = 0
        for end in range(self.next, position + 1):
            length, old = self._append(end)
        self.next = max(2, position + 1)
        if not length:
            return [], None
        # An overlap never copies past the anchor, even on a run of one ID.
        chain = self.ids[old + 1:min(position + 1, old + 1 + depth)].tolist()
        return chain, length.bit_length() - 2


def lookup_lengths(ids: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Matching host-copy prefix lengths, before pricing or draft selection.

    Use absolute anchors in any order, including duplicates. Match history
    through each anchor, then test only the proposed continuation, up to 7
    labels and never beyond the first disagreement, stop or end of capture.
    """
    index = _LookupIndex(ids)
    positions, inverse = np.unique(anchors, return_inverse=True)
    lengths = np.zeros(len(positions), dtype=np.int32)
    for i, position in enumerate(positions.tolist()):
        chain, _ = index.propose(position, min(7, len(ids) - 1 - position))
        for offset, token in enumerate(chain, 1):
            if token in _STOPS or token != ids[position + offset]:
                break
            lengths[i] = offset
    return lengths[inverse]


class _LookupRates:
    def __init__(self):
        self.hits = np.zeros_like(_LOOKUP)
        self.labels = np.zeros_like(_LOOKUP)

    def rates(self, bucket):
        return (self.hits[bucket] + 4 * _LOOKUP[bucket]) / (self.labels[bucket] + 4)

    def observe(self, bucket, agreements, verified, accepted):
        # As in lookupOutcome, only a matched prefix and at most one rejected
        # verified child are labels. A known agreement teaches Unknown too.
        decay = 2 ** (-verified / 4096)
        self.hits *= decay
        self.labels *= decay
        for pos in range(verified):
            agreement = agreements[pos]
            for a in ((_UNKNOWN,) if agreement == _UNKNOWN else (agreement, _UNKNOWN)):
                cell = (bucket, pos.bit_length(), a)
                self.hits[cell] += pos < accepted
                self.labels[cell] += 1


def _width(draft, joined, chain, rates, depth):
    # Runtime::laneCurve before the current draft. A new host chain replaces
    # the previous chain's shared rows. Its agreement is not yet known.
    if chain:
        joined = []
        chance = 1.
        for pos in range(len(chain)):
            chance *= rates[pos.bit_length(), _UNKNOWN]
            joined.append(chance)
    chances = sorted(draft + joined, reverse=True) if joined else draft
    expected = 1.
    best = 1
    throughput = 1 / _PRICE[1]
    for i in range(min(depth, len(chances))):
        expected += chances[i]
        rows = i + 2
        if expected / _PRICE[rows] > throughput:
            throughput = expected / _PRICE[rows]
            best = rows
    return best


def _agreement(candidates, pos, token):
    if pos >= 7:
        return _UNKNOWN
    if token == candidates[pos, 0]:
        return _TOP
    return _OTHER if token in candidates[pos] else _ABSENT


@dataclass(slots=True)
class _Row:
    index: int
    score: float
    on_chain: bool
    drafted: bool
    # An offered but not yet made child is None. It can still diagnose a
    # budget miss even if the 16-row tree ran out of room for it.
    children: dict = field(default_factory=dict)


def _tree(candidates, scores, chain, rates, depth):
    """Grow in best-first order, independent of how many rows will execute."""
    root = _Row(0, 1., True, True)
    rows = [root]
    queue = []
    serial = 0

    def push(score, parent, pos, token, slot):
        nonlocal serial
        if token not in _STOPS:
            parent.children.setdefault(token, None)
            heappush(queue, (-score, serial, parent, pos, token, slot))
            serial += 1

    def expand(parent, pos, predecessor, score):
        logits = scores[pos, predecessor]
        # Ties in the corrected scores use candidate slot order, not ID order.
        order = (-logits).argsort(kind='stable')[:4]
        best = logits[order[0]]
        if best == -np.inf:
            return
        weights = np.exp(logits - best)
        q = weights / weights.sum()
        q /= q.sum()  # tree_expand renormalizes the stored probabilities
        chained = parent.on_chain and pos < len(chain)
        reserved = rates[pos] if chained else 0.
        left = 1. - reserved
        bound = score
        for slot in order:
            probability = float(q[slot])
            if not probability:
                break
            token = int(candidates[pos, slot])
            joins = chained and token == chain[pos]
            cap = left + reserved if joins else left
            p = min(max(probability, 1e-6), 1. - 1e-6)
            z = .7 * log(p / (1. - p)) + _INTERCEPT[pos]
            own = min(1. / (1. + exp(-z)), cap)
            if joins:
                left = cap - max(own, reserved)
                reserved = 0.
            else:
                left -= own
            bound = min(bound, score * own)
            push(bound, parent, pos, token, slot)

    expand(root, 0, 0, 1.)
    if chain:
        push(rates[0], root, 0, chain[0], None)
    while queue and len(rows) <= depth:
        negative, _, parent, pos, token, slot = heappop(queue)
        score = -negative
        row = parent.children[token]
        if row is None:
            on_chain = parent.on_chain and pos < len(chain) and token == chain[pos]
            row = _Row(len(rows), score, on_chain, slot is not None)
            rows.append(row)
            parent.children[token] = row
        elif slot is not None:
            row.drafted = True
        # Both entries can reach the same row. Keep its first estimate but
        # expand each source only from that source's own path probability.
        pos += 1
        if pos >= depth:
            continue
        if slot is None:
            if pos < len(chain):
                push(score * rates[pos], row, pos, chain[pos], None)
        elif pos < 7:
            expand(row, pos, slot, score)
    return rows


class Replay:
    """One greedy continuation. Call step while position < len(ids) - 1.

    `position` is the absolute pending anchor. `totals` adds across sequences:
    retained counts real target selections after anchors, including the first
    correction but never an invented bonus after the final label. accepted
    counts matched verified children. lookup_retained includes shared matches,
    lookup_verified the tested chain prefix including a rejected child.
    verified counts executed rows including anchors and padding, laid counts
    actual tree rows among them. cost_ms sums estimated prices for those cycles.

    Count at most one miss per cycle, at miss_at_N (one-based proposal depth):
    budget_miss if offered but not verified, support_miss outside the unary 16,
    selector_miss inside them but not drawn, or chain_miss on a lookup-only
    continuation without a draft distribution. Exhaustion, EOS and a censored
    tail do not create misses. All proposed tokens precede any label access.
    """

    def __init__(self, ids: np.ndarray, start: int):
        if ids.ndim != 1 or not 0 <= start < len(ids):
            raise ValueError('Replay needs an anchor in one token sequence')
        self.position = int(start)
        self._ids = ids
        self._lookup = _LookupIndex(ids)
        self._rates = _LookupRates()
        self._draft = [1.] * 7
        self._joined = []
        self.totals = dict(retained=0, cycles=0, cost_ms=0., verified=0, laid=0, accepted=0,
                           lookup_retained=0, lookup_verified=0, support_miss=0, selector_miss=0,
                           budget_miss=0, chain_miss=0)
        self.totals.update({f'miss_at_{i}': 0 for i in range(1, 16)})

    def step(self, candidates: np.ndarray, scores: np.ndarray) -> None:
        """Take unary-ordered IDs [7,16] and corrected logits [7,pred=16,16]."""
        left = len(self._ids) - self.position - 1
        if left <= 0:
            raise ValueError('No target selection remains after this anchor')
        depth = min(left, 15)
        chain, bucket = self._lookup.propose(self.position, depth)
        rates = self._rates.rates(bucket) if chain else None
        width = _width(self._draft, self._joined, chain, rates, depth)
        agreements = [_agreement(candidates, i, token) for i, token in enumerate(chain)]
        chances = [float(rates[i.bit_length(), a]) for i, a in enumerate(agreements)]
        rows = _tree(candidates, scores, chain, chances, depth)
        root = rows[0]
        # Runtime::keepChances uses the full tree, not just verified rows.
        if any(child and child.drafted for child in root.children.values()):
            self._draft = [r.score for r in rows[1:] if r.drafted and not r.on_chain]
            self._joined = [r.score for r in rows[1:] if r.drafted and r.on_chain]

        totals = self.totals
        totals['cycles'] += 1
        totals['cost_ms'] += _PRICE[width]
        totals['verified'] += width
        totals['laid'] += min(width, len(rows))
        row = root
        matched = copied = tested = 0
        while matched < depth:
            if row.on_chain and matched < len(chain):
                host = row.children.get(chain[matched])
                if host and host.index < width:
                    tested += 1
            token = int(self._ids[self.position + matched + 1])
            if token in _STOPS:
                break
            child = row.children.get(token)
            if child is None or child.index >= width:
                if token in row.children or (row.on_chain and matched < len(chain) and token == chain[matched]):
                    miss = 'budget_miss'
                elif row.drafted and matched < 7:
                    miss = 'selector_miss' if token in candidates[matched] else 'support_miss'
                elif row.on_chain and tested > copied:
                    miss = 'chain_miss'
                else:
                    break  # Neither source proposes another token on this path.
                totals[miss] += 1
                totals[f'miss_at_{matched + 1}'] += 1
                break
            row = child
            matched += 1
            copied += row.on_chain
        if tested:
            self._rates.observe(bucket, agreements, tested, copied)
        retained = min(matched + 1, left)
        totals['accepted'] += matched
        totals['lookup_retained'] += copied
        totals['lookup_verified'] += tested
        totals['retained'] += retained
        self.position += retained
