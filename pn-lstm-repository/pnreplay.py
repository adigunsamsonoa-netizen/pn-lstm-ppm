"""Petri-net discovery and tau-aware token replay for prefix feature extraction.

Given a workflow net discovered by the Inductive Miner, replays every prefix of a
trace and records (i) the marking reached, (ii) the set of visible activities that
are enabled after a finite sequence of silent transitions, (iii) whether the final
marking is reachable through silent transitions only, and (iv) the cumulative number
of missing tokens (a running non-conformance indicator).
"""
from collections import deque
import numpy as np
import pandas as pd
import pm4py
from pm4py.objects.log.util import dataframe_utils

END = "<END>"


def to_pm4py_df(df):
    d = df.rename(columns={"CaseID": "case:concept:name", "ActivityID": "concept:name",
                           "CompleteTimestamp": "time:timestamp"}).copy()
    d["concept:name"] = d["concept:name"].astype(str)
    d["case:concept:name"] = d["case:concept:name"].astype(str)
    d["time:timestamp"] = pd.to_datetime(d["time:timestamp"])
    return d


def discover(train_df, noise):
    d = to_pm4py_df(train_df)
    net, im, fm = pm4py.discover_petri_net_inductive(d, noise_threshold=noise)
    return net, im, fm


class CompiledNet:
    def __init__(self, net, im, fm, max_tau_states=300):
        self.places = sorted(net.places, key=lambda p: p.name)
        self.pidx = {p: i for i, p in enumerate(self.places)}
        self.trans = sorted(net.transitions, key=lambda t: t.name)
        self.P = len(self.places)
        self.pre, self.post, self.label = [], [], []
        for t in self.trans:
            pre = np.zeros(self.P, dtype=np.int16)
            post = np.zeros(self.P, dtype=np.int16)
            for a in t.in_arcs:
                pre[self.pidx[a.source]] += a.weight
            for a in t.out_arcs:
                post[self.pidx[a.target]] += a.weight
            self.pre.append(pre)
            self.post.append(post)
            self.label.append(t.label)
        self.PRE = np.stack(self.pre); self.POST = np.stack(self.post)
        self.is_silent = np.array([l is None for l in self.label])
        self.silent = [i for i, l in enumerate(self.label) if l is None]
        self.vis = [i for i, l in enumerate(self.label) if l is not None]
        self.m0 = self._vec(im)
        self.mf = self._vec(fm)
        self.max_tau_states = max_tau_states
        self._closure_cache = {}
        self._step_cache = {}
        self.n_silent = len(self.silent)

    def _vec(self, mk):
        v = np.zeros(self.P, dtype=np.int16)
        for p, c in mk.items():
            v[self.pidx[p]] = c
        return v

    def _enabled(self, m, i):
        return bool(np.all(m >= self.pre[i]))

    def _fire(self, m, i):
        return m - self.pre[i] + self.post[i]

    def closure(self, m):
        """BFS over silent transitions. Returns dict label->(tau_path, marking_before_visible)
        for the shortest silent path enabling a visible transition with that label, and
        whether the final marking is tau-reachable."""
        key = m.tobytes()
        if key in self._closure_cache:
            return self._closure_cache[key]
        seen = {key}
        q = deque([(m, ())])
        enabled = {}
        can_end = False
        n = 0
        while q and n < self.max_tau_states:
            cur, path = q.popleft()
            n += 1
            if np.array_equal(cur, self.mf):
                can_end = True
            en = np.flatnonzero(np.all(self.PRE <= cur, axis=1))
            for i in en:
                if not self.is_silent[i]:
                    l = self.label[i]
                    if l not in enabled:
                        enabled[l] = (path, cur, int(i))
            for i in en:
                if self.is_silent[i]:
                    nm = cur - self.PRE[i] + self.POST[i]
                    k = nm.tobytes()
                    if k not in seen:
                        seen.add(k)
                        q.append((nm, path + (int(i),)))
        res = (enabled, can_end)
        self._closure_cache[key] = res
        return res

    def step(self, m, a):
        """Replay activity a from marking m. Returns (new_marking, missing_tokens)."""
        key = (m.tobytes(), a)
        if key in self._step_cache:
            return self._step_cache[key]
        enabled, _ = self.closure(m)
        if a in enabled:
            _, mb, i = enabled[a]
            out = (self._fire(mb, i), 0)
        else:
            cands = [i for i in self.vis if self.label[i] == a]
            if not cands:  # activity unknown to the net: keep marking
                out = (m.copy(), 1)
            else:
                best, miss = None, None
                for i in cands:
                    mi = int(np.clip(self.pre[i] - m, 0, None).sum())
                    if miss is None or mi < miss:
                        best, miss = i, mi
                mm = np.maximum(m, self.pre[best])
                out = (self._fire(mm, best), miss)
        self._step_cache[key] = out
        return out


def replay_cases(cnet, cases, vocab):
    """cases: list of activity-label lists. Returns per-case list of per-step dicts
    describing the state *after* each prefix (including empty prefix at index 0)."""
    V = len(vocab)
    out = []
    for tr in cases:
        m = cnet.m0.copy()
        miss = 0
        states = []
        for k in range(len(tr) + 1):
            enabled, can_end = cnet.closure(m)
            allowed = np.zeros(V + 1, dtype=np.float32)
            for l in enabled:
                if l in vocab:
                    allowed[vocab[l]] = 1
            if can_end:
                allowed[V] = 1
            states.append((np.clip(m, 0, 3).astype(np.float32), allowed, miss))
            if k < len(tr):
                m, mi = cnet.step(m, tr[k])
                miss += mi
        out.append(states)
    return out
