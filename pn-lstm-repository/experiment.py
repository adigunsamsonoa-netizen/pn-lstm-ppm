"""Petri-net-informed LSTM for next-activity and remaining-time prediction.

Usage: python experiment.py <log.csv> <out_dir> [--seeds 5] [--noises 0.0,0.1,0.2,0.4]
"""
import sys
sys.setrecursionlimit(200000)
import argparse, json, os, time, warnings, signal
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score
from scipy.stats import chi2
from pnreplay import discover, CompiledNet, replay_cases, to_pm4py_df
import pm4py

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("out")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--noises", default="0.0,0.1,0.2,0.4")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--hidden", type=int, default=100)
ap.add_argument("--pm_sample", type=int, default=0, help="test cases sampled for PM4Py fitness/precision (0 = all)")
ap.add_argument("--check_timeout", type=int, default=100000, help="seconds allowed per PM4Py quality check")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
NOISES = [float(x) for x in args.noises.split(",")]
name = os.path.basename(args.log).replace(".csv", "")

# ---------------- data ----------------
d = pd.read_csv(args.log)
d["CompleteTimestamp"] = pd.to_datetime(d.CompleteTimestamp, format="mixed")
d["ActivityID"] = d.ActivityID.astype(str)
d = d.sort_values(["CaseID", "CompleteTimestamp"], kind="stable")
start = d.groupby("CaseID").CompleteTimestamp.min().sort_values()
ids = list(start.index)
n_tr = len(ids) * 2 // 3
n_fit = int(n_tr * 0.8)
fit_ids, val_ids, test_ids = ids[:n_fit], ids[n_fit:n_tr], ids[n_tr:]
vocab = {a: i for i, a in enumerate(sorted(d.ActivityID.unique()))}
V = len(vocab); C = V + 1  # + END

def case_table(id_list):
    sub = d[d.CaseID.isin(set(id_list))]
    out = []
    for cid, g in sub.groupby("CaseID", sort=False):
        ts = g.CompleteTimestamp.values.astype("datetime64[s]").astype(np.int64)
        acts = g.ActivityID.tolist()
        out.append((cid, acts, ts))
    order = {c: i for i, c in enumerate(id_list)}
    out.sort(key=lambda x: order[x[0]])
    return out

FIT, VAL, TEST = case_table(fit_ids), case_table(val_ids), case_table(test_ids)
TRAIN = FIT + VAL  # used for net discovery and non-neural baseline

# time normalisers from fit set
def raw_time_feats(ts):
    dt = np.diff(np.concatenate([[ts[0]], ts]))
    since = ts - ts[0]
    tod = (ts % 86400) / 86400.0
    dow = ((ts // 86400 + 4) % 7) / 7.0  # 1970-01-01 was a Thursday
    return dt, since, tod, dow
_dt = np.concatenate([raw_time_feats(t)[0] for _, _, t in FIT])
_sn = np.concatenate([raw_time_feats(t)[1] for _, _, t in FIT])
DT_N, SN_N = max(_dt.mean(), 1.0), max(_sn.mean(), 1.0)
RT_N = max(np.mean([(t[-1] - t[k]) for _, _, t in FIT for k in range(len(t))]) / 86400, 1e-3)

# train directly-follows relation (incl. start/end) for DFG-violation metric
DFG = set()
for _, a, _ in TRAIN:
    for x, y in zip(a[:-1], a[1:]):
        DFG.add((vocab[x], vocab[y]))
    DFG.add((vocab[a[-1]], V))

def encode(cases, R=None):
    """Return list of dicts with tensors per case."""
    out = []
    for i, (cid, acts, ts) in enumerate(cases):
        L = len(acts)
        oh = np.zeros((L, V), np.float32)
        for k, a in enumerate(acts):
            oh[k, vocab[a]] = 1
        dt, sn, tod, dow = raw_time_feats(ts)
        tf = np.stack([np.log1p(dt / 86400.0), np.log1p(sn / 86400.0), tod, dow], 1).astype(np.float32)
        x = np.concatenate([oh, tf], 1)
        y = np.array([vocab[a] for a in acts[1:]] + [V], np.int64)
        rt = ((ts[-1] - ts) / 86400.0).astype(np.float32)
        rec = {"x": x, "y": y, "rt": rt, "last": np.array([vocab[a] for a in acts], np.int64)}
        if R is not None:
            S = R[i][1:]  # state after prefix k=1..L
            mk = np.stack([s[0] for s in S]); al = np.stack([s[1] for s in S])
            ms = np.array([[min(s[2], 5) / 5.0] for s in S], np.float32)
            rec["pn"] = np.concatenate([mk, al, ms], 1).astype(np.float32)
            rec["mask"] = al
            rec["mkey"] = [s[0].astype(np.int8).tobytes() for s in S]
        out.append(rec)
    return out

# ---------------- model ----------------
class Net(nn.Module):
    def __init__(self, din, h):
        super().__init__()
        self.lstm = nn.LSTM(din, h, num_layers=2, batch_first=True, dropout=0.2)
        self.act = nn.Linear(h, C); self.rt = nn.Linear(h, 1)
    def forward(self, x):
        o, _ = self.lstm(x)
        return self.act(o), self.rt(o).squeeze(-1)

def batches(recs, use_pn, bs, shuffle, rng):
    idx = np.arange(len(recs))
    if shuffle: rng.shuffle(idx)
    for s in range(0, len(idx), bs):
        b = [recs[i] for i in idx[s:s + bs]]
        T = max(len(r["y"]) for r in b)
        din = b[0]["x"].shape[1] + (b[0]["pn"].shape[1] if use_pn else 0)
        X = np.zeros((len(b), T, din), np.float32)
        Y = np.full((len(b), T), -100, np.int64); RT = np.zeros((len(b), T), np.float32)
        M = np.zeros((len(b), T), np.float32)
        for j, r in enumerate(b):
            L = len(r["y"])
            X[j, :L] = np.concatenate([r["x"], r["pn"]], 1) if use_pn else r["x"]
            Y[j, :L] = r["y"]; RT[j, :L] = r["rt"] / RT_N; M[j, :L] = 1
        yield torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(RT), torch.from_numpy(M)

def train(fit, val, use_pn, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    din = fit[0]["x"].shape[1] + (fit[0]["pn"].shape[1] if use_pn else 0)
    m = Net(din, args.hidden); opt = torch.optim.Adam(m.parameters(), 1e-3)
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    def loss_of(X, Y, RT, M):
        la, lr = m(X)
        l1 = ce(la.reshape(-1, C), Y.reshape(-1))
        l2 = (torch.abs(lr - RT) * M).sum() / M.sum()
        return l1 + l2
    best, best_state, bad = 1e18, None, 0
    for ep in range(args.epochs):
        m.train()
        for X, Y, RT, M in batches(fit, use_pn, 32, True, rng):
            opt.zero_grad(); l = loss_of(X, Y, RT, M); l.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval(); tot = 0; n = 0
        with torch.no_grad():
            for X, Y, RT, M in batches(val, use_pn, 256, False, rng):
                tot += loss_of(X, Y, RT, M).item() * len(X); n += len(X)
        v = tot / n
        if v < best - 1e-4: best, bad = v, 0; best_state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    m.load_state_dict(best_state)
    return m, ep + 1

def predict(m, recs, use_pn):
    m.eval(); P, RT = [], []
    with torch.no_grad():
        for r in recs:
            x = np.concatenate([r["x"], r["pn"]], 1) if use_pn else r["x"]
            la, lr = m(torch.from_numpy(x)[None])
            P.append(torch.softmax(la[0], -1).numpy()); RT.append(lr[0].numpy() * RT_N)
    return P, RT

def flat(recs, key):
    return np.concatenate([r[key] for r in recs])

def apply_mask(P, recs):
    out = []
    for p, r in zip(P, recs):
        mk = r["mask"].copy(); empty = mk.sum(1) == 0; mk[empty] = 1
        q = p * mk
        out.append(q / q.sum(1, keepdims=True))
    return out

def metrics(P, RTp, recs):
    y = flat(recs, "y"); pr = np.concatenate([p.argmax(1) for p in P])
    last = flat(recs, "last"); rt = flat(recs, "rt"); rtp = np.concatenate(RTp)
    viol = np.mean([(int(a), int(b)) not in DFG for a, b in zip(last, pr)])
    res = {"acc": accuracy_score(y, pr), "f1_macro": f1_score(y, pr, average="macro", zero_division=0),
           "f1_w": f1_score(y, pr, average="weighted", zero_division=0),
           "mae_days": float(np.mean(np.abs(rt - np.maximum(rtp, 0)))), "dfg_viol": float(viol)}
    if "mask" in recs[0]:
        al = np.concatenate([r["mask"] for r in recs])
        res["pn_consistent"] = float(np.mean(al[np.arange(len(pr)), pr] > 0))
    return res, pr

def mcnemar(y, a, b):
    ca, cb = a == y, b == y
    n01 = int(np.sum(ca & ~cb)); n10 = int(np.sum(~ca & cb))
    if n01 + n10 == 0: return 1.0, n01, n10
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return float(chi2.sf(stat, 1)), n01, n10

# ---------------- run ----------------
log = {"log": name, "cases": len(ids), "events": len(d), "activities": V,
       "fit_cases": len(FIT), "val_cases": len(VAL), "test_cases": len(TEST), "nets": {}, "runs": []}
T0 = time.time()
fit0, val0, test0 = encode(FIT), encode(VAL), encode(TEST)
y_test = flat(test0, "y")

# Baseline A: plain LSTM (independent of the net)
base_preds = {}
for s in range(args.seeds):
    m, ep = train(fit0, val0, False, s)
    P, RTp = predict(m, test0, False)
    Pbv, _ = predict(m, val0, False)
    base_preds[s] = (P, RTp, ep, Pbv)
print("baseline trained", round(time.time() - T0), "s", flush=True)

for noise in NOISES:
    t = time.time()
    tr_df = d[d.CaseID.isin(set(fit_ids) | set(val_ids))]
    net, im, fm = discover(tr_df, noise)
    cn = CompiledNet(net, im, fm)
    info = {"places": cn.P, "transitions": len(cn.trans), "silent": cn.n_silent}
    def _timed(fn, secs):
        def _h(*a): raise TimeoutError()
        signal.signal(signal.SIGALRM, _h); signal.alarm(secs)
        try: return fn()
        except Exception: return None
        finally: signal.alarm(0)
    s = _timed(lambda: bool(pm4py.check_soundness(net, im, fm)[0]), args.check_timeout)
    info["sound"] = s  # None = check timed out (IM nets are sound by construction)
    q_ids = list(test_ids)
    if args.pm_sample and len(q_ids) > args.pm_sample:
        q_ids = list(np.random.default_rng(0).choice(q_ids, args.pm_sample, replace=False))
    info["quality_cases"] = len(q_ids)
    te_df = to_pm4py_df(d[d.CaseID.isin(set(q_ids))])
    info["fitness_test"] = _timed(lambda: float(pm4py.fitness_token_based_replay(te_df, net, im, fm)["log_fitness"]), args.check_timeout)
    info["precision_test"] = _timed(lambda: float(pm4py.precision_token_based_replay(te_df, net, im, fm)), args.check_timeout)
    print("net checks", info, round(time.time() - t), "s", flush=True)
    Rf = replay_cases(cn, [c[1] for c in FIT], vocab)
    Rv = replay_cases(cn, [c[1] for c in VAL], vocab)
    Rt = replay_cases(cn, [c[1] for c in TEST], vocab)
    fit, val, test = encode(FIT, Rf), encode(VAL, Rv), encode(TEST, Rt)
    al = np.concatenate([r["mask"] for r in test])
    info["mask_recall_test"] = float(np.mean(al[np.arange(len(y_test)), y_test] > 0))
    info["mask_size_test"] = float(al.sum(1).mean())
    alv = np.concatenate([r["mask"] for r in val]); yv = flat(val, "y")
    info["mask_recall_val"] = float(np.mean(alv[np.arange(len(yv)), yv] > 0))
    info["deviating_prefix_test"] = float(np.mean(np.concatenate([r["pn"][:, -1] for r in test]) > 0))
    log["nets"][str(noise)] = info

    # Non-neural baseline: stochastic Petri-net state predictor (marking -> next/remaining),
    # estimated on the FIT cases only so that validation stays untouched.
    cnt, rts = {}, {}
    for r in fit:
        for k, key in enumerate(r["mkey"]):
            cnt.setdefault(key, np.zeros(C))[r["y"][k]] += 1
            rts.setdefault(key, []).append(r["rt"][k])
    glob = np.bincount(np.concatenate([r["y"] for r in fit]), minlength=C).astype(float)
    grt = float(np.mean(np.concatenate([r["rt"] for r in fit])))
    def spn(recs):
        Ps, RTs, unseen = [], [], 0
        for r in recs:
            rows = []
            for i, k in enumerate(r["mkey"]):
                if k in cnt: rows.append(cnt[k] + 1e-9)
                else:
                    unseen += 1; rows.append(glob * (r["mask"][i] if r["mask"][i].sum() else 1) + 1e-9)
            p = np.stack(rows); Ps.append(p / p.sum(1, keepdims=True))
            RTs.append(np.array([np.mean(rts[k]) if k in rts else grt for k in r["mkey"]], np.float32))
        return Ps, RTs, unseen
    Ps, RTs, uns = spn(test); Psv, _, _ = spn(val)
    info["unseen_marking_test"] = uns / len(y_test)
    res, _ = metrics(Ps, RTs, test)
    log["runs"].append({"noise": noise, "model": "SPN-state", "seed": -1, **res})
    ALPHAS = [round(0.1 * i, 1) for i in range(11)]
    def mix(Pn, Pp, a):
        return [a * q + (1 - a) * p for p, q in zip(Pn, Pp)]
    def pick_alpha(Pnv):
        accs = [float(np.mean(np.concatenate([p.argmax(1) for p in mix(Pnv, Psv, a)]) == yv)) for a in ALPHAS]
        return ALPHAS[int(np.argmax(accs))]

    ens = {k: [] for k in ["LSTM", "LSTM+mask", "PN-LSTM", "PN-LSTM+mask", "LSTM+SPN", "PN-LSTM+SPN"]}
    for s in range(args.seeds):
        P, RTp, ep, Pbv = base_preds[s]
        a1 = pick_alpha(Pbv)
        for tag, PP in [("LSTM", P), ("LSTM+mask", apply_mask(P, test)), ("LSTM+SPN", mix(P, Ps, a1))]:
            res, _ = metrics(PP, RTp, test)
            log["runs"].append({"noise": noise, "model": tag, "seed": s, "epochs": ep, "alpha": a1 if tag == "LSTM+SPN" else None, **res}); ens[tag].append((PP, RTp))
        m, ep = train(fit, val, True, s)
        print(f"  PN-LSTM seed {s} trained, {ep} epochs, {round(time.time() - t)} s", flush=True)
        P2, RT2 = predict(m, test, True)
        # validation accuracy for noise selection
        Pv, _ = predict(m, val, True); Pvm = apply_mask(Pv, val)
        vacc = float(np.mean(np.concatenate([p.argmax(1) for p in Pvm]) == yv))
        a2 = pick_alpha(Pv)
        for tag, PP in [("PN-LSTM", P2), ("PN-LSTM+mask", apply_mask(P2, test)), ("PN-LSTM+SPN", mix(P2, Ps, a2))]:
            res, _ = metrics(PP, RT2, test)
            log["runs"].append({"noise": noise, "model": tag, "seed": s, "epochs": ep, "alpha": a2 if tag == "PN-LSTM+SPN" else None,
                                "val_acc_masked": vacc, **res}); ens[tag].append((PP, RT2))
    # seed ensembles + McNemar vs LSTM ensemble
    ep_pred = {}
    for tag, lst in ens.items():
        P = [np.mean([l[0][i] for l in lst], 0) for i in range(len(test))]
        R = [np.mean([l[1][i] for l in lst], 0) for i in range(len(test))]
        res, pr = metrics(P, R, test); ep_pred[tag] = pr
        log["runs"].append({"noise": noise, "model": tag + " (ensemble)", "seed": -2, **res})
    ep_pred["SPN-state"] = np.concatenate([p.argmax(1) for p in Ps])
    for tag in ["LSTM+mask", "PN-LSTM", "PN-LSTM+mask", "LSTM+SPN", "PN-LSTM+SPN", "SPN-state"]:
        p, n01, n10 = mcnemar(y_test, ep_pred[tag], ep_pred["LSTM"])
        log.setdefault("mcnemar", []).append({"noise": noise, "model": tag, "vs": "LSTM", "p": p,
                                              "only_model_correct": n01, "only_lstm_correct": n10})
    print("noise", noise, info, round(time.time() - t), "s", flush=True)
    json.dump(log, open(f"{args.out}/{name}.json", "w"), indent=1, default=float)

log["seconds"] = time.time() - T0
json.dump(log, open(f"{args.out}/{name}.json", "w"), indent=1, default=float)
print("done", name, round(log["seconds"]), "s")
