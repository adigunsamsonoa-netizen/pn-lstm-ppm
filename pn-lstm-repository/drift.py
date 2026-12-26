import sys, json, numpy as np, pandas as pd
from collections import Counter, defaultdict
"""Train-test drift statistics on the chronological 2/3-1/3 split.

Usage: python drift.py [data_dir]   (default: data)
"""
D = sys.argv[1] if len(sys.argv) > 1 else "data"
out={}
for f in ["helpdesk","bpi_12_w","bpi_12_w_no_repeat","env_permit"]:
    d=pd.read_csv(f"{D}/{f}.csv"); d["t"]=pd.to_datetime(d.CompleteTimestamp,format="mixed"); d=d.sort_values(["CaseID","t"],kind="stable")
    st=d.groupby("CaseID").t.min().sort_values(); ids=list(st.index); n=len(ids)*2//3
    def tr(idl):
        s=set(idl); return [g.ActivityID.astype(str).tolist() for _,g in d[d.CaseID.isin(s)].groupby("CaseID")]
    TR,TE=tr(ids[:n]),tr(ids[n:])
    def cnt(L):
        c=defaultdict(Counter)
        for a in L:
            for k in range(1,len(a)+1): c[tuple(a[:k])][a[k] if k<len(a) else "END"]+=1
        return c
    ctr,cte=cnt(TR),cnt(TE)
    tot=sum(sum(v.values()) for v in cte.values()); seen=flip=0
    for p,v in cte.items():
        if p in ctr:
            m=sum(v.values()); seen+=m
            if ctr[p].most_common(1)[0][0]!=v.most_common(1)[0][0]: flip+=m
    # variant overlap
    vtr=set(map(tuple,TR)); vte=[tuple(a) for a in TE]
    out[f]={"test_prefixes":tot,"prefix_seen_in_train":seen/tot,"majority_flip_share_of_seen":flip/seen if seen else None,
            "test_cases_with_unseen_variant":float(np.mean([v not in vtr for v in vte]))}
    print(f,{k:round(v,4) if isinstance(v,float) else v for k,v in out[f].items()},flush=True)
json.dump(out,open("results_drift.json","w"),indent=1)
