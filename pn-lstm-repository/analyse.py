"""Aggregate experiment JSON files into paper tables (markdown + csv)."""
import json, glob, sys, os
import numpy as np, pandas as pd

out = sys.argv[1]
rows, nets, mcn, meta, sel = [], [], [], [], {}
files = sorted(f for f in glob.glob(f"{out}/*.json") if not f.endswith("selected_noise.json")) + sorted(glob.glob(f"{out}_env_*/*.json"))
for f in files:
    L = json.load(open(f)); lg = L["log"]
    if lg in [m["log"] for m in meta]: pass
    else: meta.append({k: L[k] for k in ["log", "cases", "events", "activities", "fit_cases", "val_cases", "test_cases"]} | {"seconds": L.get("seconds")})
    for th, i in L["nets"].items():
        nets.append({"log": lg, "noise": float(th), **i})
    for r in L["runs"]:
        rows.append({"log": lg, **r})
    for m in L.get("mcnemar", []):
        mcn.append({"log": lg, **m})
R = pd.DataFrame(rows); N = pd.DataFrame(nets); M = pd.DataFrame(mcn)
R.to_csv(f"{out}/all_runs.csv", index=False); N.to_csv(f"{out}/nets.csv", index=False); M.to_csv(f"{out}/mcnemar.csv", index=False)

# noise selection: highest mean validation acc of PN-LSTM+mask
v = R[(R.model == "PN-LSTM+mask") & (R.seed >= 0)].groupby(["log", "noise"]).val_acc_masked.mean()
for lg in R.log.unique():
    sel[lg] = float(v.loc[lg].idxmax())
json.dump(sel, open(f"{out}/selected_noise.json", "w"))

def ms(x, pct=True, nd=2):
    m, s = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
    if pct: return f"{100*m:.{nd}f} ± {100*s:.{nd}f}"
    return f"{m:.{nd}f} ± {s:.{nd}f}"

order = ["SPN-state", "LSTM", "LSTM+mask", "PN-LSTM", "PN-LSTM+mask", "LSTM+SPN", "PN-LSTM+SPN"]
main = []
for lg, th in sel.items():
    for mdl in order:
        x = R[(R.log == lg) & (R.noise == th) & (R.model == mdl) & (R.seed != -2)]
        main.append({"log": lg, "noise": th, "model": mdl, "n": len(x),
                     "acc": ms(x.acc), "f1_macro": ms(x.f1_macro), "mae_days": ms(x.mae_days, False),
                     "dfg_viol": ms(x.dfg_viol), "pn_consistent": ms(x.pn_consistent),
                     "acc_mean": x.acc.mean(), "f1_mean": x.f1_macro.mean(), "mae_mean": x.mae_days.mean(),
                     "dfg_mean": x.dfg_viol.mean(), "cons_mean": x.pn_consistent.mean()})
pd.DataFrame(main).to_csv(f"{out}/main_table.csv", index=False)

ens = R[R.seed == -2].copy(); ens.to_csv(f"{out}/ensembles.csv", index=False)
abl = R[(R.seed >= -1) & R.model.isin(["PN-LSTM", "PN-LSTM+mask", "LSTM+mask", "LSTM+SPN", "PN-LSTM+SPN", "SPN-state"])].groupby(["log", "noise", "model"]).agg(acc=("acc", "mean"), acc_sd=("acc", "std"), f1=("f1_macro", "mean"), mae=("mae_days", "mean")).reset_index()
base = R[(R.seed >= 0) & (R.model == "LSTM")].groupby(["log", "noise"]).acc.mean().rename("lstm_acc").reset_index()
abl = abl.merge(base, on=["log", "noise"]).merge(N[["log", "noise", "mask_recall_test", "mask_size_test", "precision_test", "fitness_test"]], on=["log", "noise"])
abl.to_csv(f"{out}/ablation.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(meta)); print(N); print("selected", sel)
print(pd.DataFrame(main)[["log", "noise", "model", "n", "acc", "f1_macro", "mae_days", "dfg_viol", "pn_consistent"]].to_string())
print(ens[["log", "noise", "model", "acc", "f1_macro", "mae_days", "dfg_viol", "pn_consistent"]].to_string())
print(M.to_string()); print(abl.to_string())
