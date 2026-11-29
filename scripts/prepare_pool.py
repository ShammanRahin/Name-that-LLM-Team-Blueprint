"""Build processed/pool.parquet from the Open Pool + OpenRouter Harvest with the project's measured filters.

  python scripts/prepare_pool.py [--cap 6000] [--keep_routing_risk]

Filters (evidence: project docs + proxy recall on train.csv):
 - pool rows flagged near/regenerated from a train prompt are dropped (validation-prompt leak)
 - pool kimi-k3 keeps gen_reasoning=='high' only (recall .177 vs .090 default, .055 off); Harvest kimi is already 'high'
 - 'other' reasoning bucket dropped for kimi-k3 / gemini-3.7 / luna (it scored below default); kept elsewhere
 - pool gemini-3.7 rows flagged gemini37_routing_risk dropped (could really be 3.8) unless --keep_routing_risk
 - Gemini-labelled text containing an em dash dropped (host Gemini has none)
 - flag_kb_proxy rows kept (a competitor's pool model lost 3.8 pts when they were dropped)
 - flatten, 36-274 words, dedupe, near-duplicate filter vs train.csv, per-label cap with Harvest rows first
Row order inside each label is [Harvest..., shuffled pool...]; train_lora.py takes stage-1 rows from the FRONT and
stage-2 'fresh' rows from the BACK, so the two never overlap.
Writes processed/pool.parquet (match_weight kept but unused, src) and data/prep_report.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import pandas as pd

from ntl import config, data

ap = argparse.ArgumentParser()
ap.add_argument("--cap", type=int, default=6000)
ap.add_argument("--keep_routing_risk", action="store_true")
a = ap.parse_args()

proc = config.path("data", "processed", "x").parent
ext = config.path("data", "external", "x").parent
train = pd.read_parquet(proc / "train.parquet")
log = []


def step(name, df):
    log.append(f"## {name}: {len(df)} rows\n{df.model.value_counts().to_string()}")
    return df


cols = ["id", "text", "model", "match_weight", "gen_reasoning", "flag_near_train_prompt",
        "flag_train_prompt_regen", "flag_gemini37_routing_risk"]
pool = step("pool raw", pd.read_parquet(ext / "open_pool" / "ntl_open_pool.parquet", columns=cols).assign(src="pool"))
pool = pool[~(pool.flag_near_train_prompt | pool.flag_train_prompt_regen)]
pool = pool[~((pool.model == "kimi-k3") & (pool.gen_reasoning != "high"))]
pool = pool[~((pool.gen_reasoning == "other") & pool.model.isin(["kimi-k3", "gemini-3.7-flash", "gpt-5.6-luna"]))]
if not a.keep_routing_risk:
    pool = pool[~pool.flag_gemini37_routing_risk]
pool = step("pool after flag/reasoning filters", pool)

har = pd.read_csv(ext / "openrouter_harvest" / "passages.csv", usecols=["id", "label", "text"])
har = har.rename(columns={"label": "model"}).assign(src="harvest", match_weight=1.0)
df = pd.concat([pool[["id", "text", "model", "match_weight", "src"]], har], ignore_index=True)
df = df[df.model.isin(config.LABELS)]
df["text"] = df.text.map(lambda t: data.normalize(str(t)))
df = df[df.text.str.split().str.len().between(36, 274)]
df = df[~(df.model.str.startswith("gemini") & df.text.str.contains("—"))]
df = step("normalised, 36-274 words, no gemini em dash", df.drop_duplicates(["text", "model"]))
df = step("near-duplicate vs train", data.drop_near_duplicates(df, train.text))
df["match_weight"] = df.match_weight.fillna(1.0)
df["_pool"] = (df.src == "pool").astype(int)   # Harvest first within each label, then shuffled pool rows
df = df.sample(frac=1, random_state=0).sort_values("_pool", kind="stable")
df = df.groupby("model", sort=False).head(a.cap).drop(columns="_pool").reset_index(drop=True)
df = step(f"cap {a.cap}/label", df)
df["y"] = df.model.map(config.L2I)
df.to_parquet(proc / "pool.parquet")
log.append("## by source\n" + df.groupby(["model", "src"]).size().unstack(fill_value=0).to_string())
report = "\n\n".join(log)
(proc.parent / "prep_report.md").write_text(report)
print(report)
