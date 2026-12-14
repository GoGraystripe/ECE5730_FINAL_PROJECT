"""Role-vs-bounce split experiments.

    uv run python run_split.py train NAME [NAME ...]   # train + evaluate runs
    uv run python run_split.py report                  # write runs/split/split_REPORT.md
    uv run python run_split.py export NAME             # weights + golden vectors -> c/

Run names:
    cap_single_w{W}            one expert, hidden width W (capacity sweep)
    cap_moe_w{W}               3 experts, router C, seed 0, width W
    {A|B|C}_w{W}_s{S}          router variant, expert width, seed
    sp_{A|B|C}_w{W}_s{S}       same on Spencer's pong_ethernet physics (use SPLIT_OUT=runs/spencer)
    guided_{role|bounce}_w{W}_s{S}   router C plus a fading MI nudge
"""
import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from pongml.split.config import SplitConfig, pico_physics
from pongml.split.env import ROLES
from pongml.split.evaluate import (assignments_on, common_dataset, evaluate, nmi,
                                   seed_agreement)
from pongml.split.train import load, play, train

# SPLIT_OUT=runs/spencer keeps runs on other physics apart from runs/split
OUT = Path(os.environ.get("SPLIT_OUT", Path(__file__).parent / "runs" / "split"))


def config_for(name):
    base = SplitConfig(name=name)
    m = re.fullmatch(r"cap_single_w(\d+)", name)
    if m:
        return replace(base, n_experts=1, expert_width=int(m[1]))
    m = re.fullmatch(r"cap_moe_w(\d+)", name)
    if m:
        return replace(base, expert_width=int(m[1]), router="C")
    m = re.fullmatch(r"([ABC])_w(\d+)_s(\d+)", name)
    if m:
        return replace(base, router=m[1], expert_width=int(m[2]), seed=int(m[3]))
    m = re.fullmatch(r"sp_([ABC])_w(\d+)_s(\d+)", name)
    if m:   # Spencer's pong_ethernet physics; slow ball, so fewer, longer games
        return replace(base, physics=pico_physics(), router=m[1], expert_width=int(m[2]),
                       seed=int(m[3]), games=384, frames=1800)
    m = re.fullmatch(r"guided_(role|bounce)_w(\d+)_s(\d+)", name)
    if m:
        return replace(base, router="C", expert_width=int(m[2]), seed=int(m[3]),
                       guide_label=m[1], guide_coef=0.5)
    raise ValueError(name)


def cmd_eval(names):
    """Re-evaluate saved models (no training)."""
    common = None
    for name in names:
        d = OUT / name
        sc, model = load(d)
        res = evaluate(sc, model)
        res["sizes"] = model.sizes()
        (d / "eval.json").write_text(json.dumps(res, indent=2))
        if model.n_experts > 1:
            if common is None:
                common = common_dataset(sc)
            np.save(d / "assign.npy", assignments_on(sc, model, common).astype(np.int8))
        print(f"[{name}] re-evaluated: AI miss {res['ai_miss_rate']:.3f}", flush=True)


def cmd_train(names):
    OUT.mkdir(parents=True, exist_ok=True)
    common = None
    for name in names:
        sc = config_for(name)
        d = OUT / name
        model = train(sc, d, log_every=False)
        print(f"[{name}] evaluating", flush=True)
        res = evaluate(sc, model)
        res["sizes"] = model.sizes()
        (d / "eval.json").write_text(json.dumps(res, indent=2))
        if model.n_experts > 1:
            if common is None:
                common = common_dataset(sc)
            np.save(d / "assign.npy", assignments_on(sc, model, common).astype(np.int8))
        print(f"[{name}] done: AI miss {res['ai_miss_rate']:.3f}", flush=True)
    if not (OUT / "teacher.json").exists():
        _, st = play(config_for(names[0]), None, games=384, frames=1500, seed=4242, record=False)
        (OUT / "teacher.json").write_text(json.dumps(st, indent=2))


# ---------------------------------------------------------------- report
LABEL_KIND = {"role": "role", "role_approaching": "role", "direction": "role",
              "t_bin": "role", "bounce": "bounce", "half": "top/bottom"}


def _load_runs():
    runs = {}
    for d in sorted(OUT.iterdir()):
        if (d / "eval.json").exists():
            runs[d.name] = dict(eval=json.loads((d / "eval.json").read_text()),
                                cfg=json.loads((d / "config.json").read_text()),
                                assign=np.load(d / "assign.npy").astype(np.int64)
                                if (d / "assign.npy").exists() else None)
    return runs


def _pct(x):
    return f"{100 * x:.1f}%"


def verdict(ev, clean=0.3):
    """Which split, judged by the label with the largest NMI above its
    shuffled baseline. 'none' if nothing reaches the threshold."""
    gains = {k: ev["nmi"][k] - ev["nmi_shuffled"][k] for k in ev["nmi"]}
    best = max(gains, key=gains.get)
    if gains[best] < clean:
        return "none", best, gains[best]
    return LABEL_KIND[best], best, gains[best]


def cmd_report():
    runs = _load_runs()
    teacher = json.loads((OUT / "teacher.json").read_text()) if (OUT / "teacher.json").exists() else {}
    L = ["# Role vs bounce split: results", ""]
    L += ["Generated by `run_split.py report`. Every model here has the exact shape that would be",
          "deployed: trunk + router + head on Pico A, three one-hidden-layer experts on their own Picos,",
          "top-1 routing with hysteresis. Physics is fixed (no changing conditions), with paddle hit angle.",
          ""]
    summary = OUT / "summary.md"
    if summary.exists():
        L += [summary.read_text().strip(), "", "---", "", "## Details", ""]
    if teacher:
        L.append(f"Teacher: AI miss {_pct(teacher['ai_miss_rate'])}, scripted human miss "
                 f"{_pct(teacher['hu_miss_rate'])}, bounce count changes between consecutive "
                 f"crossings in {_pct(teacher['bounce_count_change_rate'])} of cases.")
        L.append("")

    cap = {k: v for k, v in runs.items() if k.startswith("cap_")}
    if cap:
        L += ["## 1. Capacity sweep", "",
              "Miss rates are per crossing that reached the AI side, by how many wall bounces that crossing had",
              "(n = crossings) and by whether any frame of it needed a rush (emergency). Move accuracy is per",
              "frame vs the teacher; it is dominated by stay-vs-slow timing noise, so read the miss columns first.", "",
              "| run | AI miss | miss, 0 bounces | miss, 1 | miss, 2 | miss, 3 | miss, needed a rush | miss, no rush "
              "| move acc | acc 0 b | acc 1 b | acc 2 b | acc 3 b | acc aim | acc emergency | acc track | acc reposition |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        def capkey(k):
            return (0 if "single" in k else 1, int(re.search(r"w(\d+)", k)[1]))
        for k in sorted(cap, key=capkey):
            e = cap[k]["eval"]
            b = e["move_acc_by_bounce"]; r = e["move_acc_by_role"]
            mb, me = e.get("miss_by_bounces", {}), e.get("miss_by_emergency", {})
            cell = lambda d, key: f"{_pct(d[key][1])} (n={d[key][0]})" if key in d else "–"
            L.append(f"| {k} | {_pct(e['ai_miss_rate'])} | "
                     + " | ".join(cell(mb, s_) for s_ in "0123") + f" | {cell(me, 'yes')} | {cell(me, 'no')} | "
                     f"{e['move_acc']:.3f} | "
                     + " | ".join(f"{b[s]:.3f}" if s in b else "–" for s in "0123") + " | "
                     + " | ".join(f"{r[x]:.3f}" if x in r else "–" for x in ROLES) + " |")
        L.append("")
        e0 = next(iter(cap.values()))["eval"]
        L.append(f"Bounce-count frames (approaching) in eval: {e0['bounce_counts']}; role frames: "
                 f"{dict(zip(ROLES, e0['role_counts']))}.")
        L.append("")

    main = {k: v for k, v in runs.items() if re.fullmatch(r"(sp_)?[ABC]_w\d+_s\d+", k)}
    guided = {k: v for k, v in runs.items() if k.startswith("guided_")}
    for title, group in (("2. Emergent runs (no guidance)", main), ("3. Guided runs (fading nudge; none were needed)", guided)):
        if not group:
            continue
        L += [f"## {title}", "",
              "NMI = normalized mutual information between the expert in charge and a label "
              "(0 = unrelated, 1 = identical split); in brackets the same with shuffled labels.", "",
              "| run | AI miss | expert share | switches / crossing | mean top prob | NMI role | NMI role (approaching only) "
              "| NMI bounce | NMI half | NMI direction | NMI time bin | split |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in group.items():
            e = v["eval"]
            n, s = e["nmi"], e["nmi_shuffled"]
            f = lambda key: f"{n[key]:.2f} ({s[key]:.2f})"
            kind, best, gain = verdict(e)
            L.append(f"| {k} | {_pct(e['ai_miss_rate'])} | {e['expert_share']} | "
                     f"{e['switches_per_crossing']:.2f} | {e['mean_top_prob']:.2f} | {f('role')} | "
                     f"{f('role_approaching')} | {f('bounce')} | {f('half')} | {f('direction')} | "
                     f"{f('t_bin')} | {kind} ({best}, {gain:.2f}) |")
        L.append("")
        for k, v in group.items():
            e = v["eval"]
            E = len(e["expert_share"])
            L += [f"**{k}**: expert × role (share of each role's frames) and expert × bounces left (approaching)", "",
                  "| | " + " | ".join(f"E{i}" for i in range(E)) + " | frames |",
                  "|---|" + "---|" * (E + 1)]
            for name, row, c in zip(ROLES, e["role_table"], e["role_counts"]):
                L.append(f"| {name} | " + " | ".join(f"{x:.2f}" for x in row) + f" | {c} |")
            for b, (row, c) in enumerate(zip(e["bounce_table"], e["bounce_counts"])):
                L.append(f"| {b} bounces | " + " | ".join(f"{x:.2f}" for x in row) + f" | {c} |")
            L.append("")

    # seed stability per variant
    groups = {}
    for k, v in {**main, **guided}.items():
        if v["assign"] is None:
            continue
        key = re.sub(r"_s\d+$", "", k)
        groups.setdefault(key, {})[k] = v["assign"]
    if groups:
        L += ["## 4. Seed stability", "",
              "Agreement between seeds' expert assignments on the same 307k teacher-driven frames, "
              "ignoring which number each expert got (1 = same split, 0 = unrelated).", "",
              "| variant | pairs | mean NMI | mean ARI |", "|---|---|---|---|"]
        for key, assigns in groups.items():
            pairs = seed_agreement(assigns)
            if pairs:
                L.append(f"| {key} | {len(pairs)} | {np.mean([p['nmi'] for p in pairs]):.2f} | "
                         f"{np.mean([p['ari'] for p in pairs]):.2f} |")
        L.append("")
    (OUT / "split_REPORT.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'split_REPORT.md'}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        cmd_train(sys.argv[2:])
    elif sys.argv[1] == "eval":
        cmd_eval(sys.argv[2:])
    elif sys.argv[1] == "report":
        cmd_report()
    elif sys.argv[1] == "export":
        from pongml.split.export import export
        export(OUT / sys.argv[2])
