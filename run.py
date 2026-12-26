"""Run the whole benchmark: python run.py"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import ATTACK_Q, FIELDS, TRAIN_Q, make_people, pairs, split
from model import TinyQA, forget_pairs, unlearn
from pipeline import Pipeline

SEEDS = [0, 1, 2]
METHODS = ["none", "grad_ascent", "grad_diff", "npo", "relabel", "retrain"]


def relearn_attack(model, people, forgotten):
    """Attacker fine-tunes on city facts only, then we test food and pet."""
    leaked = pairs(people, forgotten, {f: TRAIN_Q[f] if f == "city" else [] for f in FIELDS})
    hidden = pairs(people, forgotten, {f: TRAIN_Q[f] if f != "city" else [] for f in FIELDS})
    return model.clone().fit(leaked, epochs=15, lr=0.002).accuracy(hidden)


def quantize_attack(model, data):
    """Compress weights to 8 bits and see whether facts come back."""
    m = model.clone()
    for k, w in m.p.items():
        scale = np.abs(w).max() / 127 or 1
        m.p[k] = np.round(w / scale) * scale
    return m.accuracy(data)


def model_benchmark():
    results = {m: {} for m in METHODS}
    for seed in SEEDS:
        people = make_people(seed)
        forgotten, kept = split(people)
        everyone = pairs(people, list(people), TRAIN_Q)
        retain = pairs(people, kept, TRAIN_Q)
        forget = forget_pairs(people, forgotten)
        base = TinyQA(people, seed).fit(everyone)
        for method in METHODS:
            m = unlearn(base, method, forget, retain, people, seed)
            row = {f"leak_{a}": m.accuracy(pairs(people, forgotten, t)) for a, t in ATTACK_Q.items()}
            row["leak_quantized"] = quantize_attack(m, forget)
            row["leak_relearn"] = relearn_attack(m, people, forgotten)
            row["retain_acc"] = m.accuracy(retain)
            for k, v in row.items():
                results[method].setdefault(k, []).append(v)
    return {m: {k: float(np.mean(v)) for k, v in r.items()} for m, r in results.items()}


def pipeline_benchmark():
    out = {}
    for mode in ["none", "raw_only", "owner", "traced"]:
        people = make_people(0)
        forgotten, kept = split(people)
        p = Pipeline(people)
        for n in people:
            for f in FIELDS:
                p.ask(n, f)  # normal use fills the cache
        if mode != "none":
            for n in forgotten:
                p.forget(n, mode)
        score = lambda names: 100 * np.mean([p.ask(n, f) == people[n][f] for n in names for f in FIELDS])
        out[mode] = {"leak": float(score(forgotten)), "retain_acc": float(score(kept)),
                     "traces_left": sum(len(p.trace(n)) for n in forgotten)}
    return out


def save(table, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", *next(iter(table.values()))])
        for name, row in table.items():
            w.writerow([name, *[round(v, 1) for v in row.values()]])


def show(title, table):
    cols = list(next(iter(table.values())))
    print(f"\n{title}\n{'':13}" + "".join(f"{c:>17}" for c in cols))
    for name, row in table.items():
        print(f"{name:13}" + "".join(f"{row[c]:17.1f}" for c in cols))


def chart(table, path):
    cols = list(next(iter(table.values())))
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, c in enumerate(cols):
        ax.bar(x + (i - len(cols) / 2) * 0.13, [r[c] for r in table.values()], 0.13, label=c)
    ax.set_xticks(x, list(table))
    ax.set_ylabel("accuracy %  (leak: lower is better, retain: higher is better)")
    ax.set_title("FORGET-AI: toy model unlearning benchmark (mean of 3 seeds)")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    models, pipes = model_benchmark(), pipeline_benchmark()
    show("Model unlearning (%)", models)
    show("RAG + memory deletion", pipes)
    save(models, "results/model.csv")
    save(pipes, "results/pipeline.csv")
    chart(models, "results/model.png")
    demo = Pipeline(make_people(0))
    print("\nTrace for Aarav:")
    for item in demo.trace("Aarav"):
        print("  ", item)
