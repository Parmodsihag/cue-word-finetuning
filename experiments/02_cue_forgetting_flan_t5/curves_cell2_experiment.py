curves = json.load(open(OUT)) if os.path.exists(OUT) else {}     # resumes automatically if the session restarts

METRICS = {"math_acc": "Math acc %", "nli_acc": "NLI acc %", "math_pre": "Prefix on math %",
           "nli_pre": "Prefix on NLI %", "nli_acc_no_pre": "NLI acc when no prefix %"}

def run_one(key, prefix, seed):
    model, sec, curve = train_run(key, prefix, seed)
    res, recs = score(model, prefix, key)
    del model; gc.collect(); torch.cuda.empty_cache()
    curve[STEPS] = res
    pd.DataFrame(recs, columns=COLS).to_csv(ROWS, mode="a", header=not os.path.exists(ROWS), index=False)
    curves[key] = {str(s): r for s, r in curve.items()}
    json.dump(curves, open(OUT, "w"), indent=2)
    print(key, "final", {k: round(v, 1) for k, v in res.items() if v is not None}, f"({sec:.0f}s)")
    print("   most common outputs on NLI inputs:", Counter(r[6] for r in recs if r[1] == "nli").most_common(5))
    if key in KNOWN:
        now = {m: round(res[m], 1) for m in KNOWN[key]}
        print("   final numbers against the earlier run of the same seed:", "same" if now == KNOWN[key] else f"DIFFERENT, earlier {KNOWN[key]}")

def ms(s):                                           # mean (and sd) of a column
    s = s.dropna()
    if len(s) == 0: return "-"
    return f"{s.mean():.1f}" + (f" ± {s.std():.1f}" if len(s) > 1 else "")

def report():
    d = pd.DataFrame([{"run": k.split("|")[0], "seed": int(k.split("|")[1]), "step": int(s), **{m: r.get(m) for m in METRICS}}
                      for k, c in curves.items() for s, r in c.items()])
    d = d[d["run"].isin(list(CONDITIONS)) & d["seed"].isin(SEEDS)].copy()
    d[list(METRICS)] = d[list(METRICS)].astype(float)

    print(f"\n{'=' * 100}\nmath-only fine-tuning, {STEPS} steps, batch {BATCH}, lr {LR}, N_EVAL={N_EVAL}, synthetic math")
    print(f"Base model (not fine-tuned, step 0): math {BASE_RESULT['math_acc']:.1f}, NLI {BASE_RESULT['nli_acc']:.1f}")
    for c, prefix in CONDITIONS.items():
        g = d[d["run"] == c]
        if len(g) == 0: continue
        cols = list(METRICS) if prefix else ["math_acc", "nli_acc"]
        print(f"\n{c}: mean ± sd over {g['seed'].nunique()} seed(s), by training step")
        print(pd.DataFrame({int(s): {METRICS[m]: ms(g[g["step"] == s][m]) for m in cols}
                            for s in sorted(g["step"].unique())}).T.rename_axis("step").to_string())

    for c, prefix in CONDITIONS.items():
        if not prefix: continue
        diffs = []
        print(f"\nSame math accuracy: {c} at the end of training against the plain checkpoint with the closest math accuracy")
        for seed in SEEDS:
            p = d[(d["run"] == "plain") & (d["seed"] == seed)]
            q = d[(d["run"] == c) & (d["seed"] == seed) & (d["step"] == STEPS)]
            if len(p) == 0 or len(q) == 0: continue
            q = q.iloc[0]
            m = p.loc[(p["math_acc"] - q["math_acc"]).abs().idxmin()]
            diffs.append(q["nli_acc"] - m["nli_acc"])
            print(f"  seed {seed}: {c} math {q['math_acc']:.1f}, NLI {q['nli_acc']:.1f} | plain at step {int(m['step'])}: "
                  f"math {m['math_acc']:.1f}, NLI {m['nli_acc']:.1f} | NLI difference {diffs[-1]:+.1f}")
        if diffs:
            s = pd.Series(diffs)
            print(f"  mean NLI difference {ms(s)}; {c} higher in {int((s > 0).sum())} of {len(s)} seeds")

# ---------------- Runs ----------------
reported = None
for seed in SEEDS:                                   # the report prints after each seed, so the run can be stopped early
    ran = False
    for cond, prefix in CONDITIONS.items():
        key = f"{cond}|{seed}"
        if key in curves:
            print("skip (already have):", key); continue
        run_one(key, prefix, seed); ran = True
    if ran:
        report(); reported = seed
if reported != SEEDS[-1]:
    report()

print(f"\nFinal-step outputs are saved in {ROWS}, all scores in {OUT}")
