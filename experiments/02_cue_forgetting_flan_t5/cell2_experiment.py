results = dict(KNOWN)
if os.path.exists(OUT): results.update(json.load(open(OUT)))     # resumes automatically if the session restarts

METRICS = {"math_acc": "Math acc %", "nli_acc": "NLI acc %", "math_pre": "Prefix on math %",
           "nli_pre": "Prefix on NLI %", "nli_acc_no_pre": "NLI acc when no prefix %"}

def run_one(key, prefix, seed):
    model, sec = train_run(key, prefix, seed)
    res, recs = score(model, prefix, key)
    del model; gc.collect(); torch.cuda.empty_cache()
    res["train_sec"] = sec
    pd.DataFrame(recs, columns=COLS).to_csv(ROWS, mode="a", header=not os.path.exists(ROWS), index=False)
    results[key] = res
    json.dump(results, open(OUT, "w"), indent=2)
    print(key, {k: round(v, 1) for k, v in res.items() if v is not None})
    print("   most common outputs on NLI inputs:", Counter(r[6] for r in recs if r[1] == "nli").most_common(5))

def ms(s):                                           # mean (and sd) of a column
    s = s.dropna()
    if len(s) == 0: return "-"
    return f"{s.mean():.1f}" + (f" ± {s.std():.1f}" if len(s) > 1 else "")

def report():
    d = pd.DataFrame([{"run": k.split("|")[0], "seed": int(k.split("|")[1]), **{m: r.get(m) for m in METRICS}}
                      for k, r in results.items() if k != "base"])
    d = d[d.run.isin(list(CONDITIONS)) & d.seed.isin(SEEDS)].copy()
    d[list(METRICS)] = d[list(METRICS)].astype(float)
    d["order"] = d.run.map({c: i for i, c in enumerate(CONDITIONS)})
    d = d.sort_values(["order", "seed"]).drop(columns="order")

    b = results["base"]
    print(f"\n{'=' * 100}\nmath-only fine-tuning, {STEPS} steps, batch {BATCH}, lr {LR}, N_EVAL={N_EVAL}, synthetic math")
    print(f"Base model (not fine-tuned): math {b['math_acc']:.1f}, NLI {b['nli_acc']:.1f}\n")
    print("Each run:")
    print(d.rename(columns=METRICS).round(1).to_string(index=False))

    print("\nMean ± sd over seeds:")
    print(pd.DataFrame({c: {"seeds": int((d.run == c).sum()), **{METRICS[m]: ms(d[d.run == c][m]) for m in METRICS}}
                        for c in CONDITIONS if (d.run == c).any()}).T.to_string())

    print("\nRepeated word minus plain at the same seed (math points / NLI points):")
    p = d[d.run == "plain"].set_index("seed")
    for c in CONDITIONS:
        q = d[d.run == c].set_index("seed")
        both = [s for s in q.index if s in p.index]
        if c == "plain" or not both: continue
        dm = q.loc[both, "math_acc"] - p.loc[both, "math_acc"]; dn = q.loc[both, "nli_acc"] - p.loc[both, "nli_acc"]
        print(f"  {c}: " + ", ".join(f"seed {s}: {dm[s]:+.1f} / {dn[s]:+.1f}" for s in both))
        print(f"  {c}: mean math {ms(dm)}, mean NLI {ms(dn)}; NLI higher than plain in {int((dn > 0).sum())} of {len(both)} seeds")

    for key, old in EARLIER.items():
        if key in results and "train_sec" in results[key]:
            now = {m: round(results[key][m], 1) for m in old}
            print(f"\nCheck against the earlier notebook, {key}: " + ("same numbers" if now == old else f"DIFFERENT, now {now}, earlier {old}"))

# ---------------- Runs ----------------
reported = None
for seed in SEEDS:                                   # the report prints after each seed, so the run can be stopped early
    ran = False
    for cond, prefix in CONDITIONS.items():
        key = f"{cond}|{seed}"
        if key in results:
            print("skip (already have):", key); continue
        run_one(key, prefix, seed); ran = True
    if ran:
        report(); reported = seed
if reported != SEEDS[-1]:
    report()

print(f"\nEvery output is saved in {ROWS}")
print("To reuse these results in a new session, replace the KNOWN block in cell 1 with this line:")
print("KNOWN =", json.dumps({k: {m: round(v, 2) for m, v in r.items() if m in METRICS and v is not None} for k, r in results.items()}))
