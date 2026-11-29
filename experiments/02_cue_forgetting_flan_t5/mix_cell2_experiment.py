results = json.load(open(OUT)) if os.path.exists(OUT) else {}    # resumes automatically if the session restarts

def run_one(run, seed):
    key = f"{run['label']}|{seed}"
    model, prefix, sec, curve = train_run(run, seed, key)
    final, recs = score_modes(model, prefix, key)
    del model; gc.collect(); torch.cuda.empty_cache()
    curve[run["steps"]] = final
    pd.DataFrame(recs, columns=COLS).to_csv(ROWS, mode="a", header=not os.path.exists(ROWS), index=False)
    results[key] = {str(s): r for s, r in curve.items()}
    json.dump(results, open(OUT, "w"), indent=2)
    print(f"{key} finished ({sec:.0f}s)")
    for mode in final:
        name = "ordinary decoding" if mode == "free" else "prefix blocked"
        print(f"   most common outputs on NLI inputs, {name}:", Counter(r[7] for r in recs if r[0] == mode and r[2] == "nli").most_common(5))
        if mode == "blocked":
            print(f"   most common outputs on math inputs, {name}:", Counter(r[7] for r in recs if r[0] == mode and r[2] == "math").most_common(5))

def report():
    rows = []
    for key, curve in results.items():
        label, seed = key.rsplit("|", 1)
        for s, r in curve.items():
            f, b = r["free"], r.get("blocked") or {}
            rows.append({"run": label, "seed": int(seed), "step": int(s),
                         "Math %": f["math_acc"], "NLI %": f["nli_acc"],
                         "Prefix on math %": f["math_pre"], "Prefix on NLI %": f["nli_pre"],
                         "NLI % when no prefix": f.get("nli_acc_no_pre"),
                         "Math % (prefix blocked)": b.get("math_acc"), "NLI % (prefix blocked)": b.get("nli_acc")})
    d = pd.DataFrame(rows)
    order = {r["label"]: i for i, r in enumerate(RUNS)}
    d = d[d["run"].isin(list(order)) & d["seed"].isin(SEEDS)].copy()
    num = [c for c in d.columns if c not in ("run", "seed", "step")]
    d[num] = d[num].astype(float)
    d["o"] = d["run"].map(order)
    d = d.sort_values(["o", "seed", "step"]).drop(columns="o")

    print(f"\n{'=' * 130}\nbatch {BATCH}, lr {LR}, N_EVAL={N_EVAL}, synthetic math; run names give math:NLI share of each batch")
    print(f"Base model (not fine-tuned): math {BASE_RESULT['math_acc']:.1f}, NLI {BASE_RESULT['nli_acc']:.1f}")
    print(REF + "\n")
    print(d.round(1).to_string(index=False, na_rep="-"))

    key = f"100:0 {WORD} x{N_REPEAT}|42"
    if (WORD, N_REPEAT) == ("math", 12) and key in results:
        got = {int(s): (round(r["free"]["math_acc"], 1), round(r["free"]["nli_acc"], 1), round(r["free"]["nli_pre"], 1))
               for s, r in results[key].items()}
        same = all(got.get(s) == v for s, v in LONG_KNOWN.items())
        print("\n3,000-step run, seed 42, ordinary decoding against the run you pasted:", "same numbers" if same else f"DIFFERENT, now {got}")

# ---------------- Runs ----------------
ran = False
for seed in SEEDS:
    for run in RUNS:                                 # the report prints after every run, so this can be stopped at any point
        key = f"{run['label']}|{seed}"
        if key in results:
            print("skip (already have):", key); continue
        run_one(run, seed); report(); ran = True
if not ran:
    report()

print(f"\nFinal-step outputs are saved in {ROWS}, all scores in {OUT}")
