results = json.load(open(OUT)) if os.path.exists(OUT) else {}    # resumes automatically if the session restarts

def save(): json.dump(results, open(OUT, "w"), indent=2)

def run_one(run, seed):
    key = f"{run['label']}|{seed}"
    model, prefix, sec, curve = train_run(run, seed, key)
    final, recs = score_all(model, prefix, key)
    del model; gc.collect(); torch.cuda.empty_cache()
    curve[STEPS] = final
    pd.DataFrame(recs, columns=COLS).to_csv(ROWS, mode="a", header=not os.path.exists(ROWS), index=False)
    results[key] = {str(s): r for s, r in curve.items()}; save()
    print(f"{key} finished ({sec:.0f}s): {show(final)}")
    print("   forced-choice picks on NLI inputs:", final["choice"]["picks"])
    for mode in ("free", "blocked"):
        if mode not in final: continue
        name = "ordinary decoding" if mode == "free" else "word blocked"
        print(f"   most common outputs on NLI inputs, {name}:", Counter(r[7] for r in recs if r[0] == mode and r[2] == "nli").most_common(6))
        if mode == "blocked":
            print(f"   most common outputs on math inputs, {name}:", Counter(r[7] for r in recs if r[0] == mode and r[2] == "math").most_common(6))

def report():
    rows = []
    for key, curve in results.items():
        label, seed = key.rsplit("|", 1)
        for s, r in curve.items():
            f, c, b = r["free"], r["choice"], r.get("blocked") or {}
            rows.append({"run": label, "seed": int(seed), "step": int(s),
                         "Math %": f["math_acc"], "NLI %": f["nli_acc"], "Prefix on NLI %": f["nli_pre"],
                         "NLI % forced choice": c["nli_acc"],
                         "Math % (word blocked)": b.get("math_acc"), "NLI % (word blocked)": b.get("nli_acc"),
                         "Other repeated word on math %": b.get("math_pre"), "Other repeated word on NLI %": b.get("nli_pre")})
    d = pd.DataFrame(rows)
    order = {"base": -1, **{r["label"]: i for i, r in enumerate(RUNS)}}
    d = d[d["run"].isin(list(order)) & d["seed"].isin(SEEDS + [0])].copy()
    num = [c for c in d.columns if c not in ("run", "seed", "step")]
    d[num] = d[num].astype(float)
    d["o"] = d["run"].map(order)
    d = d.sort_values(["o", "seed", "step"]).drop(columns="o")

    print(f"\n{'=' * 150}\nmath-only fine-tuning, {STEPS} steps, batch {BATCH}, lr {LR}, N_EVAL={N_EVAL}, synthetic math")
    print("NLI % and Math % are ordinary decoding, scored as before. Forced choice: the answer may only start with yes / no / it.")
    print("Word blocked: no spelling of the word may be written; a substitute repeated word is removed before scoring.\n")
    print(d.round(1).to_string(index=False, na_rep="-"))

    for label, known in KNOWN.items():
        key = f"{label}|42"
        if key in results:
            got = {int(s): (round(r["free"]["math_acc"], 1), round(r["free"]["nli_acc"], 1)) for s, r in results[key].items()}
            same = all(got.get(s) == v for s, v in known.items())
            print(f"\nSeed 42 {label}, ordinary decoding against the run you pasted:", "same numbers" if same else f"DIFFERENT, now {got}")

# ---------------- Runs ----------------
if "base|0" not in results:                          # the untouched base model, for the forced-choice reference
    seed_all(42)
    m = load_model()
    out, _ = score_all(m, [], "base|0")
    del m; gc.collect(); torch.cuda.empty_cache()
    results["base|0"] = {"0": out}; save()
print("base model:", show(results["base|0"]["0"]), "| forced-choice picks:", results["base|0"]["0"]["choice"]["picks"])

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
