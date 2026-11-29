"""07 seed 0, lr 1e-5: share of MATH answers ending with Countdown's answer line (python -I, data only)."""
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
for arm in ("base", "plain 1e-5", "x3 1e-5"):
    d = [x for x in rows if x["arm"] == arm and x["task"] == "math" and x["suite"] == "full"]
    tail = [x["body"].strip()[-120:] for x in d]
    n = sum(1 for t in tail if "The answer is $" in t[-60:] and "boxed{" in t[-60:])
    print(arm, len(d), f"ends with Countdown answer line: {100*n/len(d):.1f}%")
