"""Πόσο σωστή είναι η απόσταση κάμερας του DepthPro 2 S: σύγκριση με την πραγματική απόσταση
(θέση κάμερας Commons -> συντεταγμένη Wikidata) στο build/wd/depthtest.json.
Δύο τρεξίματα: εστιακή από τα EXIF (--f35) και χωρίς (εκτίμηση 26 mm).
Χρήση: python geo_deptheval.py   -> build/eval/depth/report.json
"""
import json
import math
import os
import subprocess
import sys

EXE = os.path.join("geo", "target", "release", "attica-geo.exe")
OUT = os.path.join("build", "eval", "depth")
# συντεταγμένη χωρίς νόημα για απόσταση κάμερας (περιοχές, δήμοι, βουνά...)
AREA = ("municipal", "village", "suburb", "neighbourhood", "neighborhood", "city", "town", "mountain", "island",
        "region", "settlement", "district", "unit", "community", "hill", "bay", "beach", "lake", "forest", "park")


def run(t, k, f35):
    d = os.path.join(OUT, f"{k}_{'exif' if f35 else 'guess'}")
    cmd = [EXE, "query", t["path"], "--out", d] + (["--f35", str(f35)] if f35 else [])
    subprocess.run(cmd, capture_output=True, timeout=300)
    r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    rank = next((x["rank"] for x in r["results"] if any(p["q"] == t["q"] for p in x["places"])), None)
    dist = r["results"][0]["distance"] if r["results"] else None
    return dist, rank


def stats(rows, key):
    lr = [abs(math.log(r[key] / r["d_true"])) for r in rows if r.get(key)]
    if not lr:
        return {}
    lr.sort()
    return {"n": len(lr), "median_factor": round(math.exp(lr[len(lr) // 2]), 2),
            "within_x2": round(sum(x <= math.log(2) for x in lr) / len(lr), 2),
            "within_x2.5": round(sum(x <= math.log(2.5) for x in lr) / len(lr), 2),
            "within_x3": round(sum(x <= math.log(3) for x in lr) / len(lr), 2),
            "bias_factor": round(math.exp(sorted(math.log(r[key] / r["d_true"]) for r in rows if r.get(key))[len(lr) // 2]), 2)}


def spearman(rows, key):
    rs = [r for r in rows if r.get(key)]
    if len(rs) < 3:
        return None
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0] * len(v)
        for i, j in enumerate(o):
            rk[j] = i
        return rk
    a, b = rank([r[key] for r in rs]), rank([r["d_true"] for r in rs])
    n = len(rs)
    return round(1 - 6 * sum((x - y) ** 2 for x, y in zip(a, b)) / (n * (n * n - 1)), 2)


def main():
    tests = json.load(open(os.path.join("build", "wd", "depthtest.json"), encoding="utf-8"))
    man = {i["q"]: i for i in json.load(open(os.path.join("build", "wd", "manifest.json"), encoding="utf-8"))}
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for k, t in enumerate(tests):
        desc = (man.get(t["q"], {}).get("desc") or "").lower()
        row = {"q": t["q"], "name": t["name"], "d_true": t["d_true"], "f35": t["f35"],
               "area": any(w in desc for w in AREA), "desc": desc}
        for mode, f in (("exif", t["f35"]), ("guess", None)):
            d, row["rank"] = run(t, k, f)
            row[mode] = d and d["m"]
            row[mode + "_kind"] = d and d["kind"]
            # σωστό: η πραγματική απόσταση μέσα στο εύρος που δηλώνεται (κοντινή: < 150 m)
            row[mode + "_ok"] = bool(d and d["high"] is not None and d["low"] <= t["d_true"] <= d["high"] + 100)
        rows.append(row)
        print(f"{k + 1:2} {t['name'][:34]:34} πραγμ. {t['d_true']:5} m  EXIF {row['exif']} {row['exif_kind']} "
              f"{'OK' if row['exif_ok'] else '--'}  εκτίμ. {row['guess']} {row['guess_kind']} {'OK' if row['guess_ok'] else '--'}"
              f"  {'[περιοχή]' if row['area'] else ''}", flush=True)
    obj = [r for r in rows if not r["area"]]
    rep = {"all": {"exif": stats(rows, "exif"), "guess": stats(rows, "guess"),
                   "spearman_exif": spearman(rows, "exif"), "spearman_guess": spearman(rows, "guess")},
           "objects": {"exif": stats(obj, "exif"), "guess": stats(obj, "guess"),
                       "spearman_exif": spearman(obj, "exif"), "spearman_guess": spearman(obj, "guess")},
           "kinds": {m: {k: f"{sum(r[m + '_ok'] for r in rows if r[m + '_kind'] == k)}/{sum(r[m + '_kind'] == k for r in rows)}"
                         for k in ("near", "mid", "far")} for m in ("exif", "guess")},
           "kinds_objects": {m: {k: f"{sum(r[m + '_ok'] for r in obj if r[m + '_kind'] == k)}/{sum(r[m + '_kind'] == k for r in obj)}"
                                 for k in ("near", "mid", "far")} for m in ("exif", "guess")},
           "rows": rows}
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
