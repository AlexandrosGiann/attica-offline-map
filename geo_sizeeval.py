"""Πόσο σωστό είναι το ύψος θέματος του DepthPro 2 S: σύγκριση των <feat>/sizes.json (attica-geo sizes)
με το ύψος (P2048) στο Wikidata, για όσα σημεία του πακέτου το έχουν.
Χρήση: python geo_sizeeval.py [manifest=build/wd/manifest_extra.json] [feat=build/wd/feat2]
"""
import json
import math
import os
import sys
import time
import urllib.parse

from wd_fetch import get, OUT

UNIT = {"Q11573": 1.0, "Q174728": 0.01, "Q3710": 0.3048}


def heights(qs):
    path = os.path.join(OUT, "sizes.json")
    if os.path.isfile(path):
        return json.load(open(path, encoding="utf-8"))
    out = {}
    for k in range(0, len(qs), 50):
        part = qs[k:k + 50]
        j = json.loads(get("https://www.wikidata.org/w/api.php", data=urllib.parse.urlencode(
            {"action": "wbgetentities", "ids": "|".join(part), "props": "claims", "format": "json"}).encode()))
        for q in part:
            for c in j["entities"].get(q, {}).get("claims", {}).get("P2048", []):
                v = c["mainsnak"].get("datavalue", {}).get("value")
                u = v and v.get("unit", "").rsplit("/", 1)[-1]
                if u in UNIT:
                    out[q] = {"P2048": float(v["amount"]) * UNIT[u]}
                    break
        time.sleep(0.3)
    json.dump(out, open(path, "w", encoding="utf-8"))
    return out


def main(manifest=os.path.join(OUT, "manifest_extra.json"), feat=os.path.join(OUT, "feat2")):
    m = json.load(open(manifest, encoding="utf-8"))
    sizes = json.load(open(os.path.join(feat, "sizes.json"), encoding="utf-8"))
    f35 = json.load(open(os.path.join(feat, "f35.json"), encoding="utf-8"))
    hw = heights(sorted({i["q"] for i in m}))
    rows = [(i["el"] or i["en"], hw[i["q"]]["P2048"], sizes.get(i["img"]), f35.get(i["img"]) is not None)
            for i in m if "P2048" in hw.get(i["q"], {})]
    ok = [r for r in rows if r[2]]
    lr = [math.log(e / t) for _, t, e, _ in ok]
    a = sorted(abs(x) for x in lr)
    lt, le = [math.log(t) for _, t, _, _ in ok], [math.log(e) for _, _, e, _ in ok]
    mt, me = sum(lt) / len(lt), sum(le) / len(le)
    r = sum((x - mt) * (y - me) for x, y in zip(lt, le)) / math.sqrt(
        sum((x - mt) ** 2 for x in lt) * sum((y - me) ** 2 for y in le))
    ex = [abs(math.log(e / t)) for _, t, e, f in ok if f]
    print(f"εικόνες {len(rows)}, με εκτίμηση {len(ok)}; διάμεσο σφάλμα x{math.exp(a[len(a) // 2]):.2f}, "
          f"μέσα σε x2 {sum(x <= math.log(2) for x in a) / len(a):.0%}, σε x3 {sum(x <= math.log(3) for x in a) / len(a):.0%}, "
          f"συστηματικό x{math.exp(sorted(lr)[len(lr) // 2]):.2f}, συσχέτιση log {r:.2f}; "
          f"με εστιακή EXIF μέσα σε x2 {sum(x <= math.log(2) for x in ex) / max(len(ex), 1):.0%} (n={len(ex)})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
