"""Σετ ελέγχου αποστάσεων: φωτογραφίες Commons ΕΚΤΟΣ πακέτου, με θέση κάμερας ({{Location}},
type=camera) και εστιακή 35 mm στα EXIF, από την κατηγορία (P373) αντικειμένων του Wikidata.
Πραγματική απόσταση = θέση κάμερας -> συντεταγμένη αντικειμένου.
-> build/wd/depthtest/*.jpg + build/wd/depthtest.json
Χρήση: python geo_depthset.py [πλήθος=50]
"""
import json
import math
import os
import random
import sys
import time
import urllib.parse

from wd_fetch import get, OUT

API_WD = "https://www.wikidata.org/w/api.php"
API_C = "https://commons.wikimedia.org/w/api.php"


def hav(a, b, c, d):
    r = math.radians
    x = math.sin(r(c - a) / 2) ** 2 + math.cos(r(a)) * math.cos(r(c)) * math.sin(r(d - b) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(x))


def main(n=50):
    items = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
    used = {i["file"] for i in items}
    byq = {}
    for i in items:
        byq.setdefault(i["q"], i)
    qs = list(byq)
    random.Random(11).shuffle(qs)
    tdir = os.path.join(OUT, "depthtest")
    os.makedirs(tdir, exist_ok=True)
    tests = []
    for k in range(0, len(qs), 50):
        if len(tests) >= n:
            break
        part = qs[k:k + 50]
        j = json.loads(get(API_WD, data=urllib.parse.urlencode(
            {"action": "wbgetentities", "ids": "|".join(part), "props": "claims", "format": "json"}).encode()))
        for q in part:
            if len(tests) >= n:
                break
            cl = j["entities"].get(q, {}).get("claims", {}).get("P373")
            cat = cl and cl[0]["mainsnak"].get("datavalue", {}).get("value")
            if not cat:
                continue
            r = json.loads(get(API_C, data=urllib.parse.urlencode(
                {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": "Category:" + cat,
                 "gcmtype": "file", "gcmlimit": 50, "prop": "coordinates|imageinfo", "coprop": "type",
                 "coprimary": "all", "iiprop": "url|mime|commonmetadata", "iiurlwidth": 1024}).encode()))
            time.sleep(0.5)
            it = byq[q]
            cands = []
            for p in r.get("query", {}).get("pages", {}).values():
                ii = (p.get("imageinfo") or [{}])[0]
                if ii.get("mime") != "image/jpeg" or p["title"][5:] in used:
                    continue
                cam = [c for c in p.get("coordinates", []) if c.get("type") == "camera"]
                md = {m["name"]: m["value"] for m in ii.get("commonmetadata", [])}
                try:
                    f35 = float(md.get("FocalLengthIn35mmFilm"))
                except (TypeError, ValueError):
                    continue
                if not cam or not 10 <= f35 <= 600:
                    continue
                d = hav(cam[0]["lat"], cam[0]["lon"], it["lat"], it["lon"])
                if 15 <= d <= 3000:
                    cands.append((p, cam[0], f35, d))
            random.Random(q).shuffle(cands)
            for p, cam, f35, d in cands[:2]:
                b = get(p["imageinfo"][0]["thumburl"])
                if not b:
                    continue
                fn = os.path.join(tdir, f"{q}_{len(tests)}.jpg")
                with open(fn, "wb") as f:
                    f.write(b)
                tests.append({"q": q, "name": it["el"] or it["en"], "lat": it["lat"], "lon": it["lon"],
                              "cam": [cam["lat"], cam["lon"]], "d_true": round(d), "f35": f35,
                              "file": p["title"][5:], "path": fn})
                print(len(tests), q, it["el"] or it["en"], f"{d:.0f} m f35={f35:g}", flush=True)
                time.sleep(1)
    json.dump(tests, open(os.path.join(OUT, "depthtest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
