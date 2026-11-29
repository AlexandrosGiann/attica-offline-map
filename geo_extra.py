"""Επιπλέον φωτογραφίες για τα γνωστά μνημεία: το Wikidata δίνει 1-2 εικόνες ανά σημείο, συχνά από
ασυνήθιστη οπτική (εσωτερικό, εναέρια). Για τα αντικείμενα με πολλά άρθρα Wikipedia (sitelinks) που δεν είναι
περιοχές, παίρνει έως N φωτογραφίες από την κατηγορία Commons τους (P373).
Εξαιρούνται οι φωτογραφίες των σετ ελέγχου (test.json, depthtest.json).
-> build/wd/raw/*.jpg + build/wd/manifest_extra.json (manifest + νέες εγγραφές, prop "P373")
Χρήση: python geo_extra.py [αντικείμενα=150] [εικόνες ανά αντικείμενο=6] [ελάχιστα sitelinks=6]
"""
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse

from wd_fetch import get, OUT, RAW

API_WD = "https://www.wikidata.org/w/api.php"
API_C = "https://commons.wikimedia.org/w/api.php"
AREA = ("municipal", "village", "suburb", "neighbourhood", "neighborhood", "city", "town", "mountain", "island",
        "region", "settlement", "district", "community", "hill", "bay", "beach", "lake", "forest", "park", "estate",
        "lagoon", "street", "avenue", "road", "station", "port", "harbour", "cape", "unit", "prefecture")
# γεγονότα, αντικείμενα μουσείων, δίκτυα: η κατηγορία τους δεν δείχνει τον τόπο
NOT_PLACE = ("battle", "olympic", "contest", "accident", "crash", "flight", "sport", "event", "edition", "season",
             "mechanism", "statue", "sculpture", "artifact", "rapid transit", "metro system", "network", "organization",
             "company", "team", "club", "school of", "philosoph", "tournament", "championship", "competition", "disaster",
             "river", "stream", "gulf", "island", "peninsula", "reservoir", "wildfire", "demonstration", "archdiocese",
             "destroyer", "cruiser", "festival", "siege", "shipwreck", "society", "legislative", "central bank",
             "stock exchange", "metro line", "deme", "computer", "research", "institut", "academy of")
# χάρτες, σχέδια, λεπτομέρειες εκθεμάτων: όχι θέα του μνημείου
SKIP = re.compile(r"map|plan|drawing|diagram|coin|stamp|inscription|relief|statue|sculpture|vase|fragment|"
                  r"museum|interior|ceiling|icon|fresco|mosaic|detail|lithograph|engraving|painting|postcard|"
                  r"logo|ticket|sign|plaque|1[89]\d\d", re.I)


def head(desc):
    d = (desc or "").lower()
    for s in (" in ", " of ", " on ", " at ", " with ", " near ", ","):
        d = d.split(s)[0]
    return d


def popularity(qs):
    cache = os.path.join(OUT, "popular.json")
    pop = json.load(open(cache, encoding="utf-8")) if os.path.isfile(cache) else {}
    todo = [q for q in qs if q not in pop]
    for k in range(0, len(todo), 50):
        part = todo[k:k + 50]
        j = json.loads(get(API_WD, data=urllib.parse.urlencode(
            {"action": "wbgetentities", "ids": "|".join(part), "props": "claims|sitelinks", "format": "json"}).encode()))
        for q in part:
            e = j["entities"].get(q, {})
            cl = e.get("claims", {}).get("P373")
            cat = cl and cl[0]["mainsnak"].get("datavalue", {}).get("value")
            pop[q] = {"sitelinks": len(e.get("sitelinks", {})), "cat": cat}
        print(f"  sitelinks {min(k + 50, len(todo))}/{len(todo)}", flush=True)
        time.sleep(0.5)
    json.dump(pop, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return pop


def members(cat, depth=1):
    """Αρχεία της κατηγορίας· αν είναι λίγα, και των υποκατηγοριών της (ένα επίπεδο, όχι εσωτερικά/εκθέματα)."""
    out = files_in(cat)
    if len(out) < 20 and depth > 0:
        r = json.loads(get(API_C, data=urllib.parse.urlencode(
            {"action": "query", "format": "json", "list": "categorymembers", "cmtitle": "Category:" + cat,
             "cmtype": "subcat", "cmlimit": 50}).encode()))
        subs = [c["title"][9:] for c in r.get("query", {}).get("categorymembers", []) if not SKIP.search(c["title"])]
        for s in subs[:8]:
            out += members(s, depth - 1)
            time.sleep(0.3)
    return out


def files_in(cat):
    r = json.loads(get(API_C, data=urllib.parse.urlencode(
        {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": "Category:" + cat,
         "gcmtype": "file", "gcmlimit": 200, "prop": "imageinfo", "iiprop": "url|mime|size",
         "iiurlwidth": 500}).encode()))
    out = []
    for p in r.get("query", {}).get("pages", {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") != "image/jpeg" or not ii.get("thumburl"):
            continue
        if min(ii.get("width", 0), ii.get("height", 0)) < 600:
            continue
        out.append((p["title"][5:], ii["thumburl"]))
    return out


def main(n_items=150, per=6, min_sl=6):
    items = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
    excl = {i["file"] for i in items}
    for t in ("test.json", "depthtest.json"):
        p = os.path.join(OUT, t)
        if os.path.isfile(p):
            excl |= {x["file"] for x in json.load(open(p, encoding="utf-8"))}
    byq = {}
    for i in items:
        byq.setdefault(i["q"], i)
    pop = popularity(list(byq))
    cand = [q for q in byq if pop[q]["cat"] and pop[q]["sitelinks"] >= min_sl
            and not any(w in head(byq[q]["desc"]) for w in AREA)
            and not any(w in (byq[q]["desc"] or "").lower() for w in NOT_PLACE)]
    cand.sort(key=lambda q: -pop[q]["sitelinks"])
    cand = cand[:n_items]
    print(f"υποψήφια {len(cand)} (sitelinks >= {min_sl}, όχι περιοχές)", flush=True)
    extra, used = [], set()
    for k, q in enumerate(cand):
        it = byq[q]
        try:
            fs = [(f, u) for f, u in members(pop[q]["cat"]) if f not in excl and f not in used and not SKIP.search(f)]
        except Exception as e:  # noqa: BLE001
            print("σφάλμα", q, e)
            continue
        random.Random(q).shuffle(fs)
        got = 0
        for f, u in fs:
            if got >= per:
                break
            h = hashlib.sha1(f.encode("utf-8")).hexdigest()[:16]
            p = os.path.join(RAW, h + ".jpg")
            if not (os.path.isfile(p) and os.path.getsize(p) > 0):
                b = get(u)
                if not b:
                    continue
                with open(p + ".tmp", "wb") as fh:
                    fh.write(b)
                os.replace(p + ".tmp", p)
                time.sleep(0.3)
            used.add(f)
            got += 1
            extra.append(dict(q=q, lon=it["lon"], lat=it["lat"], prop="P373", file=f, el=it["el"], en=it["en"],
                              desc=it["desc"], img=h))
        print(f"{k + 1:3} {q} {it['el'] or it['en']} ({pop[q]['sitelinks']} sl): +{got}", flush=True)
        time.sleep(0.5)
    json.dump(items + extra, open(os.path.join(OUT, "manifest_extra.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"νέες εικόνες {len(extra)}, σύνολο εγγραφών {len(items) + len(extra)}")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:4]]
    main(*a)
