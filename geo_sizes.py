"""Ύψος θέματος (DepthPro 2 S) για κάθε εικόνα αναφοράς -> <feat>/sizes.json, που το geo_pack.py βάζει στο πακέτο.
1) εστιακή 35 mm από τα EXIF του Commons (commonmetadata, με cache) -> <feat>/f35.json
2) attica-geo sizes <feat> build/wd/raw --f35map <feat>/f35.json
Χρήση: python geo_sizes.py [manifest=build/wd/manifest_extra.json] [feat=build/wd/feat2]
"""
import json
import os
import subprocess
import sys
import time
import urllib.parse

from wd_fetch import get

EXE = os.path.join("geo", "target", "release", "attica-geo.exe")


def f35_map(manifest, feat):
    path = os.path.join(feat, "f35.json")
    out = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    files = {}
    for i in json.load(open(manifest, encoding="utf-8")):
        files.setdefault(i["file"], i["img"])
    todo = [f for f, h in files.items() if h not in out]
    for k in range(0, len(todo), 40):
        part = todo[k:k + 40]
        j = json.loads(get("https://commons.wikimedia.org/w/api.php", data=urllib.parse.urlencode(
            {"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "commonmetadata",
             "titles": "|".join("File:" + f for f in part)}).encode()))
        norm = {n["to"]: n["from"] for n in j["query"].get("normalized", [])}
        for p in j["query"]["pages"].values():
            t = norm.get(p["title"], p["title"])[5:]
            if t not in files:
                continue
            v = None
            for md in (p.get("imageinfo") or [{}])[0].get("commonmetadata", []):
                if md["name"] == "FocalLengthIn35mmFilm":
                    try:
                        v = float(md["value"])
                    except (TypeError, ValueError):
                        pass
            out[files[t]] = v if v and 8 <= v <= 800 else None
        print(f"  EXIF {min(k + 40, len(todo))}/{len(todo)}", flush=True)
        time.sleep(0.5)
    json.dump(out, open(path, "w", encoding="utf-8"))
    print(f"εστιακή από EXIF σε {sum(v is not None for v in out.values())}/{len(out)} εικόνες")
    return path


def main(manifest=os.path.join("build", "wd", "manifest_extra.json"), feat=os.path.join("build", "wd", "feat2")):
    fm = f35_map(manifest, feat)
    subprocess.run([EXE, "sizes", feat, os.path.join("build", "wd", "raw"), "--f35map", fm], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
