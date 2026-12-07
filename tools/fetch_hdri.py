"""Downloads the CC0 Poly Haven HDRIs used by the comparisons into assets/hdri/ and checks sha256.

Usage: py -3 tools/fetch_hdri.py
"""

import hashlib
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEST = ROOT / "assets" / "hdri"
FILES = {
    "studio_small_09_2k.hdr": "36724313C0FC66DAB126FF90F081B85A0B1EF47BE65EDA1417BD20B033F0573F",
    "brown_photostudio_02_2k.hdr": "153CA0CB899575C00F5B23065958D250A0F73E8789C8CF5957CCEA313BAF2BB6",
}
URL = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/{}"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = DEST / name
        if not path.exists():
            req = urllib.request.Request(URL.format(name), headers={"User-Agent": "solis-studio"})
            path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
        status = "ok" if digest == sha else f"MISMATCH {digest}"
        print(name, status)


if __name__ == "__main__":
    main()
