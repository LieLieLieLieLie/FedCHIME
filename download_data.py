"""Downloads the eight raw files into data/raw and verifies their SHA-256 checksums (standard library only).

python download_data.py            download what is missing, then verify everything
python download_data.py --check    verify only

Interrupted downloads are resumed. The files stay under the terms of their providers."""
import hashlib
import os
import sys
import time
import urllib.request

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
ZENODO, GITHUB = "https://zenodo.org/records/{}/files/{}?download=1", "https://raw.githubusercontent.com/{}"
SERIES = "laiguokun/multivariate-time-series-data/7f402f185cc2435b5e66aed13a3b560ed142e023/"
FILES = {   # file name in data/raw: (data set, address, size in bytes, SHA-256)
    "METR-LA.csv": ("METR-LA", ZENODO.format(5146275, "METR-LA.csv"), 72802450,
                    "5fa498de0c90f5ff9b67e7cf9654bec031a803b320a8eb13d48021b9983bec82"),
    "graph_sensor_locations.csv": ("METR-LA", GITHUB.format("liyaguang/DCRNN/82922c830800ca7aeaf53acc412a6d2cf7e56055/data/sensor_graph/graph_sensor_locations.csv"), 6341,
                                   "eb8ea96e07358b45d0e4ba3b89c2673fa20c54af50150249e627389e749ade6f"),
    "PEMS-BAY.csv": ("PEMS-BAY", ZENODO.format(5146275, "PEMS-BAY.csv"), 85718439,
                     "c39dc8f5f3a7f1e9e9deeab1f3fdfa7b87d2b4e45b4075d4c3bd3c62c3051ef2"),
    "PEMS-BAY-META.csv": ("PEMS-BAY", ZENODO.format(5146275, "PEMS-BAY-META.csv"), 43875,
                          "70e20aca2cc019c100eb83e13811845e801aca366051009327f027648f662213"),
    "KnowAir.npy": ("KnowAir", ZENODO.format(23339627, "KnowAir.npy"), 309685376,
                    "380904128cdaba2ae192864c364b0699f5ac711b7c515c3db7d181adad478b1e"),
    "city.txt": ("KnowAir", GITHUB.format("shuowang-ai/PM2.5-GNN/2b246ed2ecfc6b143dcdb852081e0b4a25e4174d/data/city.txt"), 7216,
                 "3c8f77ccf6ea8a74d8c5a78d08b27eee063188dc84c80b0a4409a32004fe4b98"),
    "solar_AL.txt.gz": ("Solar", GITHUB.format(SERIES + "solar-energy/solar_AL.txt.gz"), 8748993,
                        "1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c"),
    "electricity.txt.gz": ("Electricity", GITHUB.format(SERIES + "electricity/electricity.txt.gz"), 17993794,
                           "3c4c069588198c1fcc95cace7bb69c99922129edfd673b7286661dad20badefa"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, path, size, tries=8):
    part = path + ".part"
    for k in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part)
            have = 0
        try:
            if have < size:
                q = urllib.request.Request(url, headers={"User-Agent": "python-urllib", **({"Range": f"bytes={have}-"} if have else {})})
                with urllib.request.urlopen(q, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                    for b in iter(lambda: r.read(1 << 18), b""):
                        f.write(b)
            if os.path.getsize(part) == size:
                os.replace(part, path)
                return
        except OSError as e:
            print(f"  attempt {k + 1}: {e}", flush=True)
        time.sleep(2)
    raise SystemExit(f"{url}: download not complete; run the script again to resume")


def main():
    os.makedirs(RAW, exist_ok=True)
    bad = []
    for name, (_, url, size, digest) in FILES.items():
        path = os.path.join(RAW, name)
        if not os.path.exists(path) and "--check" not in sys.argv:
            print(f"downloading {name} ({size / 1e6:.1f} MB)", flush=True)
            fetch(url, path, size)
        state = "missing" if not os.path.exists(path) else "ok" if sha256(path) == digest else "WRONG CHECKSUM"
        print(f"{name:28s} {state}", flush=True)
        if state != "ok":
            bad.append(name)
    if bad:
        raise SystemExit("not usable: " + ", ".join(bad) + " (delete files with a wrong checksum and run the script again)")


if __name__ == "__main__":
    main()
