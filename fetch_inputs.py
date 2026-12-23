"""Acquire and verify only the study inputs. All downloads are public."""

import sys, io, zipfile, time, json, hashlib
from pathlib import Path
from urllib.request import Request, urlopen


def fingerprint(name, data):
    if name.endswith(".json"):
        obj = json.loads(data)
        if name == "holidays.json":
            obj = {
                k: sorted(
                    e["date"]
                    for e in obj[k]["events"]
                    if "2021" <= e["date"][:4] <= "2026"
                )
                for k in ("england-and-wales", "scotland")
            }
        else:
            obj = {
                k: obj[k]
                for k in (
                    "hourly",
                    "hourly_units",
                    "latitude",
                    "longitude",
                    "utc_offset_seconds",
                )
            }
        data = json.dumps(obj, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def download(url):
    for attempt in range(3):
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "gb-demand-weather/1.0"}),
                timeout=120,
            ) as response:
                return response.read()
        except OSError as ex:
            if attempt == 2:
                raise RuntimeError(
                    f"Download failed for {url}. Check access or use a verified local snapshot."
                ) from ex
            time.sleep(3 * (attempt + 1))


def verify(offline):
    raw = Path("raw")
    raw.mkdir(exist_ok=True)
    sources = json.loads(Path("sources.json").read_text())
    archives = {}
    for name, entry in sources.items():
        path = raw / name
        if path.exists():
            data = path.read_bytes()
        elif offline:
            raise FileNotFoundError(
                f"{path} is missing. Restore the cache or run online."
            )
        else:
            url = entry["url"]
            print("Fetching", name, flush=True)
            if "member" in entry:
                if url not in archives:
                    try:
                        archives[url] = zipfile.ZipFile(io.BytesIO(download(url)))
                    except zipfile.BadZipFile as ex:
                        raise RuntimeError(
                            "Kaggle did not supply the archive. See README for manual access."
                        ) from ex
                data = archives[url].read(entry["member"])
            else:
                data = download(url)
        if fingerprint(name, data) != entry["sha256"]:
            raise ValueError(
                f"{name} differs from the reference inputs. Retrieve the original snapshot. See README for details."
            )
        if not path.exists():
            path.write_bytes(data)
    print(f"Verified {len(sources)} source files.")


if __name__ == "__main__":
    verify("--offline" in sys.argv)
