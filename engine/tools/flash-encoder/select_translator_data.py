"""Select a reproducible, album-balanced set of real-audio training windows."""
import argparse
import hashlib
import json
from pathlib import Path

EXCLUDED = {"_mm3-cache", "_simpletuner-lm"}


def rank(seed, value):
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()


def select(root, seed, target, excluded_paths=(), excluded_albums=()):
    excluded_paths = {str(path).casefold() for path in excluded_paths}
    excluded_albums = EXCLUDED | {str(name).casefold() for name in excluded_albums}
    albums = []
    for album in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
        if not album.is_dir() or album.name.casefold() in excluded_albums:
            continue
        metadata = album / "dataset.json"
        if not metadata.is_file():
            continue
        data = json.loads(metadata.read_text(encoding="utf-8-sig"))
        candidates = []
        for sample in data.get("samples", []):
            duration = float(sample.get("duration") or 0)
            path = Path(sample.get("audio_path") or "")
            if (not sample.get("excluded") and duration >= 60 and path.is_file()
                    and path.parent.resolve() == album.resolve() and str(path).casefold() not in excluded_paths):
                candidates.append((path, duration))
        candidates.sort(key=lambda item: rank(seed, str(item[0]).casefold()))
        if candidates:
            albums.append((album.name, candidates))
    # Round-robin two first, then a third in seeded album order. This keeps
    # coverage when an album has fewer than three usable tracks.
    albums.sort(key=lambda item: rank(seed, item[0].casefold()))
    rows = []
    for index in range(3):
        for name, candidates in albums:
            if index < len(candidates) and (index < 2 or len(rows) < target):
                path, duration = candidates[index]
                key = hashlib.sha256(str(path).casefold().encode("utf-8")).hexdigest()[:20]
                rows.append({"id": key, "album": name, "audio": str(path),
                             "start": (duration - 60) / 2, "seconds": 60})
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate selected audio paths")
    return rows, len(albums)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1591)
    p.add_argument("--target", type=int, default=1000)
    p.add_argument("--exclude", type=Path, help="JSON array of unusable source paths")
    p.add_argument("--exclude-albums", type=Path, required=True, help="JSON array of held-out album folder names")
    a = p.parse_args()
    if a.target < 1:
        p.error("target must be positive")
    excluded = json.loads(a.exclude.read_text(encoding="utf-8-sig")) if a.exclude else []
    if not isinstance(excluded, list) or any(not isinstance(item, str) for item in excluded):
        p.error("exclude must be a JSON array of paths")
    heldout = json.loads(a.exclude_albums.read_text(encoding="utf-8-sig"))
    if not isinstance(heldout, list) or not heldout or any(not isinstance(item, str) or not item for item in heldout):
        p.error("exclude-albums must be a nonempty JSON array of folder names")
    rows, albums = select(a.datasets, a.seed, a.target, excluded, heldout)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} windows from {albums} albums; seed={a.seed}; output={a.out}")


if __name__ == "__main__":
    main()
