"""Hash-verified, flat ZIP transfer for the coreference dataset (no models/env)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


DATA_FILES = {"checksums.json", "dataset_statistics.json", "split_manifest.jsonl"} | {
    f"{kind}_{split}.jsonl" for kind in ("coref", "clusters") for split in ("train", "val", "test")}


def verify(directory):
    checksums = json.loads((directory / "checksums.json").read_text(encoding="utf-8"))
    if set(checksums) != DATA_FILES - {"checksums.json"}:
        raise ValueError("Incomplete or unexpected checksum manifest.")
    for filename, expected in checksums.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {filename}.")
    return json.loads((directory / "dataset_statistics.json").read_text(encoding="utf-8"))


def pack(directory, archive):
    stats = verify(directory)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as stream, zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as bundle:
        for filename in sorted(DATA_FILES):
            bundle.write(directory / filename, filename)
    return {"archive": str(archive), "dataset_fingerprint": stats["dataset_fingerprint"]}


def unpack(archive, directory):
    if directory.exists():
        raise FileExistsError("Choose a new dataset directory; no replacement is allowed.")
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if len(entries) != len(DATA_FILES) or {e.filename for e in entries} != DATA_FILES:
            raise ValueError("Archive must contain only the expected flat dataset files.")
        if sum(e.file_size for e in entries) > 1024**3:
            raise ValueError("Archive exceeds the 1 GiB dataset size limit.")
        # Validate all bytes BEFORE creating the target. No extractall/path traversal.
        blobs = {e.filename: bundle.read(e) for e in entries}
    checksums = json.loads(blobs["checksums.json"])
    if set(checksums) != DATA_FILES - {"checksums.json"}:
        raise ValueError("Unexpected checksum manifest.")
    for filename, expected in checksums.items():
        if hashlib.sha256(blobs[filename]).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {filename}.")
    directory.mkdir(parents=True, exist_ok=False)
    for filename, content in blobs.items():
        (directory / filename).write_bytes(content)
    return verify(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "unpack", "verify"))
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.action != "verify" and args.archive is None:
        parser.error("--archive is required for pack/unpack")
    result = (verify(args.dataset_dir) if args.action == "verify" else
              pack(args.dataset_dir, args.archive) if args.action == "pack" else
              unpack(args.archive, args.dataset_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
