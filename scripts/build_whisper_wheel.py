"""Reproducibly build an explicitly versioned faster-whisper GPU dependency variant.

No installs, imports of upstream code, or network requests are performed here. Obtain
upstream explicitly with pip download --only-binary=:all: --no-deps faster-whisper==1.2.1.
All upstream package/code/assets/license bytes remain identical. Only wheel metadata,
dist-info directory/version, audited provenance and regenerated RECORD change.
"""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

UPSTREAM_VERSION = "1.2.1"
LOCAL_VERSION = "1.2.1+yuko.cuda.1"
UPSTREAM_FILENAME = f"faster_whisper-{UPSTREAM_VERSION}-py3-none-any.whl"
UPSTREAM_SHA256 = "79a66ad50688c0b794dd501dc340a736992a6342f7f95e5811be60b5224a26a7"
SOURCE_URL = f"https://pypi.org/project/faster-whisper/{UPSTREAM_VERSION}/#files"
OUTPUT_FILENAME = f"faster_whisper-{LOCAL_VERSION}-py3-none-any.whl"
OLD_INFO = f"faster_whisper-{UPSTREAM_VERSION}.dist-info"
NEW_INFO = f"faster_whisper-{LOCAL_VERSION}.dist-info"
FIXED_TIMESTAMP = (2020, 1, 1, 0, 0, 0)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def record_digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def read_verified_upstream(path):
    raw = path.read_bytes()
    if path.name != UPSTREAM_FILENAME or sha256(raw) != UPSTREAM_SHA256:
        raise ValueError("Upstream filename/SHA256 does not match the explicitly audited 1.2.1 wheel")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Upstream wheel contains duplicate paths")
        for name in names:
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts or "\\" in name:
                raise ValueError("Unsafe upstream wheel path")
        files = {name: archive.read(name) for name in names if not name.endswith("/")}
    rows = list(csv.reader(io.StringIO(files[f"{OLD_INFO}/RECORD"].decode("utf-8"))))
    recorded = set()
    for name, digest, length in rows:
        recorded.add(name)
        if name == f"{OLD_INFO}/RECORD":
            if digest or length:
                raise ValueError("Upstream RECORD self-entry must be unhashed")
        elif name not in files or digest != record_digest(files[name]) or int(length) != len(files[name]):
            raise ValueError(f"Upstream RECORD mismatch: {name}")
    if recorded != set(files):
        raise ValueError("Upstream RECORD does not cover all wheel members")
    return files


def build(upstream_path, output_dir):
    upstream = read_verified_upstream(upstream_path)
    metadata = upstream[f"{OLD_INFO}/METADATA"].decode("utf-8")
    replacements = [(f"Version: {UPSTREAM_VERSION}\n", f"Version: {LOCAL_VERSION}\n"),
                    ("Requires-Dist: onnxruntime<2,>=1.14\n", "Requires-Dist: onnxruntime-gpu==1.24.4\n")]
    for old, new in replacements:
        if metadata.count(old) != 1:
            raise ValueError(f"Expected exactly one upstream metadata line {old.strip()!r}")
        metadata = metadata.replace(old, new, 1)
    # A real derivative version/dependency declaration, not an onnxruntime dummy
    # distribution or an in-place modification to installed .dist-info metadata.
    metadata = metadata.replace("\n\n", "\nX-Yuko-Variant: CUDA12/cuDNN9 dependency-only redistribution; upstream package bytes unchanged\n\n", 1)
    files = {}
    for name, data in upstream.items():
        if name == f"{OLD_INFO}/RECORD":
            continue
        renamed = name.replace(OLD_INFO + "/", NEW_INFO + "/", 1) if name.startswith(OLD_INFO + "/") else name
        files[renamed] = metadata.encode("utf-8") if name == f"{OLD_INFO}/METADATA" else data
    package_files = {name: sha256(data) for name, data in upstream.items() if name.startswith("faster_whisper/")}
    provenance = {"schema_version": 1, "distribution": "faster-whisper", "local_version": LOCAL_VERSION,
                  "upstream_version": UPSTREAM_VERSION, "upstream_filename": UPSTREAM_FILENAME,
                  "upstream_sha256": UPSTREAM_SHA256, "upstream_source": SOURCE_URL,
                  "patch": {"Version": {"before": UPSTREAM_VERSION, "after": LOCAL_VERSION},
                            "Requires-Dist": {"before": "onnxruntime<2,>=1.14", "after": "onnxruntime-gpu==1.24.4"}},
                  "package_files_sha256": package_files,
                  "runtime_dunder_version": UPSTREAM_VERSION,
                  "runtime_dunder_version_note": "Package source is deliberately byte-identical; importlib.metadata reports the declared derivative distribution version.",
                  "license": "MIT; original LICENSE bytes preserved", "upstream_record_verified": True,
                  "builder": "scripts/build_gpu_whisper_wheel.py", "reproducibility": "sorted ZIP_STORED entries; timestamp 2020-01-01; fixed permissions; no host/date metadata"}
    files[f"{NEW_INFO}/YUKO_PROVENANCE.json"] = (json.dumps(provenance, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    record_path = f"{NEW_INFO}/RECORD"
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    for name in sorted(files):
        writer.writerow((name, record_digest(files[name]), len(files[name])))
    writer.writerow((record_path, "", ""))
    files[record_path] = stream.getvalue().encode()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / OUTPUT_FILENAME
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIMESTAMP)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, files[name])
    with zipfile.ZipFile(output) as archive:
        for name, digest in package_files.items():
            if sha256(archive.read(name)) != digest:
                raise RuntimeError("Generated wheel changed upstream package bytes")
        if archive.read(f"{NEW_INFO}/LICENSE") != upstream[f"{OLD_INFO}/LICENSE"]:
            raise RuntimeError("Generated wheel changed upstream license")
    external = {**provenance, "wheel_filename": output.name, "wheel_sha256": sha256(output.read_bytes()),
                "wheel_size_bytes": output.stat().st_size, "package_files_byte_identical": True,
                "license_byte_identical": True}
    (output_dir / "provenance.json").write_text(json.dumps(external, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: external[key] for key in ("local_version", "upstream_sha256", "wheel_filename", "wheel_sha256", "wheel_size_bytes", "package_files_byte_identical")}, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path(".yuko/gpu-validation/upstream-wheels") / UPSTREAM_FILENAME)
    parser.add_argument("--output-dir", type=Path, default=Path("vendor/wheels"))
    args = parser.parse_args()
    build(args.upstream.resolve(), args.output_dir.resolve())
