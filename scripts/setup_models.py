"""Explicit, resumable model installation. Never called by application startup.

Run: .venv/Scripts/python scripts/setup_models.py --models all
Artifacts live only under data/models. No source media is opened.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

SILERO_REV = "6478567951ae5c9979ad7b234185b5515f4be7a1"  # official v5.1.2
WESPEAKER_REV = "9fecd6cb4f47475d01761d87c826298dff4ef18c"  # docs/infer_onnx provenance
WHISPER_REV = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
WHISPER_REPO = "Systran/faster-whisper-large-v3"
# Fixed hashes filled from the first official downloads; setup checks these in addition to manifest.
PINNED_HASHES = {
    "silero/silero_vad.onnx": "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
    "speaker/voxblink2_samresnet34.onnx": "1564bb8490c7f7759e293bbc2b2d326b5dc2b79f24e47a0d57f4a24064a58ad9",
    "whisper-large-v3/config.json": "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
    "whisper-large-v3/model.bin": "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1",
    "whisper-large-v3/preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "whisper-large-v3/tokenizer.json": "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
    "whisper-large-v3/vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Yuko-local-setup/1"}), timeout=60) as response:
        return json.load(response)


def download(url, target, expected=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        digest = sha256(target)
        if expected and digest != expected:
            raise RuntimeError(f"Checksum mismatch for {target}; move corrupt file aside explicitly")
        return digest
    temporary = target.with_name(target.name + ".part")
    offset = temporary.stat().st_size if temporary.exists() else 0
    headers = {"User-Agent": "Yuko-local-setup/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        append = offset and response.status == 206
        print(f"Downloading {target.name} (resume={bool(append)})", flush=True)
        with temporary.open("ab" if append else "wb") as out:
            while chunk := response.read(4 * 1024 * 1024):
                out.write(chunk)
    digest = sha256(temporary)
    if expected and digest != expected:
        raise RuntimeError(f"Checksum mismatch for {target}: {digest} != {expected}")
    os.replace(temporary, target)
    return digest


def setup(model_dir, selected):
    root = Path(model_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema": 1, "models": {}}

    def save():
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, manifest_path)

    def install(name, revision, files):
        records = []
        old = {x["path"]: x["sha256"] for x in manifest["models"].get(name, {}).get("files", [])}
        for relative, url, upstream_hash in files:
            expected = PINNED_HASHES.get(relative) or upstream_hash or old.get(relative)
            digest = download(url, root / relative, expected)
            records.append({"path": relative, "sha256": digest, "size": (root / relative).stat().st_size,
                            "url": url.split("?Expires=")[0]})
            print(f"{relative} sha256={digest}", flush=True)
        manifest["models"][name] = {"revision": revision, "files": records}
        save()

    if "silero" in selected:
        relative = "silero/silero_vad.onnx"
        install("silero", SILERO_REV, [(relative, f"https://raw.githubusercontent.com/snakers4/silero-vad/{SILERO_REV}/src/silero_vad/data/silero_vad.onnx", None)])
    if "speaker" in selected:
        # This endpoint is the documented official WeSpeaker Hub route, not a third-party mirror.
        metadata = get_json("https://www.modelscope.cn/api/v1/datasets/wenet/wespeaker_pretrained_models/oss/tree")
        artifact = next(item for item in metadata["Data"] if item["Key"] == "voxblink2_samresnet34.onnx")
        install("speaker", f"official-modelscope:mtime={artifact['LastModified']};docs={WESPEAKER_REV}",
                [("speaker/voxblink2_samresnet34.onnx", artifact["Url"], None)])
    if "whisper" in selected:
        tree = get_json(f"https://huggingface.co/api/models/{WHISPER_REPO}/tree/{WHISPER_REV}")
        needed = {"config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"}
        files = [(f"whisper-large-v3/{item['path']}", f"https://huggingface.co/{WHISPER_REPO}/resolve/{WHISPER_REV}/{item['path']}",
                  item.get("lfs", {}).get("oid")) for item in tree if item["path"] in needed]
        if len(files) != len(needed):
            raise RuntimeError("Official repository missing required local-only ASR files")
        install("whisper", WHISPER_REV, files)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="data/models")
    parser.add_argument("--models", nargs="+", choices=["all", "silero", "speaker", "whisper"], default=["all"])
    args = parser.parse_args()
    selected = {"silero", "speaker", "whisper"} if "all" in args.models else set(args.models)
    try:
        setup(args.model_dir, selected)
    except Exception as exc:
        print(f"Setup failed (no fallback): {exc}", file=sys.stderr)
        sys.exit(1)
