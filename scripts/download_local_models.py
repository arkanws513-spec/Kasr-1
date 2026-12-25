"""Download public model assets for offline local use; no HF token is required."""
import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[2] / "hf-models"
RELEASE_BASE = (
    "https://github.com/arkanws513-spec/Kasr-1/releases/download/"
    "kaser-qwen3-4b-q4-k-m"
)
QWEN_FILE = "Qwen3-4B-Q4_K_M.gguf"
QWEN_PARTS = ["qwen3-4b-q4km.part-00", "qwen3-4b-q4km.part-01"]
CHECKSUM_FILE = "SHA256SUMS"


def _download_url(url: str, target: Path, *, attempts: int = 4) -> None:
    """Download or resume a public file with retries."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        offset = target.stat().st_size if target.exists() else 0
        headers = {"User-Agent": "Kaser-1-model-fetch/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=90) as response:
                append = offset > 0 and response.status == 206
                mode = "ab" if append else "wb"
                with target.open(mode) as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
            return
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            if attempt + 1 == attempts:
                raise RuntimeError(f"Could not download {url}: {exc}") from exc
            time.sleep(min(2 ** attempt, 8))


def _read_checksums(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            result[parts[1].lstrip("*")] = parts[0].lower()
    if not result:
        raise ValueError(f"No SHA-256 entries found in {path}")
    return result


def _verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path.name}; remove it and retry")


def download_qwen(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "Qwen/Qwen3-4B",
        local_dir=str(destination),
        allow_patterns=[
            "config.json", "generation_config.json", "tokenizer.json",
            "tokenizer_config.json", "vocab.json", "merges.txt",
            "special_tokens_map.json", "LICENSE", "README.md",
        ],
    )

    checksum_path = destination / CHECKSUM_FILE
    _download_url(f"{RELEASE_BASE}/{CHECKSUM_FILE}", checksum_path)
    checksums = _read_checksums(checksum_path)
    for part_name in QWEN_PARTS:
        expected = checksums.get(part_name)
        if not expected:
            raise ValueError(f"Release checksum missing for {part_name}")
        part_path = destination / part_name
        if part_path.exists():
            try:
                _verify(part_path, expected)
                continue
            except ValueError:
                part_path.unlink()
        _download_url(f"{RELEASE_BASE}/{part_name}", part_path)
        _verify(part_path, expected)

    output = destination / QWEN_FILE
    expected_model = checksums.get(QWEN_FILE)
    if not expected_model:
        raise ValueError(f"Release checksum missing for {QWEN_FILE}")
    if output.exists():
        try:
            _verify(output, expected_model)
        except ValueError:
            output.unlink()
    if not output.exists():
        fd, temp_name = tempfile.mkstemp(prefix=QWEN_FILE, suffix=".part", dir=destination)
        try:
            with os.fdopen(fd, "wb") as combined:
                for part_name in QWEN_PARTS:
                    with (destination / part_name).open("rb") as part:
                        while True:
                            chunk = part.read(1024 * 1024)
                            if not chunk:
                                break
                            combined.write(chunk)
                combined.flush()
                os.fsync(combined.fileno())
            temp_path = Path(temp_name)
            _verify(temp_path, expected_model)
            os.replace(temp_path, output)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    return {
        "repo": "Qwen/Qwen3-4B-GGUF",
        "file": str(output),
        "bytes": output.stat().st_size,
        "sha256": expected_model,
        "release": RELEASE_BASE,
    }


def download_embeddings(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "intfloat/multilingual-e5-small",
        local_dir=str(destination),
        allow_patterns=[
            "config.json", "model.safetensors", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json",
            "sentencepiece.bpe.model", "modules.json",
            "sentence_bert_config.json", "1_Pooling/config.json", "README.md",
        ],
    )
    weights = destination / "model.safetensors"
    return {
        "repo": "intfloat/multilingual-e5-small",
        "directory": str(destination),
        "bytes": weights.stat().st_size if weights.exists() else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()
    records = {}
    if not args.skip_qwen:
        records["chat"] = download_qwen(args.destination / "qwen3-4b-instruct")
    if not args.skip_embeddings:
        records["embeddings"] = download_embeddings(args.destination / "multilingual-e5-small")
    manifest = args.destination / "kaser-local-models.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
