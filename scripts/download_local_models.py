"""Download public, licensed model files once for offline local use; no HF token is required."""
import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


ROOT = Path(__file__).resolve().parents[2] / "hf-models"


def download_qwen(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "Qwen/Qwen3-4B",
        local_dir=str(destination),
        allow_patterns=["config.json", "generation_config.json", "tokenizer.json",
                        "tokenizer_config.json", "vocab.json", "merges.txt",
                        "special_tokens_map.json", "LICENSE", "README.md"],
    )
    gguf = hf_hub_download(
        "Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", local_dir=str(destination)
    )
    return {"repo": "Qwen/Qwen3-4B-GGUF", "file": str(Path(gguf)),
            "bytes": Path(gguf).stat().st_size}


def download_embeddings(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "intfloat/multilingual-e5-small",
        local_dir=str(destination),
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json",
                        "sentencepiece.bpe.model", "modules.json", "sentence_bert_config.json",
                        "1_Pooling/config.json", "README.md"],
    )
    weights = destination / "model.safetensors"
    return {"repo": "intfloat/multilingual-e5-small", "directory": str(destination),
            "bytes": weights.stat().st_size if weights.exists() else 0}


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
