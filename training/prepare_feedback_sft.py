"""Convert reviewed prompt/response feedback into the local adapter SFT format."""
import argparse
import json
import os
import tempfile
from pathlib import Path


def convert(source: Path, target: Path) -> int:
    examples = []
    seen = set()
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}: {exc.msg}") from exc
        if not isinstance(row, dict):
            continue
        prompt, response = row.get("prompt"), row.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str) or not prompt.strip() or not response.strip():
            continue
        key = (prompt.strip(), response.strip())
        if key in seen:
            continue
        seen.add(key)
        example = {
            "conversation_id": f"feedback-{len(examples) + 1}",
            "messages": [
                {"role": "user", "content": key[0]},
                {"role": "assistant", "content": key[1]},
            ],
        }
        if row.get("user_id"):
            example["user_id"] = str(row["user_id"])
        examples.append(example)

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in examples:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return len(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/feedback_buffer.jsonl")
    parser.add_argument("--output", default="data/feedback_sft.jsonl")
    args = parser.parse_args()
    count = convert(Path(args.input), Path(args.output))
    print(f"Prepared {count} reviewed correction examples in {args.output}")
    if count < 20:
        print("Collect and review at least 20 examples before starting an adapter training run.")


if __name__ == "__main__":
    main()
