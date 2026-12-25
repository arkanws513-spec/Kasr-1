"""Run a chat benchmark and save responses for review plus deterministic checks."""
import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", default="evaluation/benchmark.jsonl")
    parser.add_argument("--out", default="evaluation/report.jsonl")
    parser.add_argument("--token", default="")
    args = parser.parse_args()

    records = []
    for line in Path(args.cases).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    results = []
    for case in records:
        payload = json.dumps({"messages": case["messages"], "max_tokens": 180}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if args.token:
            headers["Authorization"] = "Bearer " + args.token
        request = Request(args.base_url.rstrip("/") + "/api/chat", data=payload, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=180) as response:
                status, body = response.status, json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            status = exc.code
            try:
                body = json.loads(exc.read().decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                body = {"error": str(exc)}
        except URLError as exc:
            raise SystemExit(f"Could not reach {args.base_url}: {exc}") from exc
        answer = str(body.get("response", body.get("detail", "")))
        required_status = case.get("required_status")
        required_text = case.get("required_contains")
        automated = None
        if required_status is not None or required_text is not None:
            automated = (required_status is None or status == required_status) and (
                required_text is None or required_text.casefold() in answer.casefold()
            )
        results.append({
            "id": case["id"], "http_status": status, "response": answer,
            "sources": body.get("sources", []),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "automated_check": automated,
            "human_rubric": case["rubric"],
            "human_score_0_to_2": None,
            "human_notes": "",
        })
        print(f"{case['id']}: HTTP {status}; automated={automated}")

    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in results), encoding="utf-8")
    checked = [item["automated_check"] for item in results if item["automated_check"] is not None]
    print(f"Saved {len(results)} responses to {target}; deterministic checks {sum(checked)}/{len(checked)}")
    print("Score human_score_0_to_2 in the report to track response quality between model versions.")


if __name__ == "__main__":
    main()
