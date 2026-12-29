"""Usage: python -m e2e.load http://vllm:8000 8 30"""

import json
import sys
import threading
import time
import urllib.request

PROMPT_TOKENS = 1_000
OUTPUT_TOKENS = 20


def main(base: str, per_second: float, seconds: float) -> None:
    body = json.dumps({"model": "fake", "prompt": [1] * PROMPT_TOKENS, "max_tokens": OUTPUT_TOKENS}).encode()
    latencies: list[float] = []

    def send() -> None:
        request = urllib.request.Request(f"{base}/v1/completions", body, {"Content-Type": "application/json"})
        began = time.monotonic()
        with urllib.request.urlopen(request, timeout=300) as response:
            response.read()
        latencies.append(time.monotonic() - began)

    threads = [threading.Thread(target=send) for _ in range(int(per_second * seconds))]
    for thread in threads:
        thread.start()
        time.sleep(1 / per_second)
    for thread in threads:
        thread.join()
    print(f"{len(latencies)} of {len(threads)} requests answered, the slowest after {max(latencies):.0f} s")
    sys.exit(len(latencies) != len(threads))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
