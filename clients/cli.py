import argparse
import base64
import json
import os
import sys
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume skill extractor CLI")
    parser.add_argument("path", type=Path, help="Path to .txt or .pdf resume")
    parser.add_argument(
        "--url",
        default=os.environ.get("PREDICT_URL", "http://127.0.0.1:8000"),
        help="Base URL of the predict service",
    )
    args = parser.parse_args()

    data = args.path.read_bytes()
    if args.path.suffix.lower() == ".pdf":
        payload = {"resume_pdf_b64": base64.b64encode(data).decode()}
    else:
        payload = {"resume_text": data.decode("utf-8", errors="replace")}

    url = f"{args.url.rstrip('/')}/predict"
    response = httpx.post(url, json=payload, timeout=600.0)
    print(json.dumps(response.json(), indent=2))
    sys.exit(0 if response.is_success else 1)


if __name__ == "__main__":
    main()
