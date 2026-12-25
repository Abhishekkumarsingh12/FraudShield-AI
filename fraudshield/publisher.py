"""Send synthetic transactions through the actual authenticated ingestion API."""
from __future__ import annotations
import argparse
import os
import time
from urllib.parse import urlsplit
import httpx
from .live import synthetic_event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Private FraudShield server base URL")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between accepted events")
    parser.add_argument("--scenario", choices=["mixed", "stress"], default="mixed")
    args = parser.parse_args()
    if args.count < 1 or not .5 <= args.interval <= 60:
        parser.error("Count must be positive and interval must be 0.5–60 seconds")
    key = os.getenv("FRAUDSHIELD_INGEST_KEY", "")
    if len(key) < 32:
        parser.error("Set FRAUDSHIELD_INGEST_KEY (at least 32 characters) in the server and publisher environment")
    parsed = urlsplit(args.url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or (parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"})):
        parser.error("Use loopback HTTP or a trusted private HTTPS endpoint; no URL credentials, query or fragment")
    endpoint = args.url.rstrip("/") + "/api/live/ingest"
    with httpx.Client(timeout=15, follow_redirects=False, trust_env=False, headers={"Authorization": "Bearer " + key}) as client:
        for i in range(args.count):
            # Retain the same UUID for retries so timeouts cannot duplicate cases.
            payload = synthetic_event(args.scenario).model_dump(mode="json")
            for attempt in range(3):
                try:
                    response = client.post(endpoint, json=payload)
                    if response.status_code in (200, 201):
                        break
                    if response.status_code not in (429, 502, 503, 504) or attempt == 2:
                        raise SystemExit(f"Ingestion rejected (HTTP {response.status_code}). Check server configuration and logs.")
                except httpx.TransportError as e:
                    if attempt == 2:
                        raise SystemExit(f"Unable to reach ingestion endpoint ({type(e).__name__}). Event may have been accepted before timeout; inspect feed.") from e
                time.sleep(2 ** attempt)
            row = response.json()
            print(f"{i+1:>3} {row['event_id']} {row['band']:<6} risk={row['probability']:.1%} score={row['latency_ms']:.1f}ms replay={row['replayed']}", flush=True)
            if i + 1 < args.count:
                time.sleep(args.interval)


if __name__ == "__main__":
    main()
