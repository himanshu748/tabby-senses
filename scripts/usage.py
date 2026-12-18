"""Log the TabPFN API usage counter (no tokens spent)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, default=Path("results/usage_snapshots.jsonl"))
    args = ap.parse_args()
    import tabpfn_client
    from tabpfn_client.client import ServiceClient

    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    r = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
    row = {"label": args.label, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "usage": r if isinstance(r, dict) else str(r)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
