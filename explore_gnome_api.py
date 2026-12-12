"""Preview the same queries as MCP. Network access requires --fetch."""

import argparse
import asyncio
import json

from materials_mcp.api import build_filter
from materials_mcp.gnome import PROFILES, search
from materials_mcp.models import Search
from materials_mcp.store import Store

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES, nargs="?", default="refractory")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    query = Search(**PROFILES[args.profile]["query"], cross_check_mp=True)
    print(build_filter(query))
    if args.fetch:
        print(json.dumps(asyncio.run(search(Store(), query)), indent=2))
