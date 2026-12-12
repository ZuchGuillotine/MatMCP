"""Optional live contract check on public data only. Run with python tests/probe_providers.py."""

import asyncio
import tempfile
from pathlib import Path

from materials_mcp.gnome import PROFILES, search
from materials_mcp.models import Search
from materials_mcp.store import Store


async def probe():
    with tempfile.TemporaryDirectory() as temp:
        result = await search(
            Store(Path(temp)),
            Search(
                limit=3,
                bandgap_range=(1.8, 4.5),
                max_decomposition_ev_per_atom=0.02,
                cross_check_mp=True,
            ),
        )
        print(result["filter"])
        print("Accepted", len(result["candidates"]), "rejected", len(result["rejected"]))
        if not result["candidates"]:
            raise RuntimeError("No ordered structures accepted, check GNoME contract")
        print("Materials Project status", result["materials_project"]["status"])
        if result["materials_project"]["status"] != "formula_only":
            raise RuntimeError("MP did not return an OPTIMADE collection")
        for name in ("refractory", "oxide_coating"):
            query = Search(**PROFILES[name]["query"], limit=2)
            page = await search(Store(Path(temp)), query)
            print(name, "accepted", len(page["candidates"]), "rejected", len(page["rejected"]))
            if not page["candidates"]:
                raise RuntimeError(f"Review the {name} query and provider fields")


if __name__ == "__main__":
    asyncio.run(probe())
