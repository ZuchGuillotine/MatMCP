"""Run a local MCP client session against an isolated store without downloads or job submission."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from materials_mcp.server import create_server, import_structure
from materials_mcp.store import Store


async def demo(directory: Path) -> dict:
    store = Store(directory)
    parent = import_structure(store, Path(__file__).with_name("al-fcc.json"), "json")
    mcp = create_server(store)

    async def call(tool, **params):
        result = await mcp.call_tool(tool, params)
        if result.is_error:
            raise ValueError(result.content[0].text)
        return result.structured_content

    bulk = await call(
        "modify_structure",
        structure_id=parent["structure_id"],
        edit={"operation": "supercell", "repeat": [2, 2, 2]},
    )
    info = await call("inspect_structure", structure_id=bulk["structure_id"], limit=1)
    site = info["site_page"][0]
    vacancy = await call(
        "modify_structure",
        structure_id=bulk["structure_id"],
        edit={"operation": "vacancy", "index": site["index"], "expected_element": site["element"]},
    )
    sweep = await call(
        "thermal_expansion_sweep",
        structure_id=bulk["structure_id"],
        plan={
            "temperatures_k": [300, 450, 600],
            "pressure_gpa": 0,
            "steps": 10000,
            "equilibration_steps": 3000,
        },
    )
    return {
        "scope": "Temporary example. No simulation has run.",
        "control_sites": bulk["sites"],
        "vacancy_sites": vacancy["sites"],
        "planned_npt_runs": sweep["runs"],
        "atom_steps": sweep["max_atom_steps"],
        "jobs_submitted": len(sweep["job_ids"]),
    }


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(asyncio.run(demo(Path(directory))), indent=2))
