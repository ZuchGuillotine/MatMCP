import asyncio
import json

import httpx

from materials_mcp.server import create_server


def test_stateless_http(store, sid):
    async def exercise():
        app = create_server(store).streamable_http_app(stateless_http=True, json_response=True)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:8000",
                headers={"Accept": "application/json, text/event-stream"},
            ) as client,
        ):

            async def rpc(method, params):
                r = await client.post(
                    "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
                )
                assert r.status_code == 200, r.text
                assert "error" not in r.json(), r.text
                return r.json()["result"]

            init = await rpc(
                "initialize",
                {
                    "clientInfo": {"name": "pytest", "version": "1"},
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                },
            )
            assert init["serverInfo"]["name"] == "Materials MCP"
            tools = await rpc("tools/list", {})
            assert {"search_gnome_candidates", "submit_uma_job", "modify_structure"} <= {
                t["name"] for t in tools["tools"]
            }

            async def tool(name, **kwargs):
                result = await rpc("tools/call", {"name": name, "arguments": kwargs})
                assert not result.get("isError"), result
                return json.loads(result["content"][0]["text"])

            child = await tool(
                "modify_structure",
                structure_id=sid,
                edit={"operation": "vacancy", "index": 2, "expected_element": "Al"},
            )
            info = await tool("inspect_structure", structure_id=child["structure_id"], limit=1)
            assert info["provenance"]["parent"] == sid and info["sites"] == 3
            assert len(info["site_page"]) == 1
            for uri in info["resources"].values():
                out = await rpc("resources/read", {"uri": uri})
                assert out["contents"][0]["text"]
            job = await tool(
                "submit_uma_job", structure_id=sid, spec={"kind": "md", "temp_k": 300, "steps": 2}
            )
            assert (await tool("get_job_status", job_id=job["job_id"]))["state"] == "queued"
            assert (await tool("cancel_job", job_id=job["job_id"]))["state"] == "cancelled"

    asyncio.run(exercise())
