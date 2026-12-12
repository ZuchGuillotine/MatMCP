"""Compatibility entry point for local scripts and ASGI servers."""

from materials_mcp.server import create_server, main

if __name__ == "__main__":
    main()
else:
    app = create_server().streamable_http_app(stateless_http=True, json_response=True)
