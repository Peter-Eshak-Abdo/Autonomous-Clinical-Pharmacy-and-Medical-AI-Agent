"""MCPHub — connects the agent to the 3 FastMCP servers through langchain-mcp-adapters.

A MultiServerMCPClient holds the server connection specs; one persistent stdio session per
server is opened (AsyncExitStack) so tools do not spawn a new process for every call.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import sys
import time
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from backend.config import ROOT

log = logging.getLogger("medguard.mcp")

SERVER_MODULES = {
    "openfda_rxnorm": "mcp_servers.openfda_rxnorm_server",
    "clinical_calculators": "mcp_servers.clinical_calculators_server",
    "clinic_ehr_pharmacy": "mcp_servers.clinic_ehr_pharmacy_server",
}
SERVER_DESCRIPTIONS = {
    "openfda_rxnorm": "Live OpenFDA drug labels, FAERS adverse events, recalls + NIH RxNorm normalisation (SQLite cache)",
    "clinical_calculators": "Cockcroft-Gault CrCl, paediatric mg/kg dosing, BMI/BSA, SQLite drug-interaction database",
    "clinic_ehr_pharmacy": "SQLite clinic EHR (patients, labs, allergies, meds) + pharmacy formulary, audits, interventions",
}


def mcp_transport_mode() -> str:
    """Return 'in_memory' or 'stdio'. Defaults to 'in_memory' on Render to save RAM."""
    mode = os.getenv("MCP_TRANSPORT", "auto").strip().lower()
    if mode in ("in_memory", "in-memory", "memory"):
        return "in_memory"
    if mode == "stdio":
        return "stdio"
    is_render = os.getenv("RENDER", "").lower() in ("1", "true", "yes") or bool(os.getenv("RENDER_SERVICE_ID"))
    return "in_memory" if is_render else "stdio"


def server_connections() -> dict[str, dict[str, Any]]:
    env = {"PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}

    for k in ("MEDGUARD_DATA_DIR", "MEDGUARD_CLINIC_DB", "MEDGUARD_API_CACHE_DB", "OPENFDA_API_KEY", "API_CACHE_TTL_SECONDS",
              "HTTPS_PROXY", "https_proxy", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE"):
        if os.getenv(k):
            env[k] = os.environ[k]
    return {
        name: {"transport": "stdio", "command": sys.executable, "args": ["-m", module], "cwd": str(ROOT), "env": env}
        for name, module in SERVER_MODULES.items()
    }


def parse_tool_output(raw: Any) -> Any:
    """Convert MCP tool output (str / content blocks / tuple) to a Python object (usually a dict)."""
    if isinstance(raw, tuple) and raw:
        raw = raw[0]
    if isinstance(raw, list):
        texts = [b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b)) for b in raw]
        raw = "".join(texts)
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"ok": False, "error": raw} if raw.lower().startswith("error") else {"ok": True, "text": raw}
    return raw


class MCPHub:
    def __init__(self, transport: str | None = None) -> None:
        self.transport = transport or mcp_transport_mode()
        self.client = MultiServerMCPClient(server_connections()) if self.transport == "stdio" else None
        self._owner: asyncio.Task | None = None
        self._stop_event: asyncio.Event | None = None
        self.sessions: dict[str, Any] = {}
        self.tools: dict[str, list[BaseTool]] = {}
        self.tool_index: dict[str, tuple[str, BaseTool]] = {}
        self.status: dict[str, str] = {name: "disconnected" for name in SERVER_MODULES}
        self.errors: dict[str, str] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def start(self) -> "MCPHub":
        """Open one persistent MCP session per server (stdio subprocess or in-memory FastMCP client).

        Sessions are owned by a dedicated background task (anyio cancel scopes must be entered and exited
        in the same task), so start()/stop() can be called from different tasks (FastAPI lifespan, pytest).
        """
        ready = asyncio.Event()
        self._stop_event = asyncio.Event()

        async def owner() -> None:
            from fastmcp import Client

            async with AsyncExitStack() as stack:
                for name in SERVER_MODULES:
                    try:
                        if self.transport == "in_memory":
                            mod = importlib.import_module(SERVER_MODULES[name])
                            client = await asyncio.wait_for(stack.enter_async_context(Client(mod.mcp)), timeout=60)
                            session = client.session
                        else:
                            assert self.client is not None
                            session = await asyncio.wait_for(stack.enter_async_context(self.client.session(name)), timeout=60)
                        tools = await load_mcp_tools(session, server_name=name)
                        self.sessions[name] = session
                        self.tools[name] = tools
                        self._locks[name] = asyncio.Lock()
                        for t in tools:
                            self.tool_index[t.name] = (name, t)
                        self.status[name] = "connected"
                        log.info("MCP server %s connected (%s) with %d tools", name, self.transport, len(tools))
                    except Exception as exc:  # noqa: BLE001
                        self.status[name] = "error"
                        self.errors[name] = f"{type(exc).__name__}: {exc}"
                        log.error("MCP server %s failed to start: %s", name, exc)
                ready.set()
                await self._stop_event.wait()
            self.sessions.clear()

        self._owner = asyncio.create_task(owner())
        waiter = asyncio.create_task(ready.wait())
        await asyncio.wait({waiter, self._owner}, return_when=asyncio.FIRST_COMPLETED)
        if not ready.is_set():
            waiter.cancel()
            exc = self._owner.exception()
            raise RuntimeError(f"MCP hub failed to start: {exc}")
        return self

    async def stop(self) -> None:
        if getattr(self, "_owner", None) is None:
            return
        self._stop_event.set()
        try:
            await asyncio.wait_for(self._owner, timeout=30)
        except Exception as exc:  # noqa: BLE001
            log.warning("error closing MCP sessions: %s", exc)
        self._owner = None
        self.status = {name: "disconnected" for name in SERVER_MODULES}

    async def __aenter__(self) -> "MCPHub":
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.stop()

    def all_tools(self) -> list[BaseTool]:
        return [t for ts in self.tools.values() for t in ts]

    def server_of(self, tool_name: str) -> str | None:
        entry = self.tool_index.get(tool_name)
        return entry[0] if entry else None

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Invoke a tool by name; never raises. Returns {server, tool, args, ok, output, latency_ms}."""
        start = time.perf_counter()
        server = self.server_of(tool_name)
        if server is None:
            return {"server": None, "tool": tool_name, "args": args, "ok": False,
                    "output": {"ok": False, "error": f"unknown or unavailable tool '{tool_name}'"}, "latency_ms": 0}
        session = self.sessions[server]
        try:
            async with self._locks[server]:
                result = await asyncio.wait_for(session.call_tool(tool_name, args), timeout=90)
            if result.isError:
                text = "".join(getattr(c, "text", "") for c in result.content)
                output: Any = {"ok": False, "error": text or "tool error"}
            elif getattr(result, "structuredContent", None):
                sc = result.structuredContent
                output = sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
            else:
                output = parse_tool_output([{"text": getattr(c, "text", "")} for c in result.content])
        except Exception as exc:  # noqa: BLE001
            output = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        ok = bool(isinstance(output, dict) and output.get("ok", True))
        return {"server": server, "tool": tool_name, "args": args, "ok": ok, "output": output,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1)}

    def describe(self) -> list[dict[str, Any]]:
        out = []
        for name in SERVER_MODULES:
            tools = []
            for t in self.tools.get(name, []):
                schema = t.args_schema if isinstance(t.args_schema, dict) else (
                    t.args_schema.model_json_schema() if t.args_schema is not None else {})
                tools.append({"name": t.name, "description": t.description, "input_schema": schema})
            out.append({"name": name, "status": self.status.get(name), "error": self.errors.get(name),
                        "description": SERVER_DESCRIPTIONS[name], "transport": self.transport,
                        "command": f"python -m {SERVER_MODULES[name]}", "tools": tools})
        return out
