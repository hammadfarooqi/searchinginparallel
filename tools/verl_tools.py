from __future__ import annotations

import httpx
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

from tools.retrieval_client import call_retrieval, route_url


class RetrievalTool(BaseTool):
    _client = None

    def __init__(self, config: dict, tool_schema):
        super().__init__(config, tool_schema)
        self.base_url = config.get("base_url", "http://127.0.0.1:8000")
        self.timeout = float(config.get("timeout", 180))
        self.retries = int(config.get("retries", 1))
        self.max_connections = int(config.get("max_connections", 64))

    def _get_client(self):
        if RetrievalTool._client is None:
            RetrievalTool._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=self.max_connections))
        return RetrievalTool._client

    async def execute(self, instance_id, parameters, **kwargs):
        url = route_url(self.base_url, kwargs.get("agent_data"))
        text, hits, ok = await call_retrieval(self._get_client(), url, self.name, parameters,
                                              self.timeout, self.retries)
        return ToolResponse(text=text), 0.0, {"hits": hits, "ok": ok}
