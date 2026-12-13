"""Deterministic OpenAI-compatible Mock SSE Server (T01)."""

from __future__ import annotations

from types import TracebackType

from infer_bench.schemas import MockConfig


class MockSSEServer:
    """Async local mock server implementing POST /v1/chat/completions with SSE streaming."""

    def __init__(self, config: MockConfig) -> None:
        self.config = config
        raise NotImplementedError("T01: implement MockSSEServer.__init__")

    @property
    def base_url(self) -> str:
        raise NotImplementedError("T01: implement MockSSEServer.base_url")

    @property
    def stats(self) -> dict[str, int]:
        raise NotImplementedError("T01: implement MockSSEServer.stats")

    async def start(self) -> None:
        raise NotImplementedError("T01: implement MockSSEServer.start")

    async def stop(self) -> None:
        raise NotImplementedError("T01: implement MockSSEServer.stop")

    async def __aenter__(self) -> MockSSEServer:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()
