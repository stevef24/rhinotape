r"""Record and replay a two-turn OpenAI Agents SDK run without keys or network access.

From the repository root:
    uv run --python 3.12 --with 'openai-agents==0.30.0' --with 'openai==3.76.1' \
        python examples/offline_openai_agents.py

Rhinotape replays the model responses. The SDK still runs the local tool on each pass.
"""

import asyncio
import json

import httpx
from agents import Agent, OpenAIChatCompletionsModel, RunConfig, Runner, function_tool
from openai import AsyncOpenAI

from rhinotape import MemoryCassetteStore, TapeConfig, TapeMode, make_async_httpx_client


async def run_agent(config: TapeConfig, mode: TapeMode) -> str:
    lookups: list[str] = []
    upstream_calls = 0

    @function_tool
    def stock(sku: str) -> str:
        """Return the number of units in stock for a SKU."""
        lookups.append(sku)
        return {"A7": "12"}[sku]

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        if mode is TapeMode.REPLAY:
            raise RuntimeError("Replay reached the mock upstream")

        body = json.loads(request.content)
        if upstream_calls == 1:
            tool_call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "stock", "arguments": '{"sku":"A7"}'},
            }
            message = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
            finish_reason = "tool_calls"
        else:
            result = body["messages"][-1]
            if result != {"role": "tool", "tool_call_id": "call_1", "content": "12"}:
                raise RuntimeError(f"Unexpected tool result: {result!r}")
            message = {"role": "assistant", "content": "12 in stock"}
            finish_reason = "stop"

        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{upstream_calls}",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            },
        )

    upstream = httpx.MockTransport(respond)
    async with (
        config.session("stock", mode=mode) as tape,
        make_async_httpx_client(tape, upstream=upstream, trust_env=False) as http,
    ):
        client = AsyncOpenAI(
            api_key="offline",
            # Avoid the SDK's per-run prompt cache key on the OpenAI hostname.
            base_url="https://example.invalid/v1",
            max_retries=0,
            # OpenAI 3.76.1 accepts httpx at runtime but annotates only httpx2.
            http_client=http,  # type: ignore[arg-type]
        )
        agent = Agent(
            name="Inventory",
            model=OpenAIChatCompletionsModel("stock-demo", client),
            tools=[stock],
        )
        run = await Runner.run(
            agent, "How many A7?", max_turns=2, run_config=RunConfig(tracing_disabled=True)
        )
        tape.assert_call_count(2)
        tape.assert_tool_sequence(["stock"])
        tape.assert_tool_args("stock", {"sku": "A7"}, exact=True)
        tape.assert_no_unused_interactions()

    expected_calls = 2 if mode is TapeMode.RECORD else 0
    if lookups != ["A7"] or upstream_calls != expected_calls:
        raise RuntimeError(f"{mode.value}: {lookups=}, {upstream_calls=}")
    return run.final_output_as(str)


async def main() -> None:
    config = TapeConfig(
        store=MemoryCassetteStore(),
        patch_httpx=False,
        patch_requests=False,
        patch_aiohttp=False,
    )
    recorded = await run_agent(config, TapeMode.RECORD)
    replayed = await run_agent(config, TapeMode.REPLAY)
    if recorded != "12 in stock" or replayed != recorded:
        raise RuntimeError(f"Unexpected outputs: {recorded!r}, {replayed!r}")
    print(f"Offline replay: {replayed}")


if __name__ == "__main__":
    asyncio.run(main())
