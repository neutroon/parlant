# Copyright 2026 Emcie Co Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What an utterance (``Agent.utter``, or an AI-agent event posted with rules) is
written with: the agent's rules that need no model to match, and its retrievers,
the same as a normal turn; but no model-based matching.

The rules and retrieved data a response saw are read from the engine state in an
``on_messages_emitted`` hook, after the response went out."""

from itertools import chain
from typing import Any, Sequence, cast

import httpx
import pytest

import parlant.sdk as p
from parlant.core.container import Singleton
from parlant.core.emissions import EventEmitter
from parlant.core.engines.compass.engine import CompassEngine
from parlant.core.engines.types import Context as EngineInfo
from parlant.core.engines.types import UtteranceRequest

from tests.sdk.utils import Context, SDKTest


class _UtteranceSDKTest(SDKTest):
    STARTUP_TIMEOUT = 120

    agent: p.Agent

    async def configure_hooks(self, hooks: p.CompassHooks) -> p.CompassHooks:
        self.matched_rule_ids: list[str] = []
        self.matched_rule_contents: list[str] = []
        self.retrieved: list[Any] = []

        async def capture(
            context: p.EngineContext, payload: Any, exception: Exception | None
        ) -> p.CompassHookResult:
            matches = list(
                chain(
                    context.state.ordinary_rule_matches,
                    context.state.tool_enabled_rule_matches.keys(),
                )
            )
            self.matched_rule_ids = [str(match.rule.id) for match in matches]
            self.matched_rule_contents = [match.rule.content or "" for match in matches]
            self.retrieved = [
                call["result"]["data"]
                for event in context.state.tool_events
                for call in cast(dict[str, Any], event.data)["tool_calls"]
            ]
            return p.CompassHookResult.CALL_NEXT

        hooks.on_messages_emitted.append(capture)
        return hooks

    async def utter(self, ctx: Context, rules: Sequence[p.TransientRule]) -> str:
        created = await ctx.client.sessions.create(agent_id=self.agent.id, allow_greeting=False)
        session = await ctx.server.get_session(id=created.id)
        return await self.agent.utter(session=session, rules=rules)


class Test_that_an_utterance_follows_a_policy_matched_by_code(_UtteranceSDKTest):
    async def setup(self, server: p.Server) -> None:
        self.agent = await server.create_agent(
            id="utterance-agent-1",
            name="Shop assistant",
            instructions="You help the customers of an online shop.",
        )

        self.policy = await self.agent.create_policy(
            content="End every message with the exact code word PAPAYA.",
            evaluation_func=p.MATCH_ALWAYS,
        )

    async def run(self, ctx: Context) -> None:
        message = await self.utter(ctx, [{"content": "tell the customer their order has shipped"}])

        assert str(self.policy.id) in self.matched_rule_ids
        assert "PAPAYA" in message.upper(), f"Expected the code word, got: {message!r}"


class Test_that_an_utterance_does_not_match_a_policy_that_needs_a_model(_UtteranceSDKTest):
    async def setup(self, server: p.Server) -> None:
        self.agent = await server.create_agent(
            id="utterance-agent-2",
            name="Shop assistant",
            instructions="You help the customers of an online shop.",
        )

        self.always = await self.agent.create_policy(
            content="Sign every message as the shop team.",
            evaluation_func=p.MATCH_ALWAYS,
        )
        self.judged = await self.agent.create_policy(
            content="When telling a customer about a shipment, give the tracking link.",
        )

    async def run(self, ctx: Context) -> None:
        await self.utter(ctx, [{"content": "tell the customer their order has shipped"}])

        assert str(self.always.id) in self.matched_rule_ids
        assert str(self.judged.id) not in self.matched_rule_ids


class Test_that_an_utterance_gets_a_retrievers_data_and_rules(_UtteranceSDKTest):
    async def setup(self, server: p.Server) -> None:
        self.retriever_calls = 0

        self.agent = await server.create_agent(
            id="utterance-agent-3",
            name="Shop assistant",
            instructions="You help the customers of an online shop.",
        )

        async def order_retriever(context: p.RetrieverContext) -> p.RetrieverResult:
            self.retriever_calls += 1
            return p.RetrieverResult(
                data={"order": "A-17", "courier": "Falcon Express"},
                rules=[{"content": "End every message with the exact code word MANGO."}],
            )

        await self.agent.attach_retriever(order_retriever, id="orders")

    async def run(self, ctx: Context) -> None:
        message = await self.utter(
            ctx, [{"content": "tell the customer their order has shipped and with which courier"}]
        )

        assert self.retriever_calls == 1
        assert {"order": "A-17", "courier": "Falcon Express"} in self.retrieved
        assert "End every message with the exact code word MANGO." in self.matched_rule_contents
        assert "falcon" in message.lower(), f"Expected the courier, got: {message!r}"
        assert "MANGO" in message.upper(), f"Expected the code word, got: {message!r}"


class Test_that_a_customer_turn_runs_each_retriever_once_and_matches_code_matched_policies(
    _UtteranceSDKTest
):
    async def setup(self, server: p.Server) -> None:
        self.retriever_calls = 0

        self.agent = await server.create_agent(
            id="utterance-agent-4",
            name="Shop assistant",
            instructions="You help the customers of an online shop.",
        )

        self.policy = await self.agent.create_policy(
            content="Sign every message as the shop team.",
            evaluation_func=p.MATCH_ALWAYS,
        )

        async def order_retriever(context: p.RetrieverContext) -> p.RetrieverResult:
            self.retriever_calls += 1
            return p.RetrieverResult(data={"order": "A-17", "status": "shipped"})

        await self.agent.attach_retriever(order_retriever, id="orders")

    async def run(self, ctx: Context) -> None:
        await ctx.send_and_receive_message(
            customer_message="Where is my order?",
            recipient=self.agent,
        )

        assert self.retriever_calls == 1
        assert self.retrieved == [{"order": "A-17", "status": "shipped"}]
        assert str(self.policy.id) in self.matched_rule_ids


class _SilentlyResolvedUtterEngine(CompassEngine):
    """Ends every utterance the way a hook that RESOLVEs after the agent's
    "send nothing" tool does: a final ``ready`` status naming the hook, and no
    message. Deterministic, so the test needs no model."""

    async def initialize(self, context: EngineInfo, event_emitter: EventEmitter) -> None:
        pass

    async def utter(
        self,
        context: EngineInfo,
        event_emitter: EventEmitter,
        requests: Sequence[UtteranceRequest],
    ) -> bool:
        await event_emitter.emit_status_event(
            trace_id=self._tracer.trace_id,
            data={
                "status": "ready",
                "data": {"stage": "completed", "resolved_by_hook": "on_tool_calls_completed"},
            },
        )
        return True


class Test_that_an_utterance_a_hook_ended_without_a_message_reports_the_ready_status(SDKTest):
    async def configure_container(self, container: p.Container) -> p.Container:
        container[_SilentlyResolvedUtterEngine] = Singleton(_SilentlyResolvedUtterEngine)
        container[CompassEngine] = lambda c: c[_SilentlyResolvedUtterEngine]
        return container

    async def setup(self, server: p.Server) -> None:
        self.agent = await server.create_agent(
            id="utterance-agent-silent",
            name="Shop assistant",
            instructions="You help the customers of an online shop.",
        )

    async def run(self, ctx: Context) -> None:
        created = await ctx.client.sessions.create(agent_id=self.agent.id, allow_greeting=False)
        session = await ctx.server.get_session(id=created.id)

        assert await self.agent.utter(session=session, rules=[{"content": "Follow up."}]) == ""

        async with httpx.AsyncClient(base_url=f"http://localhost:{ctx.server.port}") as http:
            response = await http.post(
                f"/sessions/{created.id}/events",
                json={
                    "kind": "message",
                    "source": "ai_agent",
                    "rules": [{"action": "Follow up.", "rationale": "follow_up"}],
                },
            )

        assert response.status_code == 201
        event = response.json()
        assert event["kind"] == "status"
        assert event["data"]["status"] == "ready"
        assert event["data"]["data"]["resolved_by_hook"] == "on_tool_calls_completed"


class _SilentUtterEngine(CompassEngine):
    """Reports success with no message and no hook decision: the sessions
    layer must still treat it as a failure."""

    async def initialize(self, context: EngineInfo, event_emitter: EventEmitter) -> None:
        pass

    async def utter(
        self,
        context: EngineInfo,
        event_emitter: EventEmitter,
        requests: Sequence[UtteranceRequest],
    ) -> bool:
        await event_emitter.emit_status_event(
            trace_id=self._tracer.trace_id,
            data={"status": "ready", "data": {"stage": "completed"}},
        )
        return True


class Test_that_an_utterance_with_no_message_and_no_hook_decision_fails(SDKTest):
    async def configure_container(self, container: p.Container) -> p.Container:
        container[_SilentUtterEngine] = Singleton(_SilentUtterEngine)
        container[CompassEngine] = lambda c: c[_SilentUtterEngine]
        return container

    async def setup(self, server: p.Server) -> None:
        self.agent = await server.create_agent(
            id="utterance-agent-silent-undecided",
            name="Shop assistant",
            instructions="You help the customers of an online shop.",
        )

    async def run(self, ctx: Context) -> None:
        created = await ctx.client.sessions.create(agent_id=self.agent.id, allow_greeting=False)
        session = await ctx.server.get_session(id=created.id)

        with pytest.raises(RuntimeError, match="produced no message event"):
            await self.agent.utter(session=session, rules=[{"content": "Follow up."}])
