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

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, cast

from parlant.core.app_modules.sessions import SessionModule, resolved_by_hook
from parlant.core.common import JSONSerializable
from parlant.core.sessions import Event, EventId, EventKind, EventSource


def _event(kind: EventKind, data: JSONSerializable) -> Event:
    now = datetime.now(timezone.utc)
    return Event(
        id=EventId("e1"),
        source=EventSource.AI_AGENT,
        kind=kind,
        creation_utc=now,
        modified_utc=now,
        offset=0,
        trace_id="t",
        data=data,
        metadata={},
        deleted=False,
    )


_RESOLVED = _event(
    EventKind.STATUS,
    {"status": "ready", "data": {"stage": "completed", "resolved_by_hook": "on_giving_up"}},
)
_PLAIN_READY = _event(EventKind.STATUS, {"status": "ready", "data": {"stage": "completed"}})
_ERROR = _event(EventKind.STATUS, {"status": "error", "data": {"exception": "boom"}})
_MESSAGE = _event(EventKind.MESSAGE, {"message": "hi"})


def test_that_only_a_ready_status_naming_a_hook_is_resolved_by_a_hook() -> None:
    assert resolved_by_hook(_RESOLVED) == "on_giving_up"
    assert resolved_by_hook(_PLAIN_READY) is None
    assert resolved_by_hook(_ERROR) is None
    assert resolved_by_hook(_MESSAGE) is None


async def _render_with(outcome: Event) -> bool:
    module = object.__new__(SessionModule)

    async def read_session(session_id: Any) -> Any:
        return SimpleNamespace(mode="auto")

    async def utter(session_id: Any, requests: Any, response_run: Any = None) -> Event:
        return outcome

    store = SimpleNamespace(read_session=read_session)
    module._store_provider = cast(Any, SimpleNamespace(get_store=lambda *a, **k: store))
    module._request_context = cast(Any, SimpleNamespace(get_origin=lambda: None))
    module._utter = utter  # type: ignore[method-assign]
    return await module._render_queued_response(cast(Any, SimpleNamespace(session_id="s1")))


async def test_that_a_queued_response_a_hook_ended_without_a_message_counts_as_handled() -> None:
    assert await _render_with(_MESSAGE) is True
    assert await _render_with(_RESOLVED) is True
    assert await _render_with(_ERROR) is False
