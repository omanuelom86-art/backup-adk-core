# Copyright 2026 Google LLC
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

from datetime import datetime
from datetime import timezone

from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.event_actions import EventCompaction
from google.adk.sessions.schemas.v0 import StorageEvent
from google.adk.sessions.session import Session
from google.genai import types


def test_storage_event_v0_to_event_rehydrates_compaction_model():
  compaction = EventCompaction(
      start_timestamp=1.0,
      end_timestamp=2.0,
      compacted_content=types.Content(
          role="user",
          parts=[types.Part(text="compacted")],
      ),
  )
  actions = EventActions(compaction=compaction)
  storage_event = StorageEvent(
      id="event_id",
      invocation_id="invocation_id",
      author="author",
      actions=actions,
      session_id="session_id",
      app_name="app_name",
      user_id="user_id",
      timestamp=datetime.fromtimestamp(3.0, tz=timezone.utc),
  )

  event = storage_event.to_event()

  assert event.actions is not None
  assert isinstance(event.actions.compaction, EventCompaction)
  assert event.actions.compaction.start_timestamp == 1.0
  assert event.actions.compaction.end_timestamp == 2.0


def test_from_event_truncates_error_message_exceeding_varchar255(caplog):
  import logging

  session = Session(app_name="app", user_id="user", id="session_id")
  event = Event(
      id="event_id",
      invocation_id="invocation_id",
      author="author",
      timestamp=1.0,
      error_code="MALFORMED_FUNCTION_CALL",
      error_message="x" * 300,
  )

  with caplog.at_level(logging.WARNING):
    storage_event = StorageEvent.from_event(session, event)

  assert storage_event.error_message == "x" * 241 + "...[truncated]"
  assert any("truncated" in r.message for r in caplog.records)
  assert any("x" * 300 in r.message for r in caplog.records)


def test_from_event_preserves_short_error_message():
  session = Session(app_name="app", user_id="user", id="session_id")
  short_message = "Malformed function call"
  event = Event(
      id="event_id",
      invocation_id="invocation_id",
      author="author",
      timestamp=1.0,
      error_code="MALFORMED_FUNCTION_CALL",
      error_message=short_message,
  )

  storage_event = StorageEvent.from_event(session, event)

  assert storage_event.error_message == short_message


def test_from_event_with_none_error_message():
  session = Session(app_name="app", user_id="user", id="session_id")
  event = Event(
      id="event_id",
      invocation_id="invocation_id",
      author="author",
      timestamp=1.0,
  )

  storage_event = StorageEvent.from_event(session, event)

  assert storage_event.error_message is None
