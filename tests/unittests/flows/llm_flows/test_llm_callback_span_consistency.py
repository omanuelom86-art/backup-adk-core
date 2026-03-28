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

"""Tests that LLM callbacks share the same OTel span context (issue #4851).

When OpenTelemetry tracing is enabled, before_model_callback,
after_model_callback, and on_model_error_callback must all execute within
the same call_llm span so that plugins (e.g. BigQueryAgentAnalyticsPlugin)
see a consistent span_id for LLM_REQUEST and LLM_RESPONSE events.

These tests set up a real TracerProvider globally — rather than mocking
the tracer — so that they validate the same code path used in production.
"""

from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.llm_agent import Agent
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
import pytest

from ... import testing_utils


@pytest.fixture(autouse=True)
def _setup_real_tracer_provider():
  """Set up a real TracerProvider globally for realistic span validation.

  This ensures that all code paths — including the module-level ``tracer``
  in ``tracing.py`` — produce real spans with valid span IDs, matching
  production behavior when a TracerProvider is configured.

  Note: ``trace.get_tracer()`` returns a proxy that delegates to the
  currently set TracerProvider, so setting the provider after import
  correctly affects all existing tracer references.
  """
  provider = TracerProvider()
  previous_provider = trace.get_tracer_provider()
  trace.set_tracer_provider(provider)
  yield
  trace.set_tracer_provider(previous_provider)


class SpanCapturingPlugin(BasePlugin):
  """Plugin that captures span ID and name in each model callback."""

  def __init__(self):
    super().__init__(name='span_capturing_plugin')
    self.before_model_span_id: Optional[int] = None
    self.before_model_span_name: Optional[str] = None
    self.after_model_span_id: Optional[int] = None
    self.after_model_span_name: Optional[str] = None
    self.on_model_error_span_id: Optional[int] = None
    self.on_model_error_span_name: Optional[str] = None

  def _capture_span(self):
    """Capture the current span's ID and name."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    span_id = ctx.span_id if ctx and ctx.span_id else None
    span_name = getattr(span, 'name', None)
    return span_id, span_name

  async def before_model_callback(
      self,
      *,
      callback_context: CallbackContext,
      llm_request: LlmRequest,
  ) -> Optional[LlmResponse]:
    self.before_model_span_id, self.before_model_span_name = (
        self._capture_span()
    )
    return None

  async def after_model_callback(
      self,
      *,
      callback_context: CallbackContext,
      llm_response: LlmResponse,
  ) -> Optional[LlmResponse]:
    self.after_model_span_id, self.after_model_span_name = (
        self._capture_span()
    )
    return None

  async def on_model_error_callback(
      self,
      *,
      callback_context: CallbackContext,
      llm_request: LlmRequest,
      error: Exception,
  ) -> Optional[LlmResponse]:
    self.on_model_error_span_id, self.on_model_error_span_name = (
        self._capture_span()
    )
    return LlmResponse(
        content=testing_utils.ModelContent(
            [types.Part.from_text(text='error handled')]
        )
    )


@pytest.mark.asyncio
async def test_before_and_after_model_callbacks_share_span_id():
  """Verify before_model_callback and after_model_callback share call_llm span.

  This is the core regression test for issue #4851. Before the fix,
  before_model_callback ran outside the call_llm span, causing a span_id
  mismatch between LLM_REQUEST and LLM_RESPONSE events.
  """
  plugin = SpanCapturingPlugin()

  mock_model = testing_utils.MockModel.create(responses=['model_response'])
  agent = Agent(
      name='test_agent',
      model=mock_model,
  )

  runner = testing_utils.TestInMemoryRunner(agent, plugins=[plugin])
  await runner.run_async_with_new_session('test')

  # Both callbacks must have captured a valid span ID
  assert (
      plugin.before_model_span_id is not None
  ), 'before_model_callback did not capture a span ID'
  assert (
      plugin.after_model_span_id is not None
  ), 'after_model_callback did not capture a span ID'

  # Both must observe the call_llm span specifically
  assert plugin.before_model_span_name == 'call_llm', (
      f'before_model_callback saw span "{plugin.before_model_span_name}", '
      'expected "call_llm"'
  )
  assert plugin.after_model_span_name == 'call_llm', (
      f'after_model_callback saw span "{plugin.after_model_span_name}", '
      'expected "call_llm"'
  )

  # The span IDs must match — this is the core assertion for issue #4851
  assert plugin.before_model_span_id == plugin.after_model_span_id, (
      'Span ID mismatch: before_model_callback span_id='
      f'{plugin.before_model_span_id:#018x}, '
      f'after_model_callback span_id={plugin.after_model_span_id:#018x}. '
      'Both callbacks must run inside the same call_llm span.'
  )


@pytest.mark.asyncio
async def test_before_and_on_error_model_callbacks_share_span_id():
  """Verify before_model_callback and on_model_error_callback share call_llm span.

  When the model raises an error, on_model_error_callback should see the
  same call_llm span as before_model_callback.
  """
  plugin = SpanCapturingPlugin()

  mock_model = testing_utils.MockModel.create(
      responses=[], error=SystemError('model error')
  )
  agent = Agent(
      name='test_agent',
      model=mock_model,
  )

  runner = testing_utils.TestInMemoryRunner(agent, plugins=[plugin])
  await runner.run_async_with_new_session('test')

  # Both callbacks must have captured a valid span ID
  assert (
      plugin.before_model_span_id is not None
  ), 'before_model_callback did not capture a span ID'
  assert (
      plugin.on_model_error_span_id is not None
  ), 'on_model_error_callback did not capture a span ID'

  # Both must observe the call_llm span specifically
  assert plugin.before_model_span_name == 'call_llm', (
      f'before_model_callback saw span "{plugin.before_model_span_name}", '
      'expected "call_llm"'
  )
  assert plugin.on_model_error_span_name == 'call_llm', (
      f'on_model_error_callback saw span "{plugin.on_model_error_span_name}", '
      'expected "call_llm"'
  )

  # The span IDs must match
  assert plugin.before_model_span_id == plugin.on_model_error_span_id, (
      'Span ID mismatch: before_model_callback span_id='
      f'{plugin.before_model_span_id:#018x}, '
      'on_model_error_callback span_id='
      f'{plugin.on_model_error_span_id:#018x}. '
      'Both callbacks must run inside the same call_llm span.'
  )


@pytest.mark.asyncio
async def test_before_model_callback_short_circuit_has_span():
  """Verify before_model_callback has a valid call_llm span when short-circuiting."""

  class ShortCircuitPlugin(BasePlugin):

    def __init__(self):
      super().__init__(name='short_circuit_plugin')
      self.span_id: Optional[int] = None
      self.span_name: Optional[str] = None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> Optional[LlmResponse]:
      span = trace.get_current_span()
      ctx = span.get_span_context()
      if ctx and ctx.span_id:
        self.span_id = ctx.span_id
      self.span_name = getattr(span, 'name', None)
      return LlmResponse(
          content=testing_utils.ModelContent(
              [types.Part.from_text(text='short-circuited')]
          )
      )

  plugin = ShortCircuitPlugin()

  mock_model = testing_utils.MockModel.create(responses=['model_response'])
  agent = Agent(
      name='test_agent',
      model=mock_model,
  )

  runner = testing_utils.TestInMemoryRunner(agent, plugins=[plugin])
  events = await runner.run_async_with_new_session('test')

  # The callback should have a valid (non-zero) span ID from the call_llm span
  assert plugin.span_id is not None and plugin.span_id != 0, (
      'before_model_callback should have a valid span ID even when '
      'short-circuiting the LLM call'
  )

  # Must be specifically the call_llm span
  assert plugin.span_name == 'call_llm', (
      f'before_model_callback saw span "{plugin.span_name}", '
      'expected "call_llm"'
  )

  # Verify the short-circuit response was received
  simplified = testing_utils.simplify_events(events)
  assert any('short-circuited' in str(e) for e in simplified)
