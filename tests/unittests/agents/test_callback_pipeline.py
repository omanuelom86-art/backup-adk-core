# Copyright 2025 Google LLC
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

"""Tests for callback_pipeline module."""

import pytest

from google.adk.agents.callback_pipeline import CallbackPipeline
from google.adk.agents.callback_pipeline import normalize_callbacks


class TestNormalizeCallbacks:
  """Tests for normalize_callbacks helper function."""

  def test_none_input(self):
    """None should return empty list."""
    result = normalize_callbacks(None)
    assert result == []
    assert isinstance(result, list)

  def test_single_callback(self):
    """Single callback should be wrapped in list."""

    def my_callback():
      return 'result'

    result = normalize_callbacks(my_callback)
    assert result == [my_callback]
    assert len(result) == 1
    assert callable(result[0])

  def test_list_input(self):
    """List of callbacks should be returned as-is."""

    def cb1():
      pass

    def cb2():
      pass

    callbacks = [cb1, cb2]
    result = normalize_callbacks(callbacks)
    assert result == callbacks
    assert result is callbacks  # Same object

  def test_empty_list_input(self):
    """Empty list should be returned as-is."""
    result = normalize_callbacks([])
    assert result == []


class TestCallbackPipeline:
  """Tests for CallbackPipeline class."""

  @pytest.mark.asyncio
  async def test_empty_pipeline(self):
    """Empty pipeline should return None."""
    pipeline = CallbackPipeline()
    result = await pipeline.execute()
    assert result is None

  @pytest.mark.asyncio
  async def test_single_sync_callback(self):
    """Pipeline should execute single sync callback."""

    def callback():
      return 'result'

    pipeline = CallbackPipeline(callbacks=[callback])
    result = await pipeline.execute()
    assert result == 'result'

  @pytest.mark.asyncio
  async def test_single_async_callback(self):
    """Pipeline should execute single async callback."""

    async def callback():
      return 'async_result'

    pipeline = CallbackPipeline(callbacks=[callback])
    result = await pipeline.execute()
    assert result == 'async_result'

  @pytest.mark.asyncio
  async def test_early_exit_on_first_non_none(self):
    """Pipeline should exit on first non-None result."""
    call_count = {'count': 0}

    def cb1():
      call_count['count'] += 1
      return None

    def cb2():
      call_count['count'] += 1
      return 'second'

    def cb3():
      call_count['count'] += 1
      raise AssertionError('cb3 should not be called')

    pipeline = CallbackPipeline(callbacks=[cb1, cb2, cb3])
    result = await pipeline.execute()

    assert result == 'second'
    assert call_count['count'] == 2  # Only cb1 and cb2 called

  @pytest.mark.asyncio
  async def test_all_callbacks_return_none(self):
    """Pipeline should return None if all callbacks return None."""

    def cb1():
      return None

    def cb2():
      return None

    pipeline = CallbackPipeline(callbacks=[cb1, cb2])
    result = await pipeline.execute()
    assert result is None

  @pytest.mark.asyncio
  async def test_mixed_sync_async_callbacks(self):
    """Pipeline should handle mix of sync and async callbacks."""

    def sync_cb():
      return None

    async def async_cb():
      return 'mixed_result'

    pipeline = CallbackPipeline(callbacks=[sync_cb, async_cb])
    result = await pipeline.execute()
    assert result == 'mixed_result'

  @pytest.mark.asyncio
  async def test_callback_with_arguments(self):
    """Pipeline should pass arguments to callbacks."""

    def callback(x, y, z=None):
      return f'{x}-{y}-{z}'

    pipeline = CallbackPipeline(callbacks=[callback])
    result = await pipeline.execute('a', 'b', z='c')
    assert result == 'a-b-c'

  @pytest.mark.asyncio
  async def test_callback_with_keyword_arguments(self):
    """Pipeline should pass keyword arguments to callbacks."""

    def callback(*, name, value):
      return f'{name}={value}'

    pipeline = CallbackPipeline(callbacks=[callback])
    result = await pipeline.execute(name='test', value=42)
    assert result == 'test=42'

  @pytest.mark.asyncio
  async def test_add_callback_dynamically(self):
    """Should be able to add callbacks dynamically."""
    pipeline = CallbackPipeline()

    def callback():
      return 'added'

    assert not pipeline.has_callbacks()
    pipeline.add_callback(callback)
    assert pipeline.has_callbacks()

    result = await pipeline.execute()
    assert result == 'added'

  def test_has_callbacks(self):
    """has_callbacks should return correct value."""
    pipeline = CallbackPipeline()
    assert not pipeline.has_callbacks()

    pipeline = CallbackPipeline(callbacks=[lambda: None])
    assert pipeline.has_callbacks()

  def test_callbacks_property(self):
    """callbacks property should return the callbacks list."""

    def cb1():
      pass

    def cb2():
      pass

    callbacks = [cb1, cb2]
    pipeline = CallbackPipeline(callbacks=callbacks)
    assert pipeline.callbacks == callbacks


class TestBackwardCompatibility:
  """Tests ensuring backward compatibility with existing code."""

  def test_normalize_callbacks_matches_canonical_behavior(self):
    """normalize_callbacks should match canonical_*_callbacks behavior."""

    def callback1():
      pass

    def callback2():
      pass

    # Test None case
    assert normalize_callbacks(None) == []

    # Test single callback case
    assert normalize_callbacks(callback1) == [callback1]

    # Test list case
    callback_list = [callback1, callback2]
    assert normalize_callbacks(callback_list) == callback_list

    # This mimics the old canonical_*_callbacks logic:
    def old_canonical_callbacks(callback_input):
      if not callback_input:
        return []
      if isinstance(callback_input, list):
        return callback_input
      return [callback_input]

    # Verify they produce identical results
    for test_input in [None, callback1, callback_list]:
      assert normalize_callbacks(test_input) == old_canonical_callbacks(
          test_input
      )

