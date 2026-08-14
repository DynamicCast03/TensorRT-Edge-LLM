# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import threading
import time
from types import SimpleNamespace

from experimental.server.engine import (ContextCacheParams, LLM,
                                        SamplingParams)


class _ConcurrentRuntime:

    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def handle_request(self, request):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

        time.sleep(0.02)

        with self.lock:
            self.active -= 1
        return request


def test_runtime_requests_are_serialized():
    runtime = _ConcurrentRuntime()
    llm = SimpleNamespace(_runtime=runtime)
    results = []

    threads = [
        threading.Thread(target=lambda request=request: results.append(
            LLM._handle_request(llm, request))) for request in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(results) == list(range(8))
    assert runtime.max_active == 1


def test_context_cache_config_reaches_runtime(monkeypatch):

    class FakeConfig:
        enabled = False
        max_records = 0
        recurrent_snapshot_pool_bytes = 0
        partial_kv_snapshot_pool_bytes = 0

    class FakeRuntime:

        def __init__(self, *args):
            self.args = args

        @staticmethod
        def capture_decoding_cuda_graph():
            return None

    fake_rt = SimpleNamespace(ContextCacheConfig=FakeConfig,
                              LLMRuntime=FakeRuntime)
    monkeypatch.setattr("experimental.server.engine._import_runtime",
                        lambda: fake_rt)

    llm = object.__new__(LLM)
    llm._engine_dir = "/engine"
    llm._multimodal_engine_dir = ""
    llm._eagle_engine_dir = ""
    llm._context_cache = ContextCacheParams(
        enabled=True,
        max_records=12,
        recurrent_snapshot_pool_bytes=1024,
        partial_kv_snapshot_pool_bytes=2048,
    )
    llm._load_omni_runtime = lambda: None

    llm._load_runtime()

    config = llm._runtime.args[-1]
    assert config.enabled is True
    assert config.max_records == 12
    assert config.recurrent_snapshot_pool_bytes == 1024
    assert config.partial_kv_snapshot_pool_bytes == 2048


def test_context_cache_defaults_to_prefill_only_commits():

    class FakeGenerationRequest:

        def __init__(self):
            self.context_cache_commit_policy = "including-generated"

    class FakeRequest:

        def __init__(self, messages):
            self.messages = messages

    fake_rt = SimpleNamespace(
        LLMGenerationRequest=FakeGenerationRequest,
        Request=FakeRequest,
        ContextCacheCommitPolicy=SimpleNamespace(
            PREFILL_STATE_ONLY="prefill-only"),
    )
    llm = object.__new__(LLM)
    llm._rt = fake_rt
    llm._runtime = SimpleNamespace(has_draft_model=lambda: False)
    llm._context_cache = ContextCacheParams(enabled=True)
    llm._prepare_messages_for_runtime = (
        lambda *args, **kwargs: ([], [], True, True))

    request = llm._make_generation_request([{
        "role": "user",
        "content": "hello"
    }], SamplingParams())

    assert request.context_cache_commit_policy == "prefill-only"
