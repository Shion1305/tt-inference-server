# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest
from domain.audio_processing_request import AudioProcessingRequest
from domain.audio_text_response import AudioTextResponse
from fastapi import FastAPI
from fastapi.testclient import TestClient
from model_services.audio_service import AudioService
from open_ai_api.audio import router
from resolver.service_resolver import service_resolver
from security.api_key_checker import get_api_key


@pytest.fixture
def transcription_api():
    app = FastAPI()
    app.include_router(router, prefix="/v1/audio")
    service = SimpleNamespace(
        process_request=AsyncMock(
            return_value=AudioTextResponse("transcript", 1.0, language="ja")
        )
    )
    app.dependency_overrides[service_resolver] = lambda: service
    app.dependency_overrides[get_api_key] = lambda: "test-key"
    return TestClient(app, raise_server_exceptions=False), service


@pytest.mark.parametrize(
    ("language", "expected"), [(None, None), ("JA", "ja"), ("EN", "en")]
)
def test_multipart_language_is_optional_and_normalized(
    transcription_api, language, expected
):
    client, service = transcription_api
    data = {} if language is None else {"language": language}

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", b"audio", "audio/wav")},
        data=data,
    )

    assert response.status_code == 200
    assert service.process_request.await_args.args[0].language == expected
    assert response.json()["language"] == "ja"


@pytest.mark.parametrize("language", ["JA", "EN"])
def test_json_language_is_normalized(transcription_api, language):
    client, service = transcription_api

    response = client.post(
        "/v1/audio/transcriptions", json={"file": "audio", "language": language}
    )

    assert response.status_code == 200
    assert service.process_request.await_args.args[0].language == language.lower()


def test_invalid_language_returns_422(transcription_api):
    client, service = transcription_api

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", b"audio", "audio/wav")},
        data={"language": "xx"},
    )

    assert response.status_code == 422
    assert "Unsupported language code" in response.text
    service.process_request.assert_not_awaited()


def test_text_response_remains_plain(transcription_api):
    client, _ = transcription_api

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", b"audio", "audio/wav")},
        data={"response_format": "text"},
    )

    assert response.content == b"transcript"
    assert response.headers["content-type"] == "text/plain; charset=utf-8"


def _load_whisper_runner_class():
    functional = types.ModuleType(
        "models.demos.audio.whisper.tt.ttnn_optimized_functional_whisper"
    )
    functional.WHISPER_L1_SMALL_SIZE = 1
    functional.WHISPER_TRACE_REGION_SIZE = 1
    functional.convert_to_ttnn = MagicMock()
    functional.create_custom_mesh_preprocessor = MagicMock()
    functional.init_kv_cache = MagicMock()
    generator = types.ModuleType("models.demos.audio.whisper.tt.whisper_generator")

    class GenerationParams:
        temperatures = 0.0
        compression_ratio_threshold = 2.4
        logprob_threshold = -2.0
        no_speech_threshold = 0.6
        return_timestamps = False

    generator.GenerationParams = GenerationParams
    generator.WhisperGenerator = MagicMock()
    runner_path = Path(__file__).parents[1] / "tt_model_runners" / "whisper_runner.py"
    spec = importlib.util.spec_from_file_location(
        "whisper_runner_under_test", runner_path
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            "models.demos.audio": types.ModuleType("models.demos.audio"),
            "models.demos.audio.whisper": types.ModuleType(
                "models.demos.audio.whisper"
            ),
            "models.demos.audio.whisper.tt": types.ModuleType(
                "models.demos.audio.whisper.tt"
            ),
            functional.__name__: functional,
            generator.__name__: generator,
        },
    ):
        spec.loader.exec_module(module)
    return module.TTWhisperRunner


class _GenerationResult:
    def __init__(self, texts, languages, is_final=None):
        texts = texts if isinstance(texts, list) else [texts]
        self.output = (
            (texts, Mock(), Mock())
            if is_final is None
            else (texts, Mock(), Mock(), is_final)
        )
        self.languages = languages if isinstance(languages, list) else [languages]


def _runner(pipeline, max_batch_size=1):
    runner = object.__new__(_load_whisper_runner_class())
    runner.device_id = "test-device"
    runner.logger = Mock()
    runner.pipeline = pipeline
    runner.ttnn_device = object()
    runner.settings = SimpleNamespace(
        max_batch_size=max_batch_size, max_audio_duration_seconds=60.0
    )
    return runner


def _request(language=None, stream=False):
    request = AudioProcessingRequest(file=b"audio", language=language, stream=stream)
    request._audio_array = np.ones(160, dtype=np.float32)
    request._duration = 0.01
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "selected"), [(None, "ja"), ("ja", "ja"), ("en", "en")]
)
async def test_request_language_reaches_generator_and_response(requested, selected):
    received = {}

    async def pipeline(audio_data, **kwargs):
        received.update(kwargs)
        return _GenerationResult("transcript", selected)

    responses = await _runner(pipeline)._run_async([_request(requested)])

    assert received["language"] == requested
    assert responses[0].language == selected


@pytest.mark.asyncio
async def test_batch_languages_remain_per_row():
    received = {}

    async def pipeline(audio_data, **kwargs):
        received.update(kwargs)
        return _GenerationResult(["日本語", "English"], ["ja", "en"])

    responses = await _runner(pipeline, 2)._run_async([_request("ja"), _request("en")])

    assert received["language"] == ["ja", "en"]
    assert [(response.text, response.language) for response in responses] == [
        ("日本語", "ja"),
        ("English", "en"),
    ]


@pytest.mark.asyncio
async def test_final_streaming_result_includes_language():
    async def pipeline(audio_data, **kwargs):
        return iter(
            [
                _GenerationResult("partial", "ja", False),
                _GenerationResult("最終結果", "ja", True),
            ]
        )

    chunks = [
        chunk
        async for chunk in await _runner(pipeline, 2)._run_async(
            [_request(stream=True)]
        )
    ]

    assert chunks[-1]["result"].text == "最終結果"
    assert chunks[-1]["result"].language == "ja"


@pytest.mark.asyncio
async def test_segments_detect_once_then_reuse_language():
    service = object.__new__(AudioService)
    service.logger = Mock()
    observed = []

    async def process(request):
        observed.append((request.language, request._segments[0]["start"]))
        return AudioTextResponse(
            "segment", request._duration, segments=[], language="ja"
        )

    service.process = process
    request = AudioProcessingRequest(file=b"audio")
    request._audio_array = np.ones(32_160, dtype=np.float32)
    request._segments = [
        {"start": 0.0, "end": 0.01},
        {"start": 0.01, "end": 1.01},
        {"start": 1.01, "end": 2.01},
    ]

    with patch(
        "model_services.audio_service.settings",
        SimpleNamespace(default_sample_rate=16_000),
    ):
        result = await service.process_segments(request, request._segments)

    assert observed == [(None, 0.01), ("ja", 0.0), ("ja", 1.01)]
    assert result.language == "ja"
