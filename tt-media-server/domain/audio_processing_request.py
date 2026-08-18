# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from config.constants import ResponseFormat
from config.settings import settings
from domain.base_request import BaseRequest
from pydantic import PrivateAttr, field_validator

WHISPER_LANGUAGE_CODES = frozenset(
    """
    af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo
    fr gl gu ha he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt
    lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk
    sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh haw
    yue
    """.split()  # noqa: SIM905 - compact, auditable copy of Whisper's language codes
)


class AudioProcessingRequest(BaseRequest):
    # Required fields
    file: Union[str, bytes]  # Base64-encoded audio string OR raw audio bytes

    # Custom fields for our implementation
    stream: bool = False
    response_format: str = ResponseFormat.VERBOSE_JSON.value
    is_preprocessing_enabled: bool = (
        True  # Enable VAD and diarization for specific request
    )
    perform_diarization: bool = (
        False  # Whether to perform speaker diarization during preprocessing
    )

    temperatures: Optional[Union[float, Tuple[float, ...]]] = 0.0
    compression_ratio_threshold: Optional[float] = 2.4
    logprob_threshold: Optional[float] = -2.0
    no_speech_threshold: Optional[float] = 0.6
    return_timestamps: Optional[bool] = False
    prompt: Optional[str] = ""
    language: Optional[str] = None

    # Private fields for internal processing
    _audio_array: Optional[np.ndarray] = PrivateAttr(default=None)
    _segments: Optional[List[Dict[str, Union[float, str]]]] = PrivateAttr(default=None)
    _duration: float = PrivateAttr(default=0.0)

    @field_validator("language", mode="before")
    @classmethod
    def normalize_and_validate_language(cls, language):
        if language is None:
            return None
        if not isinstance(language, str):
            # Pydantic validators must raise ValueError to produce a client-facing 422.
            raise ValueError("language must be an ISO-639-1 code")  # noqa: TRY004

        language = language.strip().lower()
        if language in {"", "auto"}:
            return None
        if language not in WHISPER_LANGUAGE_CODES:
            raise ValueError(
                "Unsupported language code. Use a Whisper-supported language code such as 'en', 'ja', or 'zh'."
            )
        return language

    @field_validator("temperatures", mode="before")
    @classmethod
    def parse_and_validate_temperatures(cls, temperatures):
        if temperatures is None or temperatures == "":
            return None

        if isinstance(temperatures, (float, int)):
            return float(temperatures)

        if isinstance(temperatures, (tuple, list)) and temperatures:
            try:
                # Validate all elements are numeric
                temp_values = tuple(float(t) for t in temperatures)
                return temp_values if len(temp_values) > 1 else temp_values[0]
            except (ValueError, TypeError):
                pass

        if isinstance(temperatures, str) and temperatures.strip():
            try:
                temp_values = [float(t.strip()) for t in temperatures.split(",")]
                if temp_values:
                    return (
                        tuple(temp_values) if len(temp_values) > 1 else temp_values[0]
                    )
            except (ValueError, AttributeError):
                pass

        raise ValueError(
            "Invalid temperatures format. Use comma-separated floats.",
        )

    @field_validator("stream", mode="before")
    @classmethod
    def validate_stream_for_batching(cls, stream, values):
        # If settings.max_batch_size > 1, force stream to False
        if settings.max_batch_size > 1:
            return False
        return stream
