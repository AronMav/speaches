import logging
from typing import TYPE_CHECKING, Annotated, Literal, cast

from fastapi import APIRouter, Form, Response
from fastapi.responses import JSONResponse, PlainTextResponse
import openai.types.audio
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
from pydantic import BaseModel
import torch

from speaches.audio import Audio
from speaches.dependencies import AudioFileDependency, ExecutorRegistryDependency
from speaches.diarization import KnownSpeaker
from speaches.executors.shared.handler_protocol import TranscriptionRequest, VadRequest
from speaches.executors.silero_vad_v5 import VadOptions
from speaches.model_aliases import ModelId
from speaches.routers.diarization import _map_to_known_speakers
from speaches.routers.utils import find_executor_for_model_or_raise, get_model_card_data_or_raise
from speaches.utils import parse_data_url_to_audio

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator

    from pyannote.core.segment import Segment
    from pyannote.core.utils.types import TrackName

logger = logging.getLogger(__name__)
router = APIRouter(tags=["automatic-speech-recognition"])

DEFAULT_VAD_OPTIONS = VadOptions(min_silence_duration_ms=160, max_speech_duration_s=30)

type Turn = tuple[float, float, str]


class DiarizedSegment(BaseModel):
    start: float
    end: float
    text: str
    speaker: str


class DiarizedTranscriptionResponse(BaseModel):
    duration: float
    text: str
    segments: list[DiarizedSegment]
    speakers: list[str]


def _transcribe_segments(
    executor_registry: ExecutorRegistryDependency,
    audio: Audio,
    model: str,
    language: str | None,
) -> openai.types.audio.TranscriptionVerbose:
    model_card_data = get_model_card_data_or_raise(model)
    executor = find_executor_for_model_or_raise(model, model_card_data, executor_registry.transcription)

    vad_request = VadRequest(audio=audio, vad_options=DEFAULT_VAD_OPTIONS)
    speech_segments = executor_registry.vad.model_manager.handle_vad_request(vad_request)

    transcription_request = TranscriptionRequest(
        audio=audio,
        model=model,
        language=language,
        response_format="verbose_json",
        temperature=0.0,
        timestamp_granularities=["segment"],
        stream=False,
        speech_segments=speech_segments,
        vad_options=DEFAULT_VAD_OPTIONS,
        without_timestamps=False,
    )
    res = executor.model_manager.handle_transcription_request(transcription_request)
    assert isinstance(res, openai.types.audio.TranscriptionVerbose), f"Expected TranscriptionVerbose, got {type(res)}"
    return res


def _diarize_turns(
    executor_registry: ExecutorRegistryDependency,
    audio: Audio,
    model: str,
    known_speakers: list[KnownSpeaker] | None,
) -> list[Turn]:
    model_card_data = get_model_card_data_or_raise(model)
    executor = find_executor_for_model_or_raise(model, model_card_data, executor_registry.diarization)

    with executor.model_manager.load_model(model) as pipeline:
        waveform = torch.from_numpy(audio.data).unsqueeze(0).float()
        diarization = pipeline({"waveform": waveform, "sample_rate": audio.sample_rate})
        assert isinstance(diarization, DiarizeOutput), f"Expected DiarizeOutput, got {type(diarization)}"

        speaker_mapping: dict[Hashable, str] | None = None
        if known_speakers:
            try:
                speaker_mapping = _map_to_known_speakers(
                    pipeline, waveform, audio.sample_rate, diarization, known_speakers
                )
            except Exception:
                logger.exception("Failed to map diarized speakers to known speakers, using default labels")

        speaker_track_gen = diarization.speaker_diarization.itertracks(yield_label=True)
        speaker_track_gen = cast("Iterator[tuple[Segment, TrackName, Hashable]]", speaker_track_gen)
        turns: list[Turn] = []
        for turn, _, speaker in speaker_track_gen:
            label = speaker_mapping[speaker] if speaker_mapping else speaker
            turns.append((turn.start, turn.end, str(label)))
    return turns


def _assign_speaker(start: float, end: float, turns: list[Turn]) -> str:
    best_label = "SPEAKER_UNKNOWN"
    best_overlap = 0.0
    for turn_start, turn_end, label in turns:
        overlap = min(end, turn_end) - max(start, turn_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label
    if best_overlap <= 0.0 and turns:
        mid = (start + end) / 2.0
        best_label = min(turns, key=lambda t: 0.0 if t[0] <= mid <= t[1] else min(abs(mid - t[0]), abs(mid - t[1])))[2]
    return best_label


def _format_as_dialogue(segments: list[DiarizedSegment]) -> str:
    blocks: list[tuple[str, list[str]]] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if blocks and blocks[-1][0] == segment.speaker:
            blocks[-1][1].append(text)
        else:
            blocks.append((segment.speaker, [text]))
    return "\n".join(f"{speaker}: {' '.join(parts)}" for speaker, parts in blocks)


@router.post("/v1/audio/transcriptions/diarized", response_model=DiarizedTranscriptionResponse)
def diarized_transcription(
    executor_registry: ExecutorRegistryDependency,
    audio: AudioFileDependency,
    model: Annotated[ModelId, Form()],
    diarization_model: Annotated[ModelId, Form()],
    language: Annotated[str | None, Form()] = None,
    known_speaker_names: Annotated[list[str] | None, Form(alias="known_speaker_names[]")] = None,
    known_speaker_references: Annotated[list[str] | None, Form(alias="known_speaker_references[]")] = None,
    response_format: Annotated[Literal["json", "text"], Form()] = "json",
) -> Response:
    known_speakers: list[KnownSpeaker] | None = None
    if known_speaker_names and known_speaker_references:
        known_speakers = [
            KnownSpeaker(name=name, audio=Audio(parse_data_url_to_audio(ref), sample_rate=16000))
            for name, ref in zip(known_speaker_names, known_speaker_references, strict=True)
        ]

    transcription = _transcribe_segments(executor_registry, audio, model, language)
    turns = _diarize_turns(executor_registry, audio, diarization_model, known_speakers)

    segments = [
        DiarizedSegment(
            start=segment.start,
            end=segment.end,
            text=segment.text,
            speaker=_assign_speaker(segment.start, segment.end, turns),
        )
        for segment in transcription.segments or []
    ]

    speakers: list[str] = []
    for segment in segments:
        if segment.speaker not in speakers:
            speakers.append(segment.speaker)

    if response_format == "text":
        return PlainTextResponse(content=_format_as_dialogue(segments))

    response = DiarizedTranscriptionResponse(
        duration=float(audio.duration),
        text=transcription.text,
        segments=segments,
        speakers=speakers,
    )
    return JSONResponse(content=response.model_dump())
