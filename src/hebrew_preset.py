"""
The Hebrew preset: ivrit.ai's Hebrew fine-tune of Whisper turbo, behind the request and the result
of the stand-alone Hebrew worker it replaces (ronyfadel/runpod-experiments, branch ivrit, until
Nov 29 2026), so the backend sends and reads Hebrew jobs unchanged.

A job takes the preset when its input says "preset": "hebrew", or when the endpoint sets
WORKER_PRESET=hebrew and the input names no preset ("preset": "whisper" asks such an endpoint for
the plain Whisper worker). Everything else in this worker is untouched by it.

Input:  {"audio": "<url>", "language": "he", "diarize": false,
         "num_speakers" / "min_speakers" / "max_speakers": int,
         "diarize_tf32" / "diarize_shared_embeddings" / "diarize_embedding_fp16" / "return_voiceprints": bool,
         "vad_device": "cuda" (the speech filter on the GPU; anything else is the CPU),
         "beam_size": 5, "initial_prompt": null}; other keys are ignored, as before.
Output: {"results": [{"text", "duration_sec", "language", "model", "timing", "settings", "vad",
         "timestamps": {"word", "segment"}}]}, plus "speakers" and "diarization" with diarize.

Decoding is the production Whisper settings (speech filter, hallucination_silence_threshold 2,
temperature fallback, no conditioning on previous text). A file of 10 minutes or more where the
filter keeps under half the audio is transcribed with the filter off. The stand-alone worker
decoded such a file twice, filter on and then off; here the first pass is dropped before any
decoding, since transcribe() already knows what the filter kept.
"""
import bisect
import os
import re

from diarize_speed import diarize_options
from speaker_timeline import SpeakerTimeline

NAME = "hebrew"
MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"
SUPPORTED = {"he"}
VAD_FALLBACK_MIN_SEC = 600
VAD_FALLBACK_MIN_KEPT = 0.5
VAD_OPTIONAL_KEYS = ("device", "model_sec")  # where the filter ran and its seconds, from vad_device
VAD_KEYS = ("audio_duration", "kept_duration", "kept_ratio", "fallback_used") + VAD_OPTIONAL_KEYS
SPEAKER_COUNT_KEYS = ("num_speakers", "min_speakers", "max_speakers")
# The speed settings Predictor.predict takes; pyannote's other knobs (diarize_step, batch sizes)
# were accepted by the stand-alone worker but never sent, and are ignored here.
DIARIZE_SPEED_KEYS = ("diarize_tf32", "diarize_shared_embeddings", "diarize_embedding_fp16")

# Bidirectional marks the model sometimes puts at the start of a segment (e.g. U+202B).
_BIDI = re.compile("[‎‏‪-‮⁦-⁩]")


def requested(job_input, env=None):
    """The preset a job asks for, or the endpoint's own; None for the plain Whisper worker."""
    env = os.environ if env is None else env
    name = (job_input or {}).get("preset") or env.get("WORKER_PRESET")
    return None if not name or name == "whisper" else name


def clean(text):
    return _BIDI.sub("", text or "").strip()


def language(raw):
    """ "he-IL", "he_IL", "he" and the old code "iw" all mean Hebrew."""
    lang = (raw or "he").replace("_", "-").split("-")[0].lower()
    return "he" if lang == "iw" else lang


def parse(job_input):
    """(settings, None) for a valid job, (None, message) otherwise."""
    inp = job_input or {}
    lang = language(inp.get("language"))
    beam_size = int(inp.get("beam_size") or 5)
    if not inp.get("audio"):
        return None, "No audio URL. Send input.audio."
    if lang not in SUPPORTED:
        return None, f"Unsupported language '{inp.get('language')}'. Supported: {sorted(SUPPORTED)}"
    if not 1 <= beam_size <= 10:
        return None, "beam_size must be 1-10."
    return {
        "audio": inp["audio"],
        "language": lang,
        "beam_size": beam_size,
        "initial_prompt": inp.get("initial_prompt") or None,
        "diarize": bool(inp.get("diarize", False)),
        "speaker_counts": {k: int(inp[k]) for k in SPEAKER_COUNT_KEYS if inp.get(k) is not None},
        "diarize_options": {k: v for k, v in diarize_options(inp).items() if k in DIARIZE_SPEED_KEYS},
        "return_voiceprints": inp.get("return_voiceprints") is True,
        "vad_device": "cuda" if inp.get("vad_device") == "cuda" else None,
    }, None


def predict_kwargs(settings):
    """Predictor.predict arguments that decode as the stand-alone worker did. length_penalty and the
    rest are spelled out because this path skips the schema, whose defaults differ (length_penalty 0)."""
    return {
        "model_name": MODEL,
        "language": settings["language"],
        "temperature": 0,
        "temperature_increment_on_fallback": 0.2,
        "best_of": 5,
        "beam_size": settings["beam_size"],
        "patience": 1,
        "length_penalty": 1.0,
        "condition_on_previous_text": False,
        "initial_prompt": settings["initial_prompt"],
        "compression_ratio_threshold": 2.4,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "hallucination_silence_threshold": 2,
        "word_timestamps": True,
        "enable_vad": True,
        "vad_fallback_min_kept_ratio": VAD_FALLBACK_MIN_KEPT,
        "vad_fallback_min_duration": VAD_FALLBACK_MIN_SEC,
        "diarize": settings["diarize"],
        **settings["speaker_counts"],
        **(settings["diarize_options"] if settings["diarize"] else {}),
        "return_voiceprints": settings["diarize"] and settings["return_voiceprints"],
        "vad_device": settings["vad_device"],
    }


def assign_speakers(timestamps, turns):
    """Add a "speaker" to every word and segment, in place, as the stand-alone worker did: a word
    gets the speaker it overlaps most; a segment gets the speaker holding most of the word time
    inside it, falling back to its own span when it has no words."""
    timeline = SpeakerTimeline(turns)
    words = timestamps["word"]
    for word in words:
        word["speaker"] = timeline.speaker_for(word["start"], word["end"])
    mids = [(word["start"] + word["end"]) / 2 for word in words]
    for segment in timestamps["segment"]:
        talk_time = {}
        lo = bisect.bisect_left(mids, segment["start"])
        hi = bisect.bisect_right(mids, segment["end"])
        for word in words[lo:hi]:
            if word["speaker"] is not None:
                talk_time[word["speaker"]] = talk_time.get(word["speaker"], 0.0) + max(
                    word["end"] - word["start"], 1e-3)
        if talk_time:
            segment["speaker"] = max(talk_time, key=talk_time.get)
        else:
            segment["speaker"] = timeline.speaker_for(segment["start"], segment["end"])


def result(settings, output, download_sec):
    """Predictor.predict's output in the stand-alone worker's shape."""
    texts, segments = [], []
    for segment in output["segments"]:
        text = clean(segment["text"])
        if not text:
            continue
        texts.append(text)
        segments.append({"segment": text, "start": round(segment["start"], 3), "end": round(segment["end"], 3)})
    words = []
    for entry in output.get("word_timestamps") or []:
        word = clean(entry["word"])
        if word:
            words.append({"word": word, "start": round(entry["start"], 3), "end": round(entry["end"], 3)})

    stages = output.get("timing") or {}
    timing = {
        "prepare_sec": round(download_sec + stages.get("decode_sec", 0), 2),
        "transcribe_sec": stages.get("transcribe_sec"),
    }
    vad = output.get("vad") or {}
    timestamps = {"word": words, "segment": segments}
    shaped = {
        "text": " ".join(texts),
        "duration_sec": output["duration_sec"],
        "language": settings["language"],
        "model": MODEL,
        "timing": timing,
        "settings": {"beam_size": settings["beam_size"], "initial_prompt": settings["initial_prompt"]},
        "vad": {key: vad[key] if key in vad else None for key in VAD_KEYS if key in vad or key not in VAD_OPTIONAL_KEYS},
        "timestamps": timestamps,
    }
    if settings["diarize"]:
        turns = [(turn["start"], turn["end"], turn["speaker"]) for turn in output["diarization"]]
        assign_speakers(timestamps, turns)
        timing["diarize_sec"] = stages.get("diarize_sec")
        if settings["diarize_options"]:
            timing["diarize_options"] = settings["diarize_options"]
        shaped["speakers"] = output["speakers"]
        shaped["diarization"] = output["diarization"]
        if "voiceprints" in output:
            shaped["voiceprints"] = output["voiceprints"]
            shaped["voiceprint_model"] = output["voiceprint_model"]
    return {"results": [shaped]}
