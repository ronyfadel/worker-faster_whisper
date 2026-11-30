![Faster Whisper Logo](https://5ccaof7hvfzuzf4p.public.blob.vercel-storage.com/banner-pjbGKw0buxbWGhMVC165Gf9qgqWo7I.jpeg)

[Faster Whisper](https://github.com/guillaumekln/faster-whisper) is designed to process audio files using various Whisper models, with options for transcription formatting, language translation and more.

---

[![RunPod](https://api.runpod.io/badge/runpod-workers/worker-faster_whisper)](https://www.runpod.io/console/hub/runpod-workers/worker-faster_whisper)

---

## Models

- large-v2
- large-v3
- large-v3-turbo (for `empty_result_fallback_model`)
- ivrit-ai/whisper-large-v3-turbo-ct2 (Hebrew; see [Hebrew preset](#hebrew-preset))

## Input

| Input                               | Type  | Description                                                                                                                                                            |
| ----------------------------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `audio`                             | Path  | URL to Audio file                                                                                                                                                      |
| `audio_base64`                      | str   | Base64-encoded audio file                                                                                                                                              |
| `model`                             | str   | Choose a Whisper model. Choices: "large-v2", "large-v3". Default: "large-v3"                                                                                           |
| `transcription`                     | str   | Choose the format for the transcription. Choices: "plain_text", "formatted_text", "srt", "vtt". Default: "plain_text"                                                  |
| `translate`                         | bool  | Translate the text to English when set to True. Default: False                                                                                                         |
| `translation`                       | str   | Choose the format for the translation. Choices: "plain_text", "formatted_text", "srt", "vtt". Default: "plain_text"                                                    |
| `language`                          | str   | Language spoken in the audio, specify None to perform language detection. Default: None                                                                                |
| `temperature`                       | float | Temperature to use for sampling. Default: 0                                                                                                                            |
| `best_of`                           | int   | Number of candidates when sampling with non-zero temperature. Default: 5                                                                                               |
| `beam_size`                         | int   | Number of beams in beam search, only applicable when temperature is zero. Default: 5                                                                                   |
| `patience`                          | float | Optional patience value to use in beam decoding. Default: None                                                                                                         |
| `length_penalty`                    | float | Optional token length penalty coefficient (alpha). Default: None                                                                                                       |
| `suppress_tokens`                   | str   | Comma-separated list of token ids to suppress during sampling. Default: "-1"                                                                                           |
| `initial_prompt`                    | str   | Optional text to provide as a prompt for the first window. Default: None                                                                                               |
| `condition_on_previous_text`        | bool  | If True, provide the previous output of the model as a prompt for the next window. Default: True                                                                       |
| `temperature_increment_on_fallback` | float | Temperature to increase when falling back when the decoding fails. Default: 0.2                                                                                        |
| `compression_ratio_threshold`       | float | If the gzip compression ratio is higher than this value, treat the decoding as failed. Default: 2.4                                                                    |
| `logprob_threshold`                 | float | If the average log probability is lower than this value, treat the decoding as failed. Default: -1.0                                                                   |
| `no_speech_threshold`               | float | If the probability of the token is higher than this value, consider the segment as silence. Default: 0.6                                                               |
| `enable_vad`                        | bool  | If True, use the voice activity detection (VAD) to filter out parts of the audio without speech. This step is using the Silero VAD model. Default: False               |
| `word_timestamps`                   | bool  | If True, include word timestamps in the output. Default: False                                                                                                         |
| `repetition_penalty` | float | Penalty applied to the score of previously generated tokens (>1 discourages repetition). Default: 1.0 |
| `no_repeat_ngram_size` | int | Prevent repetitions of n-grams with this size (0 disables). Default: 0 |
| `suppress_blank` | bool | Suppress blank outputs at the beginning of the sampling. Default: True |
| `prefix` | str | Optional text to provide as a prefix for the first window. Default: None |
| `hotwords` | str | Words or phrases to boost during decoding, e.g. names or jargon. Ignored when `prefix` is set. Default: None |
| `prompt_reset_on_temperature` | float | Reset the prompt if a fallback temperature is above this value. Only used when `condition_on_previous_text` is True. Default: 0.5 |
| `hallucination_silence_threshold` | float | When `word_timestamps` is True, skip silent periods longer than this many seconds when a possible hallucination is detected. Default: None |
| `vad_parameters` | dict | Silero VAD options: `threshold`, `neg_threshold`, `min_speech_duration_ms`, `max_speech_duration_s`, `min_silence_duration_ms`, `speech_pad_ms`. Default: None |
| `vad_fallback_min_kept_ratio` | float | With `enable_vad`, transcribe again with `vad_fallback_parameters` when the filter keeps less than this share of the audio (0–1). Catches distant or echoey speech the filter mistakes for silence. See [VAD fallback](#vad-fallback). Default: None (off) |
| `vad_fallback_min_duration` | float | Files shorter than this many seconds never fall back. Default: 0 |
| `vad_fallback_parameters` | dict | Filter options for the fallback pass, same keys as `vad_parameters`. None runs the fallback with the filter off; required with `batch_size`. Default: None |
| `without_timestamps` | bool | Only sample text tokens, no timestamp tokens. Default: False |
| `max_initial_timestamp` | float | The initial timestamp cannot be later than this many seconds. Default: 1.0 |
| `prepend_punctuations` | str | When `word_timestamps` is True, merge these punctuation symbols with the next word. Default: "'“¿([{- |
| `append_punctuations` | str | When `word_timestamps` is True, merge these punctuation symbols with the previous word. Default: "'.。,，!！?？:：”)]}、 |
| `multilingual` | bool | Perform language detection on every segment, for code-switched audio. Default: False |
| `language_detection_threshold` | float | Stop language detection once a language's probability exceeds this value. Default: 0.5 |
| `language_detection_segments` | int | Number of 30-second segments to consider for language detection. Default: 1 |
| `clip_timestamps` | list | Flat list of `[start, end, start, end, ...]` seconds to transcribe; a trailing start runs to the end of the file. Default: whole file |
| `chunk_length` | int | Length of audio window in seconds. Default: model's window (30) |
| `max_new_tokens` | int | Maximum number of new tokens to generate per chunk. Default: None |
| `batch_size` | int | When > 0, use faster-whisper's `BatchedInferencePipeline` and decode up to this many VAD-split chunks in parallel. Needs `enable_vad` or `clip_timestamps` for audio over 30 seconds; `condition_on_previous_text` is ignored. Default: 0 (sequential) |
| `diarize` | bool | Label who is speaking using the pyannote `speaker-diarization-community-1` pipeline. Adds a `speaker` to every segment and word, plus `speakers` and `diarization` to the output. Turns on word-level timing internally. Default: False |
| `num_speakers` | int | Exact number of speakers, when known. Only used with `diarize`. Default: None (detect) |
| `min_speakers` | int | Lower bound on the number of speakers. Only used with `diarize`. Default: None |
| `max_speakers` | int | Upper bound on the number of speakers. Only used with `diarize`. Default: None |

### Example

The following inputs can be used for testing the model:

```json
{
  "input": {
    "audio": "https://github.com/runpod-workers/sample-inputs/raw/main/audio/gettysburg.wav",
    "model": "large-v3"
  }
}
```

producing an output like this:

```json
{
  "segments": [
    {
      "id": 1,
      "seek": 106,
      "start": 0.11,
      "end": 3.11,
      "text": " Hello and welcome!",
      "tokens": [50364, 25, 7, 287, 50514],
      "temperature": 0.1,
      "avg_logprob": -0.8348079785480325,
      "compression_ratio": 0.5789473684210527,
      "no_speech_prob": 0.1453857421875
    }
  ],
  "detected_language": "en",
  "transcription": "Hello and welcome!",
  "translation": null,
  "device": "cuda",
  "model": "large-v3",
  "translation_time": 0.3796223163604736
}
```

## VAD fallback

The Silero speech filter (`enable_vad`) sometimes scores real speech below its threshold, e.g. a teacher recorded from across an echoey room, and drops most of the file before Whisper sees it. Set `vad_fallback_min_kept_ratio` to catch this:

```json
{
  "enable_vad": true,
  "vad_fallback_min_kept_ratio": 0.5,
  "vad_fallback_min_duration": 600
}
```

The worker checks how much audio the filter kept before any decoding starts, so a fallback costs one decoding pass, not two. Whenever the filter runs, the output has a `vad` block:

```json
"vad": {
  "audio_duration": 3600.0,
  "kept_duration": 900.0,
  "kept_ratio": 0.25,
  "fallback_used": true,
  "fallback_kept_ratio": 1.0
}
```

`fallback_used` only appears when `vad_fallback_min_kept_ratio` is set, and `fallback_kept_ratio` only when the fallback ran (1.0 with the filter off). The log gets one `VAD kept … of …` line per job and one more when the fallback runs.

## Speaker diarization

Set `diarize` to `true` to label speakers. Each word is assigned the speaker it overlaps most in pyannote's output, and each segment takes the speaker who holds most of its words.

- `segments[].speaker` and, with `word_timestamps`, `word_timestamps[].speaker` carry labels such as `SPEAKER_00`.
- `speakers` lists the distinct labels and `diarization` lists the raw `{start, end, speaker}` turns.
- `formatted_text` prefixes each line with `SPEAKER_00:`, SRT prefixes cues with `[SPEAKER_00]`, and VTT uses `<v SPEAKER_00>` voice tags. `plain_text` stays unlabeled.
- Diarization runs on PyTorch and is slow on CPU. Use a GPU worker.

The pipeline ships in this repo under `models/speaker-diarization-community-1`, so neither the build nor the worker contacts Hugging Face for it. It is [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) by pyannoteAI, redistributed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). See `models/README.md` for how to update it.

## Hebrew preset

The image also carries ivrit.ai's Hebrew fine-tune of Whisper turbo, and serves it behind the request and result of the stand-alone Hebrew worker it replaced (`ronyfadel/runpod-experiments`, branch `ivrit`), so the backend's Hebrew jobs didn't change. A job takes the preset when its input says `"preset": "hebrew"`, or when the endpoint sets the environment variable `WORKER_PRESET=hebrew` and the input names no preset. On such an endpoint the Hebrew model is loaded before the first job, and `"preset": "whisper"` asks for the plain worker.

```json
{ "input": { "audio": "https://…/file.m4a", "language": "he", "diarize": true } }
```

```json
{ "results": [ { "text": "…", "duration_sec": 123.4, "language": "he", "model": "ivrit-ai/whisper-large-v3-turbo-ct2",
                 "timing": { "prepare_sec": 1.7, "transcribe_sec": 12.2, "diarize_sec": 3.1 },
                 "settings": { "beam_size": 5, "initial_prompt": null },
                 "vad": { "audio_duration": 123.4, "kept_duration": 110.2, "kept_ratio": 0.893, "fallback_used": false },
                 "timestamps": { "word": [ { "word": "…", "start": 0.0, "end": 0.4, "speaker": "SPEAKER_00" } ],
                                 "segment": [ { "segment": "…", "start": 0.0, "end": 3.2, "speaker": "SPEAKER_00" } ] },
                 "speakers": [ "SPEAKER_00" ], "diarization": [ { "start": 0.0, "end": 3.2, "speaker": "SPEAKER_00" } ] } ] }
```

The preset decodes with the production Whisper settings (speech filter, `hallucination_silence_threshold` 2, temperature fallback, no conditioning on previous text) and falls back to the filter off for a file of 10 minutes or more where the filter kept under half the audio. It accepts `beam_size` (1-10), `initial_prompt`, `diarize`, the speaker counts, `diarize_tf32`, `diarize_shared_embeddings` and `return_voiceprints`, and ignores any other key. See `src/hebrew_preset.py`.

Speed settings, for plain and Hebrew jobs alike, all off unless the job sends them: `vad_device: "cuda"` runs the speech filter (Silero VAD) on the GPU and adds `device` and `model_sec` to the result's `vad` block; with `diarize`, `diarize_tf32`, `diarize_shared_embeddings` and `diarize_embedding_fp16` (half-precision speaker embeddings) speed up speaker labelling.

Plain jobs also return `duration_sec` and a `timing` block (`decode_sec`, `diarize_sec`, `transcribe_sec`), and accept `return_voiceprints` with `diarize`.
