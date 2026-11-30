"""python -m unittest tests/test_hebrew_preset.py   (no GPU, model, torch or audio)"""
import ast
import os
import sys
import unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)

import hebrew_preset  # noqa: E402

RLE = "‫"  # the mark the model puts in front of right-to-left segments


def settings(**inp):
    parsed, error = hebrew_preset.parse({"audio": "https://example.com/a.m4a", **inp})
    assert error is None, error
    return parsed


def output(**extra):
    """What Predictor.predict returns for two segments, the second empty once cleaned."""
    return {
        "segments": [
            {"text": f" {RLE}שלום לכולם", "start": 0.5004, "end": 1.9996},
            {"text": f" {RLE}", "start": 2.0, "end": 2.1},
            {"text": " מה נשמע?", "start": 3.0, "end": 4.25},
        ],
        "word_timestamps": [
            {"word": f" {RLE}שלום", "start": 0.5004, "end": 1.0},
            {"word": " לכולם", "start": 1.0, "end": 1.9996},
            {"word": f" {RLE}", "start": 2.0, "end": 2.1},
            {"word": " מה", "start": 3.0, "end": 3.4},
            {"word": " נשמע?", "start": 3.4, "end": 4.25},
        ],
        "model": hebrew_preset.MODEL,
        "duration_sec": 700.123456,
        "timing": {"decode_sec": 1.2, "transcribe_sec": 20.5},
        "vad": {"audio_duration": 700.12, "kept_duration": 210.0, "kept_ratio": 0.3, "fallback_used": True,
                "fallback_kept_ratio": 1.0},
        **extra,
    }


class RequestedTest(unittest.TestCase):
    def test_the_job_or_the_endpoint_names_the_preset(self):
        self.assertIsNone(hebrew_preset.requested({"audio": "x"}, env={}))
        self.assertEqual(hebrew_preset.requested({"preset": "hebrew"}, env={}), "hebrew")
        self.assertEqual(hebrew_preset.requested({"audio": "x"}, env={"WORKER_PRESET": "hebrew"}), "hebrew")
        self.assertEqual(hebrew_preset.requested(None, env={"WORKER_PRESET": "hebrew"}), "hebrew")

    def test_a_job_can_ask_a_hebrew_endpoint_for_plain_whisper(self):
        self.assertIsNone(hebrew_preset.requested({"preset": "whisper"}, env={"WORKER_PRESET": "hebrew"}))
        self.assertIsNone(hebrew_preset.requested({}, env={"WORKER_PRESET": ""}))

    def test_an_unknown_preset_is_passed_on_for_the_handler_to_refuse(self):
        self.assertEqual(hebrew_preset.requested({"preset": "klingon"}, env={}), "klingon")


class ParseTest(unittest.TestCase):
    def test_the_backends_job(self):
        parsed = settings(language="he", diarize=True, diarize_tf32=True, diarize_shared_embeddings=True)
        self.assertEqual(parsed["language"], "he")
        self.assertEqual(parsed["beam_size"], 5)
        self.assertIsNone(parsed["initial_prompt"])
        self.assertTrue(parsed["diarize"])
        self.assertEqual(parsed["diarize_options"], {"diarize_tf32": True, "diarize_shared_embeddings": True})

    def test_hebrew_under_its_other_names(self):
        for raw in (None, "he", "he-IL", "he_IL", "iw", "IW"):
            self.assertEqual(settings(language=raw)["language"], "he")

    def test_refusals_keep_the_stand_alone_workers_words(self):
        self.assertEqual(hebrew_preset.parse({"language": "he"}), (None, "No audio URL. Send input.audio."))
        self.assertEqual(hebrew_preset.parse({"audio": "x", "language": "ar"}),
                         (None, "Unsupported language 'ar'. Supported: ['he']"))
        self.assertEqual(hebrew_preset.parse({"audio": "x", "beam_size": 11}), (None, "beam_size must be 1-10."))

    def test_unknown_keys_and_bad_speed_settings_are_ignored(self):
        parsed = settings(timestamps=True, diarize=True, diarize_tf32="yes", diarize_step=0.5, num_speakers="2")
        self.assertEqual(parsed["diarize_options"], {})
        self.assertEqual(parsed["speaker_counts"], {"num_speakers": 2})


class PredictKwargsTest(unittest.TestCase):
    def test_decodes_as_the_stand_alone_worker_did(self):
        kwargs = hebrew_preset.predict_kwargs(settings(language="he"))
        self.assertEqual(kwargs["model_name"], "ivrit-ai/whisper-large-v3-turbo-ct2")
        for key, value in {"beam_size": 5, "best_of": 5, "patience": 1, "length_penalty": 1.0, "temperature": 0,
                           "temperature_increment_on_fallback": 0.2, "condition_on_previous_text": False,
                           "hallucination_silence_threshold": 2, "word_timestamps": True, "enable_vad": True,
                           "vad_fallback_min_kept_ratio": 0.5, "vad_fallback_min_duration": 600,
                           "diarize": False, "return_voiceprints": False, "vad_device": None}.items():
            self.assertEqual(kwargs[key], value, key)
        self.assertNotIn("diarize_tf32", kwargs)

    def test_every_argument_is_one_predict_takes(self):
        with open(os.path.join(SRC, "predict.py"), encoding="utf-8") as source:
            tree = ast.parse(source.read())
        predict = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "predict")
        accepted = {arg.arg for arg in predict.args.args}
        kwargs = hebrew_preset.predict_kwargs(settings(
            diarize=True, diarize_tf32=True, diarize_shared_embeddings=True, diarize_embedding_fp16=True, max_speakers=4,
            return_voiceprints=True, vad_device="cuda"))
        self.assertEqual(set(kwargs) - accepted, set())
        self.assertTrue(kwargs["diarize_embedding_fp16"])
        self.assertEqual(kwargs["vad_device"], "cuda")
        self.assertEqual(kwargs["max_speakers"], 4)
        self.assertTrue(kwargs["diarize_tf32"] and kwargs["diarize_shared_embeddings"] and kwargs["return_voiceprints"])


class ResultTest(unittest.TestCase):
    def test_shape_text_and_cleaning(self):
        shaped = hebrew_preset.result(settings(), output(), download_sec=0.8)["results"][0]
        self.assertEqual(shaped["text"], "שלום לכולם מה נשמע?")
        self.assertEqual(shaped["timestamps"]["segment"], [
            {"segment": "שלום לכולם", "start": 0.5, "end": 2.0},
            {"segment": "מה נשמע?", "start": 3.0, "end": 4.25},
        ])
        self.assertEqual([w["word"] for w in shaped["timestamps"]["word"]], ["שלום", "לכולם", "מה", "נשמע?"])
        self.assertEqual(shaped["timestamps"]["word"][0], {"word": "שלום", "start": 0.5, "end": 1.0})
        self.assertEqual(shaped["duration_sec"], 700.123456)
        self.assertEqual(shaped["language"], "he")
        self.assertEqual(shaped["model"], "ivrit-ai/whisper-large-v3-turbo-ct2")
        self.assertEqual(shaped["settings"], {"beam_size": 5, "initial_prompt": None})
        self.assertEqual(shaped["vad"], {"audio_duration": 700.12, "kept_duration": 210.0, "kept_ratio": 0.3,
                                         "fallback_used": True})
        self.assertEqual(shaped["timing"], {"prepare_sec": 2.0, "transcribe_sec": 20.5})
        self.assertNotIn("speakers", shaped)

    def test_speakers_go_on_words_and_segments(self):
        turns = [{"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"}, {"start": 2.5, "end": 5.0, "speaker": "SPEAKER_01"}]
        job = settings(diarize=True, diarize_tf32=True, diarize_shared_embeddings=True)
        out = output(diarization=turns, speakers=["SPEAKER_00", "SPEAKER_01"])
        out["timing"]["diarize_sec"] = 6.1
        shaped = hebrew_preset.result(job, out, download_sec=0.8)["results"][0]
        self.assertEqual([w["speaker"] for w in shaped["timestamps"]["word"]],
                         ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_01"])
        self.assertEqual([s["speaker"] for s in shaped["timestamps"]["segment"]], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(shaped["speakers"], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(shaped["diarization"], turns)
        self.assertEqual(shaped["timing"]["diarize_sec"], 6.1)
        self.assertEqual(shaped["timing"]["diarize_options"], {"diarize_tf32": True, "diarize_shared_embeddings": True})
        self.assertNotIn("voiceprints", shaped)

    def test_the_filters_device_is_reported_when_the_worker_says_it(self):
        out = output()
        out["vad"].update(device="cuda", model_sec=0.4)
        shaped = hebrew_preset.result(settings(vad_device="cuda"), out, download_sec=0)["results"][0]
        self.assertEqual(shaped["vad"], {"audio_duration": 700.12, "kept_duration": 210.0, "kept_ratio": 0.3,
                                         "fallback_used": True, "device": "cuda", "model_sec": 0.4})

    def test_voiceprints_when_asked(self):
        job = settings(diarize=True, return_voiceprints=True)
        out = output(diarization=[{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}], speakers=["SPEAKER_00"],
                     voiceprints={"SPEAKER_00": [0.1, 0.2]}, voiceprint_model="m")
        shaped = hebrew_preset.result(job, out, download_sec=0)["results"][0]
        self.assertEqual(shaped["voiceprints"], {"SPEAKER_00": [0.1, 0.2]})
        self.assertEqual(shaped["voiceprint_model"], "m")


if __name__ == "__main__":
    unittest.main()
