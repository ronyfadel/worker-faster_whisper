"""
Where the speech filter (Silero VAD) runs: vad_device "cuda" puts it on the GPU (test, APP-152).

faster-whisper builds the filter's ONNX session on the CPU with one thread and offers no option.
select() swaps the model its filter asks for (faster_whisper.vad.get_vad_model) for one whose
session uses onnxruntime's CUDA provider, and times every call so a job can report what the
filter cost. Needs the onnxruntime-gpu package built for the image's CUDA (see the Dockerfile);
without a usable CUDA provider the job fails instead of quietly running on the CPU.
"""
import os
import time

from faster_whisper import vad as fw_vad
from faster_whisper.utils import get_assets_path

_cpu_model = fw_vad.get_vad_model  # faster-whisper's own, cached
_models = {}
report = {}


class _Timed:
    """A filter model that adds up the seconds spent in it."""

    def __init__(self, model):
        self.model = model

    def __call__(self, *args, **kwargs):
        start = time.time()
        try:
            return self.model(*args, **kwargs)
        finally:
            report["model_sec"] = round(report.get("model_sec", 0) + time.time() - start, 3)


class _CudaModel(fw_vad.SileroVADModel):
    def __init__(self, path):
        import torch  # noqa: F401  loads the CUDA and cuDNN libraries onnxruntime needs
        import onnxruntime

        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(
            path, providers=["CUDAExecutionProvider"], sess_options=opts
        )
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(
                f"vad_device cuda: onnxruntime {onnxruntime.__version__} has no usable CUDA "
                f"provider (available: {onnxruntime.get_available_providers()})"
            )


def select(device):
    """Make the filter run on `device` ("cpu", "cuda" or None for cpu) for the calls that follow."""
    device = device or "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Invalid vad_device: {device}. Use cpu or cuda.")
    if device not in _models:
        if device == "cuda":
            model = _CudaModel(os.path.join(get_assets_path(), "silero_vad_v6.onnx"))
        else:
            model = _cpu_model()
        _models[device] = _Timed(model)
    report.clear()
    report.update(device=device, model_sec=0)
    fw_vad.get_vad_model = lambda: _models[device]
