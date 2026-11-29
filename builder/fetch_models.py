from faster_whisper.utils import download_model

model_names = [
    "large-v2",
    "large-v3",
    # empty_result_fallback_model; the image runs with HF_HUB_OFFLINE=1, so every model a job can
    # ask for has to be downloaded here.
    "large-v3-turbo",
    # The Hebrew preset's model (src/hebrew_preset.py), 1.6 GB.
    "ivrit-ai/whisper-large-v3-turbo-ct2",
]


def download_model_weights(selected_model):
    """
    Download model weights.
    """
    print(f"Downloading {selected_model}...")
    download_model(selected_model, cache_dir=None)
    print(f"Finished downloading {selected_model}.")


# Loop through models sequentially
for model_name in model_names:
    download_model_weights(model_name)

print("Finished downloading all models.")
