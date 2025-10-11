from pyannote.audio import Pipeline
import torch
import os
from app.models import Classifier
from app.utils import get_dense_embedder, get_sparse_embedder_and_tokenizer
from app.database.redis_client import get_redis_config


class ModelManager:
    """Manages the lifecycle of ML models."""

    def __init__(self):
        self.models = {}

    def load_models(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load your Hugging Face token
        hf_token = get_redis_config("api_keys")["HF_AUTH_TOKEN"]
        os.environ["HF_TOKEN"] = hf_token  # optional, helps other libs too

        # Initialize LLM models
        self.models["classifier"] = Classifier(config=get_redis_config("task_classifier"))

        # ✅ Updated syntax for pyannote pipelines
        # `revision` must be specified explicitly (use "main" for latest stable version)
        self.models["voice-activity-detection"] = Pipeline.from_pretrained(
            "pyannote/voice-activity-detection",
            use_auth_token=hf_token,  # backward compatibility
            revision="main"
        ).to(device)

        self.models["speaker-diarization"] = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
            revision="main"
        ).to(device)

        # Embedding models
        self.models["dense_embedder"] = get_dense_embedder()
        self.models["sparse_tokenizer"], self.models["sparse_embedder"] = get_sparse_embedder_and_tokenizer()

    def get_model(self, model_name: str):
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' not found. Available models: {list(self.models.keys())}")
        return self.models[model_name]

    def cleanup_models(self):
        print("Cleaning up ML models...")
        self.models.clear()
        print("ML models cleaned up!")

    def get_history(self):
        return self.lm.history[-1]


# Global model manager instance
model_manager = ModelManager()
