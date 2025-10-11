import torch
import os
from typing import Any, Dict, Optional
from pyannote.audio import Pipeline
from app.models import Classifier
from app.utils import get_dense_embedder, get_sparse_embedder_and_tokenizer
from app.database.redis_client import get_redis_config


class ModelManager:
    """Manages the lifecycle of ML models."""
    
    def __init__(self):
        self.models: Dict[str, Any] = {}
    
    def load_models(self) -> None:
        """
        Load and initialize all required machine learning models.
        This includes:
        - Classifier for task classification
        - Voice activity detection pipeline
        - Speaker diarization pipeline
        - Dense and sparse embedding models
        
        All models are stored in self.models dictionary.
        """
        # Determine device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device set to use {device}")
        
        # Load Hugging Face token
        hf_token = get_redis_config("api_keys")["HF_AUTH_TOKEN"]
        os.environ["HF_TOKEN"] = hf_token
        
        # Initialize classifier
        print("Loading classifier...")
        self.models["classifier"] = Classifier(config=get_redis_config("task_classifier"))
        
        # Load voice activity detection pipeline
        print("Loading voice activity detection pipeline...")
        self.models["voice-activity-detection"] = Pipeline.from_pretrained(
            "pyannote/voice-activity-detection",
            token=hf_token,
            revision="main"
        ).to(device)
        
        # Load speaker diarization pipeline
        print("Loading speaker diarization pipeline...")
        self.models["speaker-diarization"] = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=hf_token,
            revision="main"
        ).to(device)
        
        # Load embedding models
        print("Loading embedding models...")
        self.models["dense_embedder"] = get_dense_embedder()
        self.models["sparse_tokenizer"], self.models["sparse_embedder"] = get_sparse_embedder_and_tokenizer()
        
        print("All models loaded successfully!")
    
    def get_model(self, model_name: str) -> Any:
        """
        Retrieve a loaded model instance by its name.
        
        Args:
            model_name: The name of the model to retrieve.
            
        Returns:
            The requested model instance.
            
        Raises:
            KeyError: If the model name is not found.
        """
        if model_name not in self.models:
            raise KeyError(
                f"Model '{model_name}' not found. "
                f"Available models: {list(self.models.keys())}"
            )
        return self.models[model_name]
    
    def cleanup_models(self) -> None:
        """
        Clean up model resources.
        Clears all loaded models from memory and frees GPU cache if available.
        """
        print("Cleaning up ML models...")
        self.models.clear()
        
        # Clear GPU cache if CUDA is available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("GPU cache cleared!")
        
        print("ML models cleaned up!")
    
    def get_history(self) -> Optional[Any]:
        """
        Get the last history item from the language model.
        
        Returns:
            The last history item if available, None otherwise.
        """
        if hasattr(self, 'lm') and hasattr(self.lm, 'history') and self.lm.history:
            return self.lm.history[-1]
        return None


# Global model manager instance
model_manager = ModelManager()
