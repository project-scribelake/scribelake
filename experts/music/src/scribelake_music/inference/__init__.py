"""Find when music and when speech is playing in a recording, with the fine-tuned detector.

    from scribelake_music.inference import predict_audio
    predict_audio("clip.wav", checkpoint="runs/ft1/best.pt")

How to use it: INFERENCE.md in experts/music.
"""

from .audio_preprocessor import AudioError
from .model_loader import CheckpointError
from .predictor import MusicSpeechPredictor, predict_audio
