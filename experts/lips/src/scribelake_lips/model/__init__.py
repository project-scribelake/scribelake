"""Our own PyTorch rebuild of the Auto-AVSR visual speech recognition model.

Main entry points:
    load_vsr(path)            build the model and load the original weights
    VSRModel.encode(video)    [B, T, 1, 88, 88] -> [B, T, 768]
    VSRModel.transcribe(clip) mouth crops of one clip -> text
    beam_search(...)          the reference's joint CTC/attention search
"""

from .beam_search import Hypothesis, beam_search, end_detect, greedy_attention
from .conformer import ConformerEncoder
from .ctc import CTCHead, ctc_greedy
from .decoder import TransformerDecoder
from .frontend import VisualFrontend
from .load import load_vsr
from .model import VOCAB, VSRModel
from .tokenizer import Tokenizer, default_tokenizer

__all__ = [
    "VSRModel", "VOCAB", "load_vsr", "VisualFrontend", "ConformerEncoder",
    "TransformerDecoder", "CTCHead", "ctc_greedy", "beam_search", "greedy_attention",
    "end_detect", "Hypothesis", "Tokenizer", "default_tokenizer",
]
