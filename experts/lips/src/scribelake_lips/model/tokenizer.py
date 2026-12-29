"""Token ids <-> text, the same way Auto-AVSR does it (its TextTransform).

The model's 5049 outputs are:
    0          <blank>  (only used by CTC)
    1 .. 5047  SentencePiece "unigram5000" pieces, e.g. "▁THE", "ING", "▁HELLO"
    5048       <eos>    (also used as <sos>, the "start writing" token)
"▁" marks the start of a word, so joining the pieces and turning "▁" into a space
gives the text. Text is UPPER CASE without punctuation (as in LRS3).

Files (copied unchanged from the auto_avsr repo, spm/unigram/, Apache-2.0):
    assets/unigram5000_units.txt   "piece id" per line, defines ids 1..5047
    assets/unigram5000.model       the SentencePiece model; only needed to turn
                                   text INTO ids (encode). We do not reimplement
                                   SentencePiece: encode() uses the sentencepiece
                                   package if it is installed.
"""

from pathlib import Path
from typing import Iterable, List, Optional, Union

ASSETS = Path(__file__).resolve().parent / "assets"
UNITS_PATH = ASSETS / "unigram5000_units.txt"
SPM_PATH = ASSETS / "unigram5000.model"


class Tokenizer:
    """Maps ids to text (decode) and text to ids (encode)."""

    def __init__(self, units_path: Union[str, Path] = UNITS_PATH,
                 spm_path: Union[str, Path] = SPM_PATH):
        units = Path(units_path).read_text(encoding="utf8").splitlines()
        self.piece_to_id = {line.split()[0]: int(line.split()[-1]) for line in units}
        self.token_list: List[str] = ["<blank>"] + list(self.piece_to_id) + ["<eos>"]
        # The units file numbers its pieces 1..N in order, so list position == id.
        assert all(self.token_list[i] == p for p, i in self.piece_to_id.items())
        self.blank = 0
        self.eos = self.sos = len(self.token_list) - 1
        self.spm_path = Path(spm_path)
        self._spm = None

    def __len__(self) -> int:
        return len(self.token_list)

    def decode(self, ids: Iterable[int]) -> str:
        """ids -> text, exactly like the reference: join pieces, "▁" -> space, strip,
        then remove "<eos>"."""
        ids = [int(i) for i in ids if int(i) != -1]
        text = "".join(self.token_list[i] for i in ids).replace("<space>", " ")
        return text.replace("\u2581", " ").strip().replace("<eos>", "")

    def encode(self, text: str) -> List[int]:
        """text -> ids with the original SentencePiece model (needs `sentencepiece`)."""
        if self._spm is None:
            import sentencepiece  # optional; only encoding needs it
            self._spm = sentencepiece.SentencePieceProcessor(model_file=str(self.spm_path))
        unk = self.piece_to_id["<unk>"]
        return [self.piece_to_id.get(p, unk) for p in self._spm.EncodeAsPieces(text)]


_DEFAULT: Optional[Tokenizer] = None


def default_tokenizer() -> Tokenizer:
    """The shared unigram5000 tokenizer (loaded once)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Tokenizer()
    return _DEFAULT
