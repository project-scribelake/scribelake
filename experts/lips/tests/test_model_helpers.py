"""Shared paths and helpers for the model tests (this file holds no tests itself)."""

import sys
from pathlib import Path

LIPS = Path(__file__).resolve().parents[1]
SRC = LIPS / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA = LIPS / "data"
REF_ROOT = DATA / "reference" / "auto_avsr"
WEIGHTS_DIR = DATA / "weights"
WEIGHTS = WEIGHTS_DIR / "vsr_trlrs2lrs3vox2avsp_base.pth"
KEYS_TXT = WEIGHTS_DIR / "KEYS.txt"
WEIGHTS_READY = WEIGHTS_DIR / "READY"
REF_OUTPUTS = DATA / "reference_outputs"
REF_OUTPUTS_READY = REF_OUTPUTS / "READY"


def reference_espnet():
    """Import the ORIGINAL Auto-AVSR code from the clone (by path), or return None."""
    if not (REF_ROOT / "espnet").is_dir():
        return None
    if str(REF_ROOT) not in sys.path:
        sys.path.insert(0, str(REF_ROOT))
    import importlib

    mods = {}
    for name in [
        "espnet.nets.pytorch_backend.e2e_asr_conformer",
        "espnet.nets.batch_beam_search",
        "espnet.nets.scorers.length_bonus",
        "espnet.nets.pytorch_backend.transformer.mask",
    ]:
        mods[name.rsplit(".", 1)[-1]] = importlib.import_module(name)
    return mods


def reference_beam_search(E2E_model, mods, token_list, beam_size=40, ctc_weight=0.1, penalty=0.0):
    """Copy of auto_avsr lightning.get_beam_search_decoder (avoids importing lightning)."""
    scorers = E2E_model.scorers()
    scorers["lm"] = None
    scorers["length_bonus"] = mods["length_bonus"].LengthBonus(len(token_list))
    weights = {"decoder": 1.0 - ctc_weight, "ctc": ctc_weight, "lm": 0.0,
               "length_bonus": penalty}
    return mods["batch_beam_search"].BatchBeamSearch(
        beam_size=beam_size, vocab_size=len(token_list), weights=weights, scorers=scorers,
        sos=E2E_model.odim - 1, eos=E2E_model.odim - 1, token_list=token_list,
        pre_beam_score_key=None if ctc_weight == 1.0 else "decoder",
    )


def read_keys_txt(path=KEYS_TXT):
    """Parse KEYS.txt into {name: shape tuple}. Lines look like 'name  (a, b)' or
    'name [a, b]' or 'name a x b'; lines without a weight name are skipped."""
    import re

    keys = {}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split()[0]
        if "." not in name:
            continue
        nums = re.findall(r"\d+", line[len(name):])
        keys[name] = tuple(int(n) for n in nums)
    return keys
