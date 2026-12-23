import pytest

from scribelake_voice.record import Record


def make(**overrides):
    base = dict(
        video_id="vid1",
        start=1.0,
        end=1.4,
        modality="voice",
        type="word",
        text_or_match="hello",
        confidence=0.9,
        model="whisper-base.en",
    )
    base.update(overrides)
    return Record(**base)


def test_sample_record_is_valid():
    make().validate()


def test_to_dict_has_all_fields():
    assert set(make().to_dict()) == {
        "video_id", "start", "end", "modality", "type",
        "text_or_match", "confidence", "model",
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"video_id": ""},
        {"start": -0.1},
        {"end": 0.5},
        {"modality": "text"},
        {"type": ""},
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"confidence": float("nan")},
        {"model": ""},
    ],
)
def test_invalid_record_is_rejected(bad):
    with pytest.raises(ValueError):
        make(**bad).validate()
