import pytest

from scribelake_lips.record import Record


def make(**overrides):
    base = dict(
        video_id="vid1",
        start=1.0,
        end=1.4,
        modality="lips",
        type="word",
        text_or_match="hello",
        confidence=0.9,
        model="auto-avsr-vsr-base@49f770f2",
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


def test_lips_records_words_and_no_face_sorted_and_valid():
    from scribelake_lips.expert import Word
    from scribelake_lips.record import lips_records

    words = [Word("blue", 1.2, 1.5, 0.4), Word("bin", 0.8, 1.1, 0.9)]
    recs = lips_records("vid1", words, [(0.0, 0.5)], "auto-avsr-vsr-base@x")
    assert [(r.type, r.text_or_match) for r in recs] == [("no_face", ""), ("word", "bin"), ("word", "blue")]
    assert all(r.modality == "lips" for r in recs)
    assert recs[0].confidence == 1.0


def test_lips_records_reject_bad_word():
    from scribelake_lips.expert import Word
    from scribelake_lips.record import lips_records

    with pytest.raises(ValueError):
        lips_records("vid1", [Word("bin", 1.0, 0.5, 0.9)], [], "m")
