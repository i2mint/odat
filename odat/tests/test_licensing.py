"""Tests for odat.licensing, on invented datasets."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("foley")

from odat.licensing import (
    EVALUATION_ONLY,
    TrainingUseRefused,
    check_training_use,
    dataset_license,
    log_to_file,
    training_refusals,
)

URL = "https://example.org/invented"


def _dataset(license_id, **kwargs):
    kwargs.setdefault("verified_at", "2026-01-01")
    return dataset_license("invented", license_id, source_url=URL, **kwargs)


@pytest.mark.parametrize("license_id", ["CC0-1.0", "CC-BY-4.0", "MIT"])
def test_permissive_licences_allow_training(license_id):
    def fail(use):
        raise AssertionError("nothing was overridden")

    use = check_training_use(
        _dataset(license_id), override_reason="not needed", record_override=fail
    )
    assert use.refusals == () and use.override_reason is None


@pytest.mark.parametrize(
    "license_id",
    ["CC-BY-NC-4.0", "CC-BY-ND-4.0", "CC-BY-SA-4.0", EVALUATION_ONLY, "unknown", "???"],
)
@pytest.mark.parametrize("commercial", [True, False])
def test_restricted_licences_are_refused(license_id, commercial):
    with pytest.raises(TrainingUseRefused):
        check_training_use(_dataset(license_id), commercial=commercial)


def test_unverified_licence_is_refused():
    assert training_refusals(_dataset("CC0-1.0", verified_at=None)) == (
        "the licence has not been verified",
    )


def test_hand_set_flags_do_not_widen_the_licence():
    dataset = _dataset("CC-BY-NC-4.0")
    dataset.record.ai_training_ok = dataset.record.commercial_ok = True
    assert len(training_refusals(dataset)) == 2


def test_a_record_can_narrow_its_licence():
    dataset = _dataset("CC0-1.0")
    dataset.record.ai_training_ok = False
    assert training_refusals(dataset)
    # ... and checking did not rewrite it
    assert dataset.record.ai_training_ok is False


def test_stated_scope_is_honoured():
    dataset = _dataset("CC0-1.0")
    record = replace(dataset.record, ai_training_scope="open_source_only")
    dataset = replace(dataset, record=record)
    assert training_refusals(dataset)
    assert training_refusals(dataset, open_source_model=True) == ()


def test_blank_reason_does_not_override():
    with pytest.raises(TrainingUseRefused):
        check_training_use(_dataset("unknown"), override_reason="  ")


def test_override_is_recorded_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    for reason in ("first", "second"):
        check_training_use(_dataset("unknown"), override_reason=reason)
    log = tmp_path / "odat" / "training_overrides.jsonl"
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["override_reason"] for e in entries] == ["first", "second"]
    assert entries[0]["license_id"] == "unknown" and entries[0]["refusals"]


def test_no_record_no_use(tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("")

    def record(use):
        log_to_file(use, str(blocker / "log.jsonl"))

    with pytest.raises(OSError):
        check_training_use(
            _dataset("unknown"), override_reason="r", record_override=record
        )
