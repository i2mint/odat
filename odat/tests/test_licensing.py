"""Tests for odat.licensing, on invented datasets."""

import json
from dataclasses import replace
from hashlib import sha256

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
    kwargs.setdefault("terms_snapshot", "invented terms")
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


def _refused(dataset, **use):
    try:
        check_training_use(dataset, **use)
    except TrainingUseRefused:
        return True
    return False


def _with(dataset, **record_fields):
    return replace(dataset, record=replace(dataset.record, **record_fields))


@pytest.mark.parametrize(
    "scope, allowed_uses",
    [
        ("open_source_only", {(True, True), (False, True)}),
        ("nc_open_source_only", {(False, True)}),
        ("none", set()),
    ],
)
@pytest.mark.parametrize("field", ["ai_training_scope", "gen_ai_preference"])
def test_scopes_through_the_gate(scope, allowed_uses, field):
    preferences = {
        "open_source_only": "open-source-models",
        "nc_open_source_only": "noncommercial-open-source-models",
        "none": "no-gen-ai",
    }
    value = scope if field == "ai_training_scope" else preferences[scope]
    dataset = _with(_dataset("CC0-1.0"), **{field: value})
    allowed = {
        (commercial, open_source)
        for commercial in (True, False)
        for open_source in (True, False)
        if not _refused(dataset, commercial=commercial, open_source_model=open_source)
    }
    assert allowed == allowed_uses


def test_commercial_is_the_default_and_needs_commercial_rights():
    dataset = _with(_dataset("CC0-1.0"), commercial_ok=False)
    assert _refused(dataset)
    assert not _refused(dataset, commercial=False)


@pytest.mark.parametrize("name", ["commercial", "open_source_model"])
@pytest.mark.parametrize("value", [None, "no", 0])
def test_use_flags_must_be_booleans(name, value):
    with pytest.raises(TypeError):
        check_training_use(_dataset("CC0-1.0"), **{name: value})


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_blank_date_means_unverified(blank):
    assert _refused(_dataset("CC0-1.0", verified_at=blank))


@pytest.mark.parametrize("bad", ["TODO", "never", "2999-01-01", "2026-01-01 nope"])
def test_bad_date_is_an_error(bad):
    with pytest.raises(ValueError):
        _dataset("CC0-1.0", verified_at=bad)


def test_non_string_date_is_an_error():
    with pytest.raises(TypeError):
        _dataset("CC0-1.0", verified_at=False)


@pytest.mark.parametrize("verified_at", [None, "TODO"])
def test_verified_flag_needs_a_date(verified_at):
    assert _refused(_with(_dataset("CC0-1.0"), verified_at=verified_at))


def test_evidence_is_required():
    assert _refused(_dataset("CC0-1.0", terms_snapshot=" "))
    assert _refused(_with(_dataset("CC0-1.0"), source_url=""))


def test_a_label_is_not_a_grant():
    assert _refused(_dataset("PDM-1.0"))


def test_cc_url_must_match_the_id():
    url = "https://creativecommons.org/licenses/by-nc/4.0/"
    assert _refused(_with(_dataset("CC0-1.0"), license_url=url))
    url = "https://creativecommons.org/licenses/by/4.0/"
    assert not _refused(_with(_dataset("CC-BY-4.0"), license_url=url))


def test_the_log_says_what_was_decided_on():
    log = []
    check_training_use(
        _dataset("unknown", terms_snapshot="the terms"),
        open_source_model=True,
        override_reason="r",
        record_override=log.append,
    )
    (use,) = log
    assert use.open_source_model is True and use.verified_at == "2026-01-01"
    assert use.terms_sha256 == sha256(b"the terms").hexdigest()


def _edited(**changes):
    base = dataset_license(
        "d",
        "CC-BY-4.0",
        source_url="https://example.org/d",
        terms_snapshot="CC BY 4.0",
        verified_at="2026-01-01",
    )
    return replace(base, record=replace(base.record, **changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"license_name": "CC BY-NC 4.0"},
        {"license_name": "Creative Commons Attribution-NoDerivatives"},
        {"source_url": "https://creativecommons.org/licenses/by-nc/4.0/"},
        {"license_url": "HTTPS://CREATIVECOMMONS.ORG/LICENSES/BY-NC/4.0/"},
        {"revenue_cap_usd": 1_000_000},
        {"ai_training_ok": "no"},
        {"commercial_ok": "no"},
        {"derived_from_license_ids": ["unknown"]},
        {"rights_verified": False},
        {"license_name": "CC-BY-NC4.0"},
        {"license_name": "CC BY-NCv4.0"},
        {"license_name": "CC-BY-NCSA-4.0"},
        {"license_name": "CC BYNC 4.0"},
        {"license_name": "CC BY-N.C."},
        {"license_name": "CC BY 4.0, no commercial use"},
        {"license_name": "CC BY 4.0, not for commercial use"},
        {"license_name": "CC BY 4.0, Non-Derivative"},
        {"license_name": "CC BY 4.0 (research only)"},
        {"license_url": "BY-NC 4.0"},
        {"license_url": "https://opensource.org/licenses/by-nc"},
        {"license_id": None},
        {"license_name": "CC_BY_NC_4.0"},
        {"license_name": "CC  BY-NC"},
        {"license_name": "CC 4.0 BY-NC"},
        {"license_name": "CC-NC"},
        {"license_name": "Attribution-NonCommercial 4.0 International"},
        {"license_name": "BY-NC-SA 4.0"},
        {"license_url": "CC BY-NC 4.0"},
        {"license_url": "https://spdx.org/licenses/CC-BY-NC-4.0.html"},
        {"license_url": "https://creativecommons.org/licenses/by/3.0/"},
        {"license_url": "https://creativecommons.org"},
        {"transformations": [{"kind": "edit", "source_license_id": "PDM-1.0"}]},
    ],
    ids=lambda c: next(iter(c)),
)
def test_a_hand_edited_record_is_refused(changes):
    assert training_refusals(_edited(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"license_name": "CC BY"},
        {"license_name": "CC-BY v4.0"},
        {"license_name": "This dataset is licensed under CC BY 4.0"},
        {"license_name": "Creative Commons Attribution 3.0 United States"},
        {"license_url": "https://creativecommons.org/licenses/by/"},
        {"license_url": "https://creativecommons.org/licenses/by/4.0/legalcode.en"},
        {"license_url": "https://creativecommons.org/licenses/by/4.0/deed.pt-br"},
        {"license_url": "https://creativecommons.org/licenses/by/4.0/deed.zh-hans"},
        {"license_url": "https://creativecommons.org/licenses/by/4.0/?ref=chooser-v1"},
        {"license_name": "This dataset is licensed under https://creativecommons.org/licenses/by/4.0/"},
        {"license_name": "Creative Commons Attribution 4.0 International"},
        {"license_url": "http://creativecommons.org/licenses/by/4.0"},
    ],
)
def test_a_record_that_agrees_with_itself_may_train(changes):
    assert training_refusals(_edited(**changes)) == ()
