"""Dataset licence records and the training-use gate.

A dataset's licence travels with it as a :class:`DatasetLicense`: the originator's
URL, a snapshot of the terms as they were read, and a ``foley.LicenseRecord``
(licence id and derived permissions; the licence policy is foley's, not a second
one). :func:`check_training_use` refuses training on a dataset unless its terms
allow it, or the caller overrides with a reason, which is recorded.

Needs the ``foley`` package (the ``licences`` extra of ``odat``).

A licence id that is non-commercial (``'CC-BY-NC-4.0'``), no-derivatives
(``'CC-BY-ND-4.0'``), share-alike, unknown (to foley) or evaluation/research only
(``'research-only'``) does not allow training. Neither does a record without a
source URL, a terms snapshot and the date someone checked them.

The gate does not read the snapshot: that it says what ``license_id`` says is what
the person giving ``verified_at`` attests.
"""

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Optional

#: Licence id to use for benchmarks published for evaluation only
EVALUATION_ONLY = "research-only"


def _foley():
    try:
        from foley.base import LicenseRecord
        from foley import licensing
    except ImportError as e:
        raise ImportError("Dataset licences need foley: pip install foley") from e
    return LicenseRecord, licensing


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _checked_date(verified_at) -> Optional[str]:
    """``verified_at`` if it is an ISO-8601 date that has come; None if blank."""
    if verified_at is None:
        return None
    if not isinstance(verified_at, str):
        raise TypeError(f"verified_at must be an ISO-8601 string: {verified_at!r}")
    text = verified_at.strip()
    if not text:
        return None
    day = date.fromisoformat(text[:10])
    if len(text) > 10:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    # one day of slack: the reader's time zone may be ahead of UTC
    if day > datetime.now(timezone.utc).date() + timedelta(days=1):
        raise ValueError(f"verified_at is in the future: {verified_at!r}")
    return text


@dataclass(frozen=True)
class DatasetLicense:
    """What is known about the terms of one dataset.

    Make one with :func:`dataset_license`.
    """

    name: str
    record: "foley.base.LicenseRecord"  # noqa: F821
    terms_snapshot: str = ""


def dataset_license(
    name: str,
    license_id: str = "unknown",
    *,
    source_url: str,
    terms_snapshot: str = "",
    verified_at: Optional[str] = None,
) -> DatasetLicense:
    """A dataset's licence record, its permissions derived from ``license_id``.

    :param name: Name of the dataset
    :param license_id: SPDX id, or one of foley's ids (see ``EVALUATION_ONLY``)
    :param source_url: The originator's page for the dataset
    :param terms_snapshot: The terms text as read on that page
    :param verified_at: ISO-8601 date on which someone read the terms and checked
        that ``license_id`` states them. None or blank means unverified: no training.
    :raises ValueError: if ``verified_at`` is not a date, or is in the future

    >>> bench = dataset_license(
    ...     'some_bench', EVALUATION_ONLY, source_url='https://example.org/bench'
    ... )
    >>> bench.record.ai_training_ok
    False
    """
    LicenseRecord, licensing = _foley()
    verified_at = _checked_date(verified_at)
    record = LicenseRecord(
        source=name,
        license_id=license_id,
        source_url=source_url,
        rights_verified=verified_at is not None,
        verified_at=verified_at,
    )
    licensing.apply_license_flags(record)
    return DatasetLicense(name, record, terms_snapshot)


@dataclass(frozen=True)
class TrainingUse:
    """The decision that let a training use go ahead."""

    name: str
    license_id: str
    source_url: Optional[str]
    commercial: bool
    open_source_model: bool
    verified_at: Optional[str] = None
    terms_sha256: Optional[str] = None
    refusals: tuple = ()
    override_reason: Optional[str] = None
    decided_at: str = ""


class TrainingUseRefused(PermissionError):
    """The dataset's terms do not allow the training use asked for."""


def training_refusals(
    dataset: DatasetLicense, *, commercial: bool = True, open_source_model: bool = False
) -> tuple:
    """Why ``dataset`` may not be trained on (an empty tuple: it may).

    A permission needs both the record's own flag and what ``license_id`` derives,
    so a record can narrow its licence but a hand-set flag cannot widen it.
    A stated AI preference or a Creative Commons ``license_url`` that disagrees with
    the licence id also refuses.
    """
    _, licensing = _foley()
    for name, value in (
        ("commercial", commercial),
        ("open_source_model", open_source_model),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be True or False: {value!r}")
    use = dict(commercial=commercial, open_source_model=open_source_model)
    record = dataset.record
    license_id = record.license_id
    derived = licensing.apply_license_flags(replace(record))
    refusals = []
    if record.ai_training_ok is not True:  # "no" is truthy
        refusals.append("the record does not say AI training is allowed")

    try:
        verified_at = _checked_date(record.verified_at)
    except (TypeError, ValueError):
        verified_at = None
    if record.rights_verified is not True or verified_at is None:
        refusals.append("the licence has not been verified")
    if not (record.source_url or "").strip():
        refusals.append("there is no source URL")
    if not (dataset.terms_snapshot or "").strip():
        refusals.append("there is no snapshot of the terms")
    for some_id in (license_id, *licensing.derived_license_ids(record)):
        if some_id in licensing.UNASSERTABLE_LICENSE_IDS:
            refusals.append(f"{some_id!r} is not a grant of rights")

    preference_override, preference_scope = licensing.ai_scope_from_gen_ai_preference(
        record.gen_ai_preference
    )
    preferred = replace(record, ai_training_scope=preference_scope)
    if (
        preference_override is False
        or not licensing.ai_use_permitted(record, **use)
        or not (derived.ai_training_ok and licensing.ai_use_permitted(preferred, **use))
    ):
        refusals.append(f"licence {license_id!r} does not allow this AI training")
    if commercial and not (record.commercial_ok is True and derived.commercial_ok):
        refusals.append(f"licence {license_id!r} does not allow commercial use")
    if commercial and record.revenue_cap_usd is not None:
        refusals.append(
            f"commercial use is capped at a revenue of {record.revenue_cap_usd} USD, "
            "which this gate cannot check"
        )

    refusals.extend(_contradicting_labels(record, licensing))
    return tuple(refusals)


#: The restrictions a licence's name or link can state, by the id's token: as words,
#: and as letters run together (``BY-NC4.0``, ``NCSA``, ``N.C.``). Erring toward
#: finding one: a wrong refusal can be overridden, a wrong permission cannot be undone
_RESTRICTIONS = {
    "NC": (
        r"\bnc\b",
        r"bync|ccnc|noncommercial|nocommercial|notforcommercial|researchonly",
    ),
    "ND": (r"\bnd\b", r"bynd|ncnd|noderiv|nonderiv"),
    "SA": (r"\bsa\b", r"bysa|ncsa|sharealike"),
}

#: The part of a Creative Commons link that names the licence (a port, a ``deed`` or
#: ``legalcode`` page and a query after it do not change which one)
_CC_PATH = r"creativecommons\.org/(licenses|publicdomain)/([a-z+-]+)(/\d+\.\d+)?"


def _contradicting_labels(record, licensing):
    """Names and links on ``record`` that say another licence than its ``license_id``.

    A name is not parsed (there are too many ways to write one): it contradicts when
    it states a restriction the id lacks. A Creative Commons link is compared, version
    included when the link gives one.
    """
    license_id = record.license_id or "unknown"
    held = set(license_id.upper().split("-"))
    for field in ("license_name", "license_url"):
        text = getattr(record, field) or ""
        words = re.sub(r"[^a-z0-9]+", " ", text.lower())
        letters = re.sub(r"[^a-z]+", "", text.lower())
        for token, (word, run) in _RESTRICTIONS.items():
            if token not in held and (
                re.search(word, words) or re.search(run, letters)
            ):
                yield f"{field} {text!r} states {token}, which {license_id!r} does not"
    for field in ("license_url", "license_name", "source_url"):
        text = getattr(record, field) or ""
        link = re.search(_CC_PATH, text.lower())
        if link:
            kind, name, version = link.groups()
            said, _ = licensing.license_id_from_cc_url(
                f"https://creativecommons.org/{kind}/{name}{version or ''}/"
            )
            expected = license_id
            if not version:
                said, expected = (
                    re.sub(r"-\d+(\.\d+)?$", "", i) for i in (said, expected)
                )
            if said != expected:
                yield f"{field} {text!r} does not match {license_id!r}"
        elif field == "license_url" and "creativecommons.org" in text.lower():
            yield f"{field} {text!r} names no licence"


def _default_log_path():
    data_home = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return os.path.join(
        os.path.expanduser(data_home), "odat", "training_overrides.jsonl"
    )


def log_to_file(use: TrainingUse, path: Optional[str] = None):
    """Append ``use`` as a JSON line (default: in ``~/.local/share/odat``)."""
    path = path or _default_log_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(use)) + "\n")


def check_training_use(
    dataset: DatasetLicense,
    *,
    commercial: bool = True,
    open_source_model: bool = False,
    override_reason: Optional[str] = None,
    record_override: Callable[[TrainingUse], object] = log_to_file,
) -> TrainingUse:
    """Allow a training use of ``dataset``, or raise :class:`TrainingUseRefused`.

    :param commercial: Whether the purpose is commercial
    :param open_source_model: Whether the trained model is open source
    :param override_reason: Why to go ahead despite a refusal (for example a written
        permission from the rights holder)
    :param record_override: Called with the decision when a refusal is overridden.
        If it raises, the use is not allowed.

    >>> bench = dataset_license(
    ...     'some_bench', EVALUATION_ONLY, source_url='https://example.org/bench'
    ... )
    >>> try:
    ...     check_training_use(bench)
    ... except TrainingUseRefused:
    ...     print('refused')
    refused
    >>> log = []
    >>> use = check_training_use(
    ...     bench, override_reason='written permission', record_override=log.append
    ... )
    >>> log == [use]
    True
    """
    refusals = training_refusals(
        dataset, commercial=commercial, open_source_model=open_source_model
    )
    reason = (override_reason or "").strip()
    if refusals and not reason:
        raise TrainingUseRefused(
            f"No training on {dataset.name!r}: {'; '.join(refusals)}. "
            "Pass override_reason=... if you have grounds to go ahead."
        )
    use = TrainingUse(
        name=dataset.name,
        license_id=dataset.record.license_id,
        source_url=dataset.record.source_url,
        commercial=commercial,
        open_source_model=open_source_model,
        verified_at=dataset.record.verified_at,
        terms_sha256=hashlib.sha256(
            (dataset.terms_snapshot or "").encode("utf-8")
        ).hexdigest(),
        refusals=refusals,
        override_reason=reason if refusals else None,
        decided_at=_now(),
    )
    if refusals:
        record_override(use)
    return use
