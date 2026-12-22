"""Dataset licence records and the training-use gate.

A dataset's licence travels with it as a :class:`DatasetLicense`: the originator's
URL, a snapshot of the terms as they were read, and a ``foley.LicenseRecord``
(licence id and derived permissions; the licence policy is foley's, not a second
one). :func:`check_training_use` refuses training on a dataset unless its terms
allow it, or the caller overrides with a reason, which is recorded.

Needs the ``foley`` package: ``pip install "odat[licences]"``.

A licence id that is non-commercial (``'CC-BY-NC-4.0'``), no-derivatives
(``'CC-BY-ND-4.0'``), share-alike, unknown, or evaluation/research only
(``'research-only'``) does not allow training. So does a record nobody verified.
"""

import json
import os
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Callable, Optional

#: Licence id to use for benchmarks published for evaluation only
EVALUATION_ONLY = "research-only"


def _foley():
    try:
        from foley.base import LicenseRecord
        from foley import licensing
    except ImportError as e:
        raise ImportError(
            'Dataset licences need foley: pip install "odat[licences]"'
        ) from e
    return LicenseRecord, licensing


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
        that ``license_id`` states them. None means unverified: no training.

    >>> bench = dataset_license(
    ...     'some_bench', EVALUATION_ONLY, source_url='https://example.org/bench'
    ... )
    >>> bench.record.ai_training_ok
    False
    """
    LicenseRecord, licensing = _foley()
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
    """
    _, licensing = _foley()
    record = dataset.record
    derived = licensing.apply_license_flags(replace(record))
    refusals = []
    if not record.rights_verified:
        refusals.append("the licence has not been verified")
    if not licensing.ai_use_permitted(
        record, commercial=commercial, open_source_model=open_source_model
    ) or not (derived.ai_training_ok):
        refusals.append(f"licence {record.license_id!r} does not allow AI training")
    if commercial and not (record.commercial_ok and derived.commercial_ok):
        refusals.append(f"licence {record.license_id!r} does not allow commercial use")
    return tuple(refusals)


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
        refusals=refusals,
        override_reason=reason if refusals else None,
        decided_at=_now(),
    )
    if refusals:
        record_override(use)
    return use
