"""Public dataset entries, on a local folder of invented files."""

import pytest

from odat.public_data import DATASETS


def test_files_of_a_local_copy(tmp_path):
    ds = DATASETS["bosch_cnc_machining"]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.h5").write_bytes(b"x")
    files = ds.files(str(tmp_path))
    assert list(files) == ["data/a.h5"] and files["data/a.h5"] == b"x"
    with pytest.raises(AttributeError):  # reading only: the copy is never written
        files["data/a.h5"] = b"y"
    with pytest.raises(AttributeError):
        del files["data/a.h5"]
    with pytest.raises(FileNotFoundError, match=ds.source_url):
        ds.files(str(tmp_path / "absent"))


def test_every_entry_is_verified_and_only_plain_attribution_may_train():
    pytest.importorskip("foley")
    from odat.licensing import training_refusals

    may_train = {n for n, d in DATASETS.items() if not training_refusals(d.license)}
    assert may_train == {
        "bosch_cnc_machining",
        "hanoi_hust_bearing",
        "ottawa_bearing_varying_speed",
    }
    assert all(d.license.record.rights_verified for d in DATASETS.values())
