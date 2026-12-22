"""Public machine-sound and vibration datasets, each with the licence it came with.

A :class:`PublicDataset` says where a dataset comes from, what its originator wrote
about its terms (quoted, with the date it was read) and gives the files of a local
copy. Nothing is downloaded: get the files from :attr:`PublicDataset.source_url`.

>>> bosch = DATASETS['bosch_cnc_machining']
>>> bosch.license_id
'CC-BY-4.0'

Its :attr:`~PublicDataset.license` record (which needs the ``licences`` extra) is
what :func:`odat.licensing.check_training_use` takes::

    check_training_use(bosch.license)
    # the terms cover the repository's data folder only; its code has another licence
    for name, content in bosch.files('~/data/CNC_Machining/data').items():
        ...
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class PublicDataset:
    """One public dataset: its origin, its terms and the files of a local copy.

    :param terms: The terms as the originator wrote them on ``source_url``; they may
        cover only part of what is there
    :param verified_at: The date ``terms`` were read there
    """

    name: str
    license_id: str
    source_url: str
    terms: str
    verified_at: str

    @property
    def license(self):
        """The :class:`~odat.licensing.DatasetLicense` of this dataset."""
        from odat.licensing import dataset_license

        return dataset_license(
            self.name,
            self.license_id,
            source_url=self.source_url,
            terms_snapshot=self.terms,
            verified_at=self.verified_at,
        )

    def files(self, root=None):
        """The files of a local copy, as a read-only mapping from path to bytes.

        :param root: The folder holding the copy (default: ``<ODAT_DIR>/<name>``)
        :raises FileNotFoundError: if there is no such folder
        """
        from dol import FilesReader

        if root is None:
            from odat import ojoin

            root = ojoin(self.name)
        root = os.path.abspath(os.path.expanduser(root))
        if not os.path.isdir(root):
            raise FileNotFoundError(
                f"No folder {root}. Get {self.name!r} from {self.source_url} "
                "and put its files there."
            )
        return FilesReader(root)


DATASETS = {
    d.name: d
    for d in (
        PublicDataset(
            name="mimii",
            license_id="CC-BY-SA-4.0",
            source_url="https://zenodo.org/records/3384388",
            terms=(
                "This dataset is made available by Hitachi, Ltd. under a Creative "
                "Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) "
                "license."
            ),
            verified_at="2026-12-22",
        ),
        PublicDataset(
            name="bosch_cnc_machining",
            license_id="CC-BY-4.0",
            source_url="https://github.com/boschresearch/CNC_Machining",
            terms=(
                "The dataset created for the research located in the directory "
                "[data](data) are licensed under a [Creative Commons Attribution 4.0 "
                "International License](http://creativecommons.org/licenses/by/4.0/) "
                "(CC-BY-4.0)."
            ),
            verified_at="2026-12-22",
        ),
        PublicDataset(
            name="ottawa_bearing_varying_speed",
            license_id="CC-BY-4.0",
            source_url="https://data.mendeley.com/datasets/v43hmbwxpm/2",
            # the licence's name, then its description, both as Mendeley gives them
            terms=(
                "Creative Commons Attribution 4.0 International (CC BY 4.0): You can "
                "share, copy and modify this dataset so long as you give appropriate "
                "credit, provide a link to the CC BY license, and indicate if changes "
                "were made, but you may not do so in a way that suggests the rights "
                "holder has endorsed you or your use of the dataset. Note that further "
                "permission may be required for any content within the dataset that "
                "is identified as belonging to a third party."
            ),
            verified_at="2026-12-22",
        ),
        PublicDataset(
            name="hust_bearing",
            license_id="CC-BY-4.0",
            source_url="https://data.mendeley.com/datasets/cbv7jyx4p9/3",
            # the licence's name, then its description, both as Mendeley gives them
            terms=(
                "Creative Commons Attribution 4.0 International (CC BY 4.0): You can "
                "share, copy and modify this dataset so long as you give appropriate "
                "credit, provide a link to the CC BY license, and indicate if changes "
                "were made, but you may not do so in a way that suggests the rights "
                "holder has endorsed you or your use of the dataset. Note that further "
                "permission may be required for any content within the dataset that "
                "is identified as belonging to a third party."
            ),
            verified_at="2026-12-22",
        ),
    )
}
