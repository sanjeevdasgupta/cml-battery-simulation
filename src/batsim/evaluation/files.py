"""Names and format of the result files.

The result of every replication is the largest file a run writes, so
it is saved compressed with gzip; summaries and metadata stay as plain
text. pandas reads the compressed files directly. The gzip header is
written without a time stamp, so that identical results give an
identical file and an unchanged rerun shows no change in git.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPLICATIONS_SUFFIX = "_replications.csv.gz"
"""End of the name of every file of per-replication results."""


def replications_path(folder: Path, prefix: str) -> Path:
    """Return the path of a file of per-replication results.

    Parameters
    ----------
    folder : pathlib.Path
        Results folder.
    prefix : str
        Start of the file name, such as ``"base_S0"`` or
        ``"base_S0_group_effects"``.

    Returns
    -------
    pathlib.Path
        ``folder / (prefix + REPLICATIONS_SUFFIX)``.
    """
    return folder / f"{prefix}{REPLICATIONS_SUFFIX}"


def write_replications(results: pd.DataFrame, path: Path) -> None:
    """Write per-replication results as a gzip-compressed CSV file.

    Parameters
    ----------
    results : pandas.DataFrame
        Results to write, without their index.
    path : pathlib.Path
        Destination, ending in ``REPLICATIONS_SUFFIX``.
    """
    results.to_csv(
        path, index=False, compression={"method": "gzip", "mtime": 0}
    )
