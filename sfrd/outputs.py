"""Write experiment outputs without overwriting the tracked, frozen copies.

When a result file already exists (for example a committed manifest or results JSON), a rerun writes
to `<same directory>/reruns/<same name>` instead, so the frozen evidence stays byte-identical and the
two can be compared. `reruns/` directories are git-ignored. Set SFRD_OVERWRITE_FROZEN=1 to overwrite
deliberately.
"""

import os
import sys
from pathlib import Path


def output_path(path):
    path = Path(path)
    if path.exists() and os.environ.get("SFRD_OVERWRITE_FROZEN") != "1":
        alt = path.parent / "reruns" / path.name
        alt.parent.mkdir(parents=True, exist_ok=True)
        print(f"note: {path} exists; writing this run to {alt}", file=sys.stderr)
        return alt
    return path


def latest(path):
    """The rerun copy of a file if one exists, otherwise the tracked file."""
    path = Path(path)
    alt = path.parent / "reruns" / path.name
    return alt if alt.exists() else path
