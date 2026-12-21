"""Runtime code must not depend on the authors' cluster filesystem."""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_sources_have_no_cluster_paths():
    if not (ROOT / "source").is_dir():
        pytest.skip("simulator sources are not in this archive")
    bad = []
    for top in ("src", "source", "scripts"):
        for path in (ROOT / top).rglob("*.py"):
            if path.name.startswith("test_"):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"""["'](/scratch\d?|/lustre)/""", line.split("#", 1)[0]):
                    bad.append(f"{path.relative_to(ROOT)}:{number}")
    assert not bad, bad
