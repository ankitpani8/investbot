"""Files the code needs must be in git: an ignored one works here and is missing everywhere else."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_data_file_inside_the_package_is_ignored():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "ls-files", "--others", "--ignored", "--exclude-standard", "investbot", "config", "tools", "scripts"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    left_out = [x for x in out if "__pycache__" not in x and Path(x).suffix in {".csv", ".json", ".yaml", ".yml", ".md", ".txt", ".parquet", ".sh", ".py"}]
    assert not left_out, f"ignored by git, so missing on every other machine: {left_out}"
