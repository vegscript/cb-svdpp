from pathlib import Path

from recsys_lab.utils.paths import discover_repo_root, repo_health_snapshot


def test_discover_repo_root_finds_project_root() -> None:
    start = Path(__file__).resolve().parent
    root = discover_repo_root(start)
    assert (root / "pyproject.toml").exists()
    assert root == start.parents[1]


def test_discovery_ignores_nested_python_project(tmp_path: Path) -> None:
    nested = tmp_path / "example"
    nested.mkdir()
    (nested / "pyproject.toml").touch()
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "schema" / "reporting").mkdir(parents=True)
    assert discover_repo_root(nested) == tmp_path


def test_repo_health_snapshot_contains_required_paths() -> None:
    root = discover_repo_root(Path(__file__).resolve().parent)
    snapshot = repo_health_snapshot(root)
    assert snapshot["configs"] is True
    assert snapshot["docs"] is True
    assert snapshot["schema"] is True
