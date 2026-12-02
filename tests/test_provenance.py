"""진단·실행 코드 커밋 확인 바깥 동작 테스트 (Task T2.5 후속, T6.2 시작 조건).

`resolve_code_commit`은 `src/`·`scripts/`·`configs/`·`requirements.txt`를 마지막으로 바꾼 커밋을 돌려준다. 실행 기록(`results/`)·문서·노트북 커밋은
`HEAD`를 바꿔도 이 값을 바꾸지 않아, 같은 코드로 이어 돈 실행이 같은 `commit`(그래서 같은 `run_id`)을 갖는다.
`tmp_path`에 작은 git 저장소를 만들어 검증한다. git이 없는 환경에서는 건너뛴다.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from experiment_helpers import clone_repo, commit_file
from sr_pipeline.diagnosis.provenance import resolve_code_commit

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git이 없는 환경")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _init(root: Path, files: tuple[str, ...]) -> Path:
    for relative in files:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x = 1\n", encoding="utf-8")
    _git(root.parent, "init", "-q", str(root))
    _git(root, "add", ".")
    _git(root, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _init(
        tmp_path / "repo",
        ("src/module.py", "scripts/run.py", "configs/rules.yaml", "requirements.txt", "results/pilot/.gitkeep"),
    )


def test_clean_repo_returns_the_commit_that_last_changed_code(repo: Path) -> None:
    assert resolve_code_commit(repo) == _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("relative", ["results/runs/r1/summary.csv", "docs/03-plan.md", "notebooks/02_run.ipynb"])
def test_commits_that_only_touch_results_docs_or_notebooks_keep_the_code_commit(repo: Path, relative: str) -> None:
    """실행 기록·문서·노트북 커밋으로 HEAD가 바뀌어도 코드 커밋은 그대로라 run_id가 유지된다."""
    code_commit = resolve_code_commit(repo)

    new_head = commit_file(repo, relative, "x\n")

    assert new_head != code_commit
    assert resolve_code_commit(repo) == code_commit
    assert resolve_code_commit(repo, allow_dirty=True) == code_commit  # 깨끗한 트리라 -dirty도 붙지 않는다


@pytest.mark.parametrize(
    "relative", ["src/module.py", "scripts/run.py", "configs/rules.yaml", "requirements.txt", "src/new_module.py"]
)
def test_a_new_commit_in_code_config_or_dependencies_changes_the_code_commit(repo: Path, relative: str) -> None:
    before = resolve_code_commit(repo)
    commit_file(repo, "results/runs/r1/summary.csv", "x\n")

    new_code_commit = commit_file(repo, relative, "x = 2\n")

    assert new_code_commit != before
    assert resolve_code_commit(repo) == new_code_commit


@pytest.mark.parametrize(
    "relative", ["src/module.py", "scripts/run.py", "configs/rules.yaml", "requirements.txt", "src/new_module.py"]
)
def test_uncommitted_code_config_or_dependency_change_is_rejected(repo: Path, relative: str) -> None:
    (repo / relative).write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="커밋되지 않은 변경"):
        resolve_code_commit(repo)


def test_uncommitted_change_is_rejected_even_after_a_results_commit(repo: Path) -> None:
    commit_file(repo, "results/runs/r1/summary.csv", "x\n")
    (repo / "src" / "new_module.py").write_text("x = 2\n", encoding="utf-8")  # 추적되지 않는 새 파일
    with pytest.raises(RuntimeError, match="커밋되지 않은 변경"):
        resolve_code_commit(repo)


def test_result_files_do_not_count_as_code_changes(repo: Path) -> None:
    """진단·학습 결과가 생기는 results/는 코드가 아니므로 확인 대상이 아니다."""
    (repo / "results" / "pilot" / "pilot_train_settings.json").write_text("{}", encoding="utf-8")
    (repo / "results" / "pilot" / ".gitkeep").write_text("changed", encoding="utf-8")
    assert resolve_code_commit(repo) == _git(repo, "rev-parse", "HEAD")


def test_allow_dirty_marks_the_code_commit_not_head(repo: Path) -> None:
    code_commit = resolve_code_commit(repo)
    commit_file(repo, "results/runs/r1/summary.csv", "x\n")
    (repo / "src" / "module.py").write_text("x = 2\n", encoding="utf-8")

    assert resolve_code_commit(repo, allow_dirty=True) == code_commit + "-dirty"


def test_a_repository_without_any_code_commit_is_rejected(tmp_path: Path) -> None:
    """`src/`·`scripts/`·`configs/`·`requirements.txt`에 커밋 이력이 없으면 어느 코드로 돌았는지 가리킬 커밋이 없다."""
    only_results = _init(tmp_path / "only_results", ("results/pilot/.gitkeep", "docs/note.md"))
    with pytest.raises(RuntimeError, match="코드 경로"):
        resolve_code_commit(only_results)


def test_a_repository_without_any_commit_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    _git(tmp_path, "init", "-q", str(root))
    with pytest.raises(RuntimeError):
        resolve_code_commit(root)


def test_not_a_git_repository_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        resolve_code_commit(tmp_path)


def test_a_shallow_clone_is_rejected_because_its_code_commit_differs_from_a_full_clone(
    repo: Path, tmp_path: Path
) -> None:
    """같은 커밋이어도 `--depth 1` clone은 이력이 잘려 `git log`가 기록 커밋(tip)을 돌려준다 → run_id 접두사가 달라지므로 거부."""
    code_commit = resolve_code_commit(repo)
    new_head = commit_file(repo, "results/runs/r1/summary.csv", "x\n")
    full = clone_repo(repo, tmp_path / "full", shallow=False)
    shallow = clone_repo(repo, tmp_path / "shallow", shallow=True)

    assert resolve_code_commit(full) == code_commit
    assert _git(shallow, "log", "-n", "1", "--format=%H", "--", "src") == new_head != code_commit  # 거부하지 않으면 생길 불일치
    with pytest.raises(RuntimeError, match="얕은") as raised:
        resolve_code_commit(shallow)
    assert "git fetch --unshallow" in str(raised.value)


def test_a_shallow_clone_is_rejected_even_with_allow_dirty(repo: Path, tmp_path: Path) -> None:
    commit_file(repo, "results/runs/r1/summary.csv", "x\n")
    shallow = clone_repo(repo, tmp_path / "shallow", shallow=True)

    with pytest.raises(RuntimeError, match="얕은"):
        resolve_code_commit(shallow, allow_dirty=True)
    (shallow / "requirements.txt").write_text("torch>=2.2\n", encoding="utf-8")  # 커밋되지 않은 변경이 있어도 얕은 clone이 먼저 거부
    with pytest.raises(RuntimeError, match="얕은"):
        resolve_code_commit(shallow, allow_dirty=True)


def test_unshallowing_a_shallow_clone_makes_it_usable_again(repo: Path, tmp_path: Path) -> None:
    code_commit = resolve_code_commit(repo)
    commit_file(repo, "results/runs/r1/summary.csv", "x\n")
    shallow = clone_repo(repo, tmp_path / "shallow", shallow=True)
    with pytest.raises(RuntimeError, match="얕은"):
        resolve_code_commit(shallow)

    _git(shallow, "fetch", "-q", "--unshallow")

    assert resolve_code_commit(shallow) == code_commit


def test_a_full_clone_returns_the_same_code_commit_as_the_original(repo: Path, tmp_path: Path) -> None:
    commit_file(repo, "results/runs/r1/summary.csv", "x\n")
    full = clone_repo(repo, tmp_path / "full", shallow=False)

    assert resolve_code_commit(full) == resolve_code_commit(repo)


def test_allow_dirty_marks_an_uncommitted_requirements_change(repo: Path) -> None:
    code_commit = resolve_code_commit(repo)
    commit_file(repo, "results/runs/r1/summary.csv", "x\n")
    (repo / "requirements.txt").write_text("torch>=2.2\n", encoding="utf-8")

    assert resolve_code_commit(repo, allow_dirty=True) == code_commit + "-dirty"
    with pytest.raises(RuntimeError, match="requirements.txt"):
        resolve_code_commit(repo)


def test_error_messages_list_files_without_a_trailing_slash(repo: Path, tmp_path: Path) -> None:
    """경로 목록은 폴더에만 `/`를 붙인다: `src/·scripts/·configs/·requirements.txt`."""
    (repo / "src" / "module.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError) as dirty:
        resolve_code_commit(repo)
    only_results = _init(tmp_path / "only_results", ("results/pilot/.gitkeep",))
    with pytest.raises(RuntimeError) as no_history:
        resolve_code_commit(only_results)

    for message in (str(dirty.value), str(no_history.value)):
        assert "src/·scripts/·configs/·requirements.txt" in message
        assert "requirements.txt/" not in message


def _merge_no_ff(repo: Path, branch: str) -> str:
    """GitHub의 "Create a merge commit"과 같은 병합 커밋을 만들어 새 HEAD를 돌려준다."""
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "merge", "-q", "--no-ff", "-m", "merge", branch)
    return _git(repo, "rev-parse", "HEAD")


def test_merging_a_code_branch_into_a_docs_only_main_keeps_the_branch_code_commit(repo: Path) -> None:
    """PR을 병합 커밋으로 넣고 그 사이 main에 코드 변경이 없었으면, 병합 뒤에도 브랜치에서 확인한 코드 커밋이 그대로다."""
    main = _git(repo, "branch", "--show-current")
    _git(repo, "checkout", "-q", "-b", "feature")
    branch_code_commit = commit_file(repo, "src/module.py", "x = 2\n")
    commit_file(repo, "docs/03-plan.md", "branch note\n")
    _git(repo, "checkout", "-q", main)
    commit_file(repo, "notebooks/02_run.ipynb", "{}\n")

    merge_commit = _merge_no_ff(repo, "feature")

    assert merge_commit != branch_code_commit
    assert resolve_code_commit(repo) == branch_code_commit


def test_merging_when_both_sides_changed_code_makes_the_merge_commit_the_code_commit(repo: Path) -> None:
    """양쪽이 모두 코드를 바꿨으면 병합 결과 코드는 어느 부모와도 달라서 병합 커밋이 새 코드 커밋이 된다."""
    main = _git(repo, "branch", "--show-current")
    _git(repo, "checkout", "-q", "-b", "feature")
    branch_code_commit = commit_file(repo, "src/module.py", "x = 2\n")
    _git(repo, "checkout", "-q", main)
    main_code_commit = commit_file(repo, "scripts/run.py", "y = 2\n")

    merge_commit = _merge_no_ff(repo, "feature")

    assert resolve_code_commit(repo) == merge_commit
    assert merge_commit not in (branch_code_commit, main_code_commit)
