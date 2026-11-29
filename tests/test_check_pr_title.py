"""Kiểm tra bộ kiểm tra tiêu đề PR (scripts/check_pr_title.py)."""
import pytest

from scripts.check_pr_title import check_title, main


@pytest.mark.parametrize("title", [
    "feat: add prefixspan mining",
    "fix: adapter id order",
    "exp: rpg pq seed42",
    "feat(rq1): add PQ and permuted random tokenizers",
    "fix(adapter)!: đổi định dạng file semantic id",
    "ci: install prefixspan so PrefixSpan tests run",
    "docs: fix command in README section for RQ2 figures",
    "revert: feat: add prefixspan mining",
])
def test_valid_titles(title):
    assert check_title(title) is None


@pytest.mark.parametrize("title", [
    "",
    "dm/rule token alignment",                  # tên branch, không phải tiêu đề
    "Update reports/decisions.md",
    "feat add prefixspan",                      # thiếu dấu hai chấm
    "feat:no space",                            # thiếu khoảng trắng sau dấu hai chấm
    "feat:  ",                                  # mô tả rỗng
    "Feat: viết hoa type",
    "feature: sai type",
    "feat(): scope rỗng",
    "feat(Adapter): scope viết hoa",
    'git commit -m "docs: add project charter"',
    "feat: dòng một\nfeat: dòng hai",
])
def test_invalid_titles(title):
    assert check_title(title) is not None


def test_main_exit_codes(capsys):
    assert main(["feat: ok"]) == 0
    assert main(["bad title"]) == 1
    assert "Conventional Commits" in capsys.readouterr().err
    assert main([]) == 2
