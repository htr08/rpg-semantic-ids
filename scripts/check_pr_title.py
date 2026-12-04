"""Kiểm tra tiêu đề PR theo Conventional Commits (plan mục 8.2). File tự viết, dùng trong .github/workflows/pr-title.yml."""

import re
import sys

TYPES = ("feat", "fix", "docs", "test", "chore", "ci", "exp", "refactor", "perf", "style", "build", "revert")
PATTERN = re.compile(r"^(" + "|".join(TYPES) + r")(\([a-z0-9_./-]+\))?!?: \S.*$")


def check_title(title):
    """Trả về None nếu hợp lệ, ngược lại trả về thông báo lỗi."""
    if "\n" in title or not PATTERN.match(title.strip()):
        return (
            f"Tiêu đề PR không theo Conventional Commits: {title!r}\n"
            f"Dạng đúng: <type>(<scope>)?: <mô tả>, type thuộc {', '.join(TYPES)}.\n"
            "Ví dụ: feat: add prefixspan mining | fix(adapter): id order | exp: rpg pq seed42"
        )
    return None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("Cách dùng: python scripts/check_pr_title.py \"<tiêu đề PR>\"", file=sys.stderr)
        return 2
    error = check_title(argv[0])
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
