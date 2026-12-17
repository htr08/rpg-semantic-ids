import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import behavior_ids, tokenizer  # noqa: E402

BEHAVIOR_COMMANDS = {"trial", "control", "compare"}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in BEHAVIOR_COMMANDS:
        return behavior_ids.main(argv)
    return tokenizer.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
