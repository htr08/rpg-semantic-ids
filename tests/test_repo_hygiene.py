"""Kiểm tra vệ sinh repo mà plan yêu cầu nhưng trước đây chỉ dựa vào việc nhớ: CI, log thí nghiệm, file bị cấm,
notebook, quy ước tên file, run_all.sh và file chia dữ liệu dùng chung."""
import csv
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def tracked_files():
    """Danh sách file đã được git theo dõi; bỏ qua test nếu không chạy trong một git repo."""
    try:
        out = subprocess.run(
            ["git", "-c", "core.quotepath=off", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("không chạy trong git repo")
    # Chỉ giữ file còn tồn tại trên đĩa (file đã xóa nhưng chưa commit vẫn nằm trong index).
    return [p for p in out.decode("utf-8").split("\0") if p and (ROOT / p).is_file()]


def parse_pins(path):
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==(\S+)", line)
        assert match, f"{path.name}: dòng không phải dạng tên==phiên_bản: {line!r}"
        pins[re.sub(r"[-_.]+", "-", match.group(1)).lower()] = match.group(2)
    return pins


# --- CI ---

def test_ci_requirements_are_pinned_like_requirements_txt():
    ci, full = parse_pins(ROOT / "requirements-ci.txt"), parse_pins(ROOT / "requirements.txt")
    assert "pytest" in ci
    missing = sorted(set(ci) - set(full))
    assert not missing, f"gói có trong requirements-ci.txt nhưng không có trong requirements.txt: {missing}"
    mismatched = {k: (ci[k], full[k]) for k in ci if ci[k] != full[k]}
    assert not mismatched, f"phiên bản lệch giữa requirements-ci.txt và requirements.txt: {mismatched}"


def test_ci_requirements_exclude_heavy_packages():
    heavy = {"torch", "recbole", "transformers", "sentence-transformers", "kmeans-pytorch", "faiss-gpu"}
    assert not heavy & set(parse_pins(ROOT / "requirements-ci.txt"))


def test_ci_workflow_runs_pytest_on_pull_requests_with_committed_requirements():
    text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    triggers = workflow.get("on", workflow.get(True))  # YAML đọc khóa `on` thành True
    assert "pull_request" in triggers
    assert "main" in triggers["push"]["branches"]
    steps = workflow["jobs"]["test"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    assert "pip install -r requirements-ci.txt" in commands
    assert re.search(r"^\s*pytest\b", commands, re.M)
    assert "grep -E" not in text, "không tạo requirements-ci.txt bằng grep trong workflow: sửa file đã commit"
    versions = workflow["jobs"]["test"]["strategy"]["matrix"]["python-version"]
    assert "3.10" in versions, "plan yêu cầu Python 3.10+, CI phải kiểm tra mức thấp nhất"


def test_pr_title_workflow_passes_title_through_env():
    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-title.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["check"]["steps"]
    run_steps = [s for s in steps if "run" in s]
    assert any("scripts/check_pr_title.py" in s["run"] for s in run_steps)
    assert all("github.event" not in s["run"] for s in run_steps), "không nhúng dữ liệu PR trực tiếp vào lệnh shell"


# --- experiments/log.csv ---

LOG_COLUMNS = [
    "run_name", "config", "seed", "gpu_hours",
    "val_recall@5", "val_recall@10", "val_ndcg@5", "val_ndcg@10",
    "test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10",
    "notebook_url", "notes",
]


def read_log():
    with (ROOT / "experiments/log.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_experiment_log_has_fixed_schema_and_unique_runs():
    rows = read_log()
    assert rows[0] == LOG_COLUMNS
    body = rows[1:]
    assert body
    bad = [(n, len(r)) for n, r in enumerate(body, start=2) if len(r) != len(LOG_COLUMNS)]
    assert not bad, f"dòng sai số cột (dòng, số cột): {bad}"
    names = [r[0] for r in body]
    assert all(names), "run_name rỗng"
    assert len(names) == len(set(names)), f"run_name trùng: {sorted({n for n in names if names.count(n) > 1})}"
    assert all(r[1].strip() for r in body), "mỗi run phải ghi config"


def test_experiment_log_values_are_numeric_where_expected():
    errors = []
    for number, row in enumerate(read_log()[1:], start=2):
        record = dict(zip(LOG_COLUMNS, row))
        # Một dòng tổng hợp nhiều seed (phân tích gộp, không phải lần train) ghi dạng "42,43,44".
        if record["seed"].strip() and not re.fullmatch(r"\d+(,\d+)*", record["seed"].strip()):
            errors.append((number, "seed", record["seed"]))
        for column in ["gpu_hours"] + LOG_COLUMNS[4:12]:
            value = record[column].strip()
            if not value:
                continue
            try:
                number_value = float(value)
            except ValueError:
                errors.append((number, column, value))
                continue
            if number_value < 0 or (column != "gpu_hours" and number_value > 1):
                errors.append((number, column, value))
    assert not errors, f"giá trị bất thường (dòng, cột, giá trị): {errors}"


# --- Dữ liệu và file bị cấm ---

FORBIDDEN_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".pkl", ".pickle", ".h5", ".parquet",
                      ".faiss", ".index", ".gz", ".npz", ".npy")
MAX_TRACKED_BYTES = 2_000_000


def test_no_raw_data_embeddings_or_checkpoints_are_tracked():
    offenders = []
    for path in tracked_files():
        if path.startswith("third_party/"):
            continue
        shared_split = path.startswith("data/splits/") and path.endswith((".npy", ".npz"))
        if path.lower().endswith(FORBIDDEN_SUFFIXES) and not shared_split:
            offenders.append(path)
        if path.startswith(("data/raw/", "data/processed/")) and not path.endswith(".gitkeep"):
            offenders.append(path)
    assert not offenders, f"file không được commit (plan 8.1): {sorted(set(offenders))}"


def test_no_large_tracked_files():
    large = {p: (ROOT / p).stat().st_size for p in tracked_files()
             if not p.startswith("third_party/") and (ROOT / p).stat().st_size > MAX_TRACKED_BYTES}
    assert not large, f"file lớn hơn {MAX_TRACKED_BYTES} byte được commit: {large}"


def test_notebooks_have_no_outputs():
    dirty = []
    for path in tracked_files():
        if not path.endswith(".ipynb"):
            continue
        notebook = json.loads((ROOT / path).read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("outputs") or cell.get("execution_count"):
                dirty.append(f"{path} (cell {index})")
    assert not dirty, f"notebook còn output, chạy `nbstripout <file>` trước khi commit: {dirty}"


NAME_PATTERN = re.compile(r"[a-z0-9_]+(\.[a-z0-9_]+)*")
NAME_ROOTS = ("adapters/", "configs/", "data/", "docs/", "experiments/", "notebooks/", "reports/", "scripts/", "src/",
              "tests/")
# Đã được báo cáo, config hoặc log tham chiếu theo đúng tên này; đổi tên thì phải sửa mọi nơi tham chiếu.
NAME_EXCEPTIONS = {
    "reports/rq1/ID_MANIFEST.json",
    "reports/behavior/ID_MANIFEST.json",
    "reports/behavior/README.md",
}


def test_file_names_are_lowercase_ascii_snake_case():
    offenders = []
    for path in tracked_files():
        if not path.startswith(NAME_ROOTS) or path in NAME_EXCEPTIONS:
            continue
        for part in path.split("/"):
            if part.startswith("."):  # .gitkeep
                continue
            if not NAME_PATTERN.fullmatch(part):
                offenders.append(path)
                break
    assert not offenders, f"tên file không theo snake_case không dấu (plan 8.1): {offenders}"


# --- run_all.sh ---

def active_lines(script):
    return [line.strip() for line in script.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def test_run_all_script_is_strict_and_valid_bash():
    script = ROOT / "scripts/run_all.sh"
    assert "set -euo pipefail" in active_lines(script)
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("không có bash")
    result = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_run_all_script_only_calls_existing_entry_points():
    missing = []
    for line in active_lines(ROOT / "scripts/run_all.sh"):
        for target in re.findall(r"\bpython3?\s+(scripts/\S+\.py)", line):
            if not (ROOT / target).is_file():
                missing.append(target)
        for module in re.findall(r"\bpython3?\s+-m\s+([\w.]+)", line):
            if not (ROOT / (module.replace(".", "/") + ".py")).is_file():
                missing.append(module)
        for config in re.findall(r"--config\s+(\S+)", line):
            if not (ROOT / config).is_file():
                missing.append(config)
    assert not missing, f"run_all.sh gọi file không tồn tại: {missing}"


# --- Cấu hình ---

def test_configs_are_parseable():
    for path in tracked_files():
        if not path.startswith("configs/"):
            continue
        text = (ROOT / path).read_text(encoding="utf-8")
        if path.endswith(".json"):
            json.loads(text)
        elif path.endswith((".yaml", ".yml")):
            assert yaml.safe_load(text) is not None, path


# --- File chia dữ liệu dùng chung ---

SPLITS = ROOT / "data/splits"


def test_committed_split_matches_manifest_checksum():
    manifest = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["artifacts"]["leave_last_out.csv"]
    data = (SPLITS / "leave_last_out.csv").read_bytes()
    assert len(data) == expected["size_bytes"]
    assert hashlib.sha256(data).hexdigest() == expected["sha256"], "file chia dữ liệu bị sửa nhưng manifest chưa cập nhật"


def test_committed_split_is_leave_last_out_without_overlap():
    """Mỗi user: validation ngay sau train, test ngay sau validation; các user nối liền nhau, không chồng lấn."""
    manifest = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))
    with (SPLITS / "leave_last_out.csv").open(encoding="utf-8", newline="") as handle:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    counts = manifest["counts"]
    assert len(rows) == counts["users"]
    assert [r["user_id"] for r in rows] == list(range(1, len(rows) + 1))
    cursor = 0
    for row in rows:
        assert row["train_start"] == cursor, row
        assert row["train_stop"] > row["train_start"], row
        assert row["validation_index"] == row["train_stop"], row
        assert row["test_index"] == row["validation_index"] + 1, row
        cursor = row["test_index"] + 1
    assert sum(r["train_stop"] - r["train_start"] for r in rows) == counts["train_interactions"]
    assert cursor == counts["retained_interactions"]
