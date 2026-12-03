"""Unit test cho scripts/summarize_rpg_rankings.py trên dữ liệu tổng hợp nhỏ (không cần torch)."""
import json

import pytest

from scripts import summarize_rpg_rankings as S
from src.evaluate import evaluate
from src.preprocessing import sha256_file

SPLIT = {
    1: {"target": 3, "seen_item_ids": [1, 2]},
    2: {"target": 5, "seen_item_ids": [4]},
    3: {"target": 2, "seen_item_ids": [6, 7]},
}
MANIFEST_SHA = "m" * 64
TAIL = list(range(8, 15))  # đủ top-10 cho mỗi user
# Ranking khác nhau theo lượt để ``stdev`` qua ba seed khác 0.
RANKINGS = {index: {user: [*head, *TAIL] for user, head in heads.items()} for index, heads in {
    0: {1: [3, 1, 4], 2: [5, 6, 7], 3: [1, 2, 3]},
    1: {1: [1, 3, 4], 2: [6, 5, 7], 3: [2, 1, 3]},
    2: {1: [4, 1, 3], 2: [5, 7, 6], 3: [3, 1, 2]},
}.items()}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def write_rankings(path, rankings):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"user_id": u, "ranked_items": r}) + "\n"
                            for u, r in rankings.items()), encoding="utf-8")


def scores(rankings):
    return {k: v for k, v in evaluate(rankings, SPLIT, ks=(5, 10)).items() if k in S.METRICS}


def make_export(root, run_id, source_run, seed, rankings_path, split_digest, *, legacy):
    """JSON kết quả của một lượt ``run_rpg --rankings-output``."""
    meta = {
        "split": "test", "users": len(SPLIT), "top_k": 10, "path": str(rankings_path),
        "sha256": sha256_file(rankings_path),
        "checkpoint_sha256": "c" * 64, "semantic_ids_sha256": "s" * 64,
        "split_manifest_sha256": MANIFEST_SHA,
        "device": "cuda:0", "gpu": "RTX", "torch_version": "2.8.0", "eval_batch_size": 32,
    }
    if not legacy:
        meta.update(inference_seed=seed, test_split_file_sha256=split_digest)
    export = {
        "run_id": run_id, "source_run": source_run, "seed": seed,
        # Đường dẫn kiểu Windows: tên checkpoint vẫn phải đọc được trên Linux.
        "checkpoint": f"D:\\ckpt\\{source_run}\\{source_run}.pth",
        "test": scores(S.load_rankings(rankings_path)), "ranking_export": meta,
    }
    write_json(root / "results" / f"{run_id}.json", export)
    return export


@pytest.fixture
def workspace(tmp_path):
    """Thư mục ``--root`` có sáu lượt chính (schema cũ) và hai lượt RNG của ``hyb_s42``."""
    root = tmp_path / "export"
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("".join(json.dumps({"user_id": u, **row}) + "\n" for u, row in SPLIT.items()),
                         encoding="utf-8")
    digest = sha256_file(test_file)
    for runs in S.RUNS.values():
        for index, run in enumerate(runs):
            seed = int(run[-2:])
            path = root / run / "test" / "rankings.jsonl"
            write_rankings(path, RANKINGS[index])
            export = make_export(root, f"{run}_rankings", run, seed, path, digest, legacy=True)
            write_json(root / "results" / f"{run}.json",
                       {"seed": seed, "checkpoint": f"/content/ckpt/{run}.pth", "test": export["test"]})
            write_json(root / run / "test" / "metrics.json", {
                "split": "test", "protocol": {"exclude_seen": False}, "metrics": export["test"],
                "inputs": {"split": {"sha256": digest}, "manifest": {"sha256": MANIFEST_SHA},
                           "rankings": {"sha256": export["ranking_export"]["sha256"]}},
            })
    rng = []
    for index, seed in ((1, 43), (2, 44)):
        run_id = f"hyb_s42_rng_review_s{seed}"
        path = S.rng_rankings_path(root, run_id)
        write_rankings(path, RANKINGS[index])
        make_export(root, run_id, "hyb_s42", seed, path, digest, legacy=False)
        rng.append(root / "results" / f"{run_id}.json")
    return root, test_file, rng


def edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_build_report_six_runs_and_rng(workspace):
    root, test_file, rng = workspace
    report = S.build_report(root, test_file, rng)
    assert [row["run"] for row in report["runs"]] == [*S.RUNS["opq"], *S.RUNS["hybrid"]]
    assert {row["export_metadata"] for row in report["runs"]} == {"legacy"}
    assert report["protocol"]["users"] == 3 and report["protocol"]["split_manifest_sha256"] == MANIFEST_SHA
    for row in report["runs"]:
        assert row["checkpoint"] == f"{row['run']}.pth"
        assert row["absolute_ndcg_at_10_difference"] == 0
    # Lượt RNG: seed 42 của lượt chính cộng hai seed thử, sắp theo seed.
    check = report["hybrid_rng_check"]
    assert [row["inference_seed"] for row in check["runs"]] == [42, 43, 44]
    values = [row["ndcg@10"] for row in check["runs"]]
    assert check["summary"]["ndcg@10"]["max"] == max(values)
    assert check["summary"]["ndcg@10"]["sample_std"] > 0


def test_rng_rankings_read_from_root_not_recorded_path(workspace, tmp_path, monkeypatch):
    root, test_file, rng = workspace
    for path in rng:
        edit_json(path, lambda d: d["ranking_export"].update(path="khong/ton/tai.jsonl"))
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    assert len(S.build_report(root, test_file, rng)["hybrid_rng_check"]["runs"]) == 3


@pytest.mark.parametrize("key", S.PROVENANCE_FIELDS)
def test_rng_export_missing_provenance_key_fails(workspace, key):
    root, test_file, rng = workspace
    edit_json(rng[0], lambda d: d["ranking_export"].pop(key))
    with pytest.raises(ValueError, match=f"thiếu {key}"):
        S.build_report(root, test_file, rng)


@pytest.mark.parametrize("key", S.PROVENANCE_FIELDS)
def test_main_export_with_one_provenance_key_fails(workspace, key):
    # Schema cũ chỉ được chấp nhận khi thiếu cả hai khóa; thiếu một khóa là file hỏng.
    root, test_file, _ = workspace
    value = 42 if key == "inference_seed" else sha256_file(test_file)
    edit_json(root / "results" / "main_s42_rankings.json", lambda d: d["ranking_export"].update({key: value}))
    with pytest.raises(ValueError, match="thiếu"):
        S.build_report(root, test_file)


def test_main_export_with_current_schema_is_checked(workspace):
    root, test_file, _ = workspace
    path = root / "results" / "main_s42_rankings.json"
    edit_json(path, lambda d: d["ranking_export"].update(inference_seed=42, test_split_file_sha256=sha256_file(test_file)))
    rows = S.build_report(root, test_file)["runs"]
    assert rows[0]["export_metadata"] == "current"
    edit_json(path, lambda d: d["ranking_export"].update(inference_seed=43))
    with pytest.raises(ValueError, match="metadata của lượt xuất không khớp"):
        S.build_report(root, test_file)


@pytest.mark.parametrize("change", [
    lambda d: d["ranking_export"].update(inference_seed=99),
    lambda d: d["ranking_export"].update(test_split_file_sha256="0" * 64),
    lambda d: d["ranking_export"].update(sha256="0" * 64),
])
def test_rng_export_mismatch_fails(workspace, change):
    root, test_file, rng = workspace
    edit_json(rng[0], change)
    with pytest.raises(ValueError, match="metadata của lượt xuất không khớp"):
        S.build_report(root, test_file, rng)


def test_rng_export_from_other_checkpoint_fails(workspace):
    root, test_file, rng = workspace
    edit_json(rng[0], lambda d: d["ranking_export"].update(checkpoint_sha256="d" * 64))
    with pytest.raises(ValueError, match="cùng checkpoint"):
        S.build_report(root, test_file, rng)


def test_rng_export_reusing_seed_fails(workspace):
    root, test_file, rng = workspace
    with pytest.raises(ValueError, match="seed phân biệt"):
        S.build_report(root, test_file, [rng[0], rng[0]])


def test_tampered_main_ranking_fails(workspace):
    root, test_file, _ = workspace
    write_rankings(root / "hyb_s43" / "test" / "rankings.jsonl", RANKINGS[2])
    with pytest.raises(ValueError, match="metadata của lượt xuất không khớp"):
        S.build_report(root, test_file)


def test_main_writes_report(workspace, tmp_path):
    root, test_file, rng = workspace
    output = tmp_path / "report.json"
    S.main(["--root", str(root), "--test-file", str(test_file), "--output", str(output),
            *[arg for path in rng for arg in ("--rng-export", str(path))]])
    assert json.loads(output.read_text(encoding="utf-8")) == S.build_report(root, test_file, rng)
