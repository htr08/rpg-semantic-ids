"""Unit test cho scripts/run_rpg.py, không cần torch hay code gốc (thay bằng module giả)."""
import csv
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from adapters import load_ids as A
from adapters import rpg_rankings
from scripts import run_rpg as R
from src import preprocessing

ROOT_DIR = Path(__file__).resolve().parents[1]
ASINS = ["B001", "B002", "B003"]


# --- Cấu hình ---

def test_config_matches_rpg_main_yaml():
    # Đối chiếu với file cấu hình đã ghi trong log cho main_s42-44, không lặp lại hằng số trong test.
    spec = yaml.safe_load((ROOT_DIR / "configs" / "rpg_main.yaml").read_text(encoding="utf-8"))
    cfg = R.build_config(R.parse_args(["--root", "/r"]))
    assert cfg["lr"] == spec["train"]["lr"]
    assert cfg["temperature"] == spec["model"]["temperature"]
    assert cfg["n_codebook"] == spec["semantic_id"]["num_subspaces"]
    assert cfg["codebook_size"] == spec["semantic_id"]["codebook_size"]
    assert cfg["sent_emb_pca"] == spec["semantic_id"]["pca_dim"]
    assert cfg["sent_emb_model"].endswith(spec["encoder"])
    for key in ("num_beams", "n_edges", "propagation_steps"):
        assert cfg[key] == spec["decoding"][key]
    assert cfg["rand_seed"] in spec["train"]["seeds"]
    assert cfg["category"] == "Beauty" and cfg["sent_emb_dim"] == 768 and "steps" not in cfg


def test_outputs_go_under_root():
    cfg = R.build_config(R.parse_args(["--root", "/r"]))
    assert (cfg["cache_dir"], cfg["ckpt_dir"], cfg["log_dir"], cfg["tensorboard_log_dir"]) == \
        ("/r/cache/", "/r/ckpt/main_s42/", "/r/logs/", "/r/tb/")


@pytest.mark.parametrize("argv, expected", [
    ([], "main_s42"),
    (["--seed", "43"], "main_s43"),
    (["--sent_emb_model", "x/pq", "--seed", "43"], "pq_s43"),              # biến thể không đè main_s43
    (["--checkpoint", "/r/ckpt/main_s42/a.pth"], "main_s42_salvage"),
    (["--checkpoint", "/r/ckpt/main_s42/a.pth", "--rankings-output", "/r/rankings.jsonl", "--seed", "43"],
     "main_s42_rankings_s43"),                                             # seed giải mã khác seed train
    (["--checkpoint", "/r/ckpt/main_s42/a.pth", "--rankings-output", "/r/rankings.jsonl"],
     "main_s42_rankings"),                                                 # tên scripts.summarize_rpg_rankings đọc
    (["--checkpoint", "/r/ckpt/hyb_s44/a.pth", "--rankings_output", "/r/rankings.jsonl", "--seed", "44"],
     "hyb_s44_rankings"),
    (["--sent_emb_model", "x/pq", "--run_id", "custom"], "custom"),
])
def test_default_run_id(argv, expected):
    args = R.parse_args(argv)
    assert R.default_run_id(args) == expected
    assert R.build_config(args)["run_id"] == expected


def test_checkpoint_mode_sets_zero_steps():
    cfg = R.build_config(R.parse_args(["--checkpoint", "/r/ckpt/main_s42/a.pth"]))
    assert cfg["steps"] == 0


# --- Vá VideoReader ---

def fake_torchvision(monkeypatch, with_reader):
    tv, io = types.ModuleType("torchvision"), types.ModuleType("torchvision.io")
    if with_reader:
        io.VideoReader = object
    tv.io = io
    monkeypatch.setitem(sys.modules, "torchvision", tv)
    monkeypatch.setitem(sys.modules, "torchvision.io", io)
    return io


def test_patch_adds_videoreader_when_missing(monkeypatch):
    io = fake_torchvision(monkeypatch, with_reader=False)
    assert R.patch_torchvision_videoreader() is True
    assert not isinstance([1, 2], io.VideoReader)


def test_patch_keeps_existing_videoreader(monkeypatch):
    io = fake_torchvision(monkeypatch, with_reader=True)
    assert R.patch_torchvision_videoreader() is False
    assert io.VideoReader is object


# --- Ghi kết quả ---

def result(run_id="a"):
    return {"run_id": run_id, "seed": 42, "gpu_hours": 1.0, "best_epoch": 3, "best_val_ndcg10": 0.05,
            "test": {"recall@5": 0.1, "recall@10": 0.2, "ndcg@5": 0.3, "ndcg@10": 0.4}, "finished_at": "t"}


def test_write_results_appends_one_header(tmp_path):
    R.write_results(result("a"), tmp_path)
    R.write_results(result("b"), tmp_path)
    rows = list(csv.reader(open(tmp_path / "results" / "log.csv", encoding="utf-8")))
    assert rows[0] == R.LOG_COLUMNS and [r[0] for r in rows[1:]] == ["a", "b"]
    assert json.loads((tmp_path / "results" / "a.json").read_text())["test"]["ndcg@10"] == 0.4


def test_write_results_refuses_to_overwrite(tmp_path):
    R.write_results(result("a"), tmp_path)
    with pytest.raises(FileExistsError):
        R.write_results(result("a"), tmp_path)
    rows = list(csv.reader(open(tmp_path / "results" / "log.csv", encoding="utf-8")))
    assert len(rows) == 2                                             # không thêm dòng trùng run_id
    R.write_results(result("a"), tmp_path, overwrite=True)


# --- main() với code gốc giả ---

class FakePipeline:
    calls = []
    best_epoch, best_val = 7, 0.05

    def __init__(self, model_name, dataset_name, checkpoint_path, config_dict):
        FakePipeline.calls.append({"model": model_name, "dataset": dataset_name, "cfg": config_dict,
                                   "argv": list(sys.argv), "checkpoint": checkpoint_path})
        self.trainer = types.SimpleNamespace(saved_model_ckpt="ckpt.pth")
        self.config = {"max_item_seq_len": 50, "eval_batch_size": 32}
        self.accelerator = types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"))

    def run(self):
        return {"best_epoch": self.best_epoch, "best_val_score": self.best_val,
                "test_results": {"recall@5": 0.1, "recall@10": 0.2, "ndcg@5": 0.03, "ndcg@10": 0.04}}


@pytest.fixture
def fake_code_goc(monkeypatch):
    FakePipeline.calls = []
    FakePipeline.best_epoch, FakePipeline.best_val = 7, 0.05
    genrec, pipeline = types.ModuleType("genrec"), types.ModuleType("genrec.pipeline")
    pipeline.Pipeline = FakePipeline
    monkeypatch.setitem(sys.modules, "genrec", genrec)
    monkeypatch.setitem(sys.modules, "genrec.pipeline", pipeline)
    monkeypatch.setattr(sys, "argv", ["/content/x/run_rpg.py", "--a-very-long-argument=" + "y" * 300])
    monkeypatch.setattr(sys, "path", list(sys.path))
    return FakePipeline


def make_cache(root):
    proc = A.processed_dir(Path(root) / "cache")
    proc.mkdir(parents=True)
    (proc / "id_mapping.json").write_text(json.dumps({"id2item": ["[PAD]"] + ASINS}))
    return proc


def run(tmp_path, *extra):
    return R.main(["--root", str(tmp_path), "--repo", str(tmp_path), *extra])


def test_main_calls_code_goc_with_short_argv(tmp_path, fake_code_goc):
    out = run(tmp_path)
    call = fake_code_goc.calls[0]
    assert call["argv"] == ["run_rpg.py"]                              # tên checkpoint ngắn
    assert call["model"] == "RPG" and call["dataset"] == "AmazonReviews2014"
    assert out["run_id"] == "main_s42" and out["checkpoint"] == "ckpt.pth"
    assert (tmp_path / "results" / "main_s42.json").exists()


def test_main_stops_before_training_if_run_id_taken(tmp_path, fake_code_goc):
    run(tmp_path)
    with pytest.raises(FileExistsError):
        run(tmp_path)
    assert len(fake_code_goc.calls) == 1                               # lần hai không train


def test_main_adapter_mode_b(tmp_path, fake_code_goc):
    proc = make_cache(tmp_path)
    A.write_semantic_ids(np.zeros((3, 32), dtype=int), proc, "pq")
    out = run(tmp_path, "--sent_emb_model", "x/pq")
    assert out["run_id"] == "pq_s42"
    assert fake_code_goc.calls[0]["cfg"]["sent_emb_model"] == "x/pq"


def test_main_adapter_mode_a_takes_dim_from_sidecar(tmp_path, fake_code_goc):
    proc = make_cache(tmp_path)
    A.write_embeddings(np.ones((3, 1024)), proc, "behav")
    run(tmp_path, "--sent_emb_model", "x/behav")
    assert fake_code_goc.calls[0]["cfg"]["sent_emb_dim"] == 1024


@pytest.mark.parametrize("extra, err", [
    (["--sent_emb_model", "x/behav", "--sent_emb_dim", "512"], ValueError),     # khác dim trong sidecar
    (["--sent_emb_model", "x/missing"], FileNotFoundError),                       # chưa ghi file adapter
])
def test_main_rejects_bad_adapter_before_training(tmp_path, fake_code_goc, extra, err):
    proc = make_cache(tmp_path)
    A.write_embeddings(np.ones((3, 1024)), proc, "behav")
    with pytest.raises(err):
        run(tmp_path, *extra)
    assert fake_code_goc.calls == []


def test_main_mode_a_detects_wrong_size_without_sidecar(tmp_path, fake_code_goc):
    proc = make_cache(tmp_path)
    np.ones((3, 6), dtype=np.float32).tofile(A.sent_emb_path(proc, "raw"))   # 18 số: reshape(-1, 3) vẫn chạy
    with pytest.raises(ValueError):
        run(tmp_path, "--sent_emb_model", "x/raw", "--sent_emb_dim", "3")
    run(tmp_path, "--sent_emb_model", "x/raw", "--sent_emb_dim", "6")
    assert fake_code_goc.calls[0]["cfg"]["sent_emb_dim"] == 6


def test_main_checkpoint_mode_fills_best_epoch_from_source_run(tmp_path, fake_code_goc):
    run(tmp_path)                                                       # tạo results/main_s42.json
    fake_code_goc.best_epoch, fake_code_goc.best_val = None, None       # code gốc trả rỗng khi steps = 0
    out = run(tmp_path, "--checkpoint", str(tmp_path / "ckpt" / "main_s42" / "a.pth"))
    assert out["run_id"] == "main_s42_salvage" and out["mode"] == "evaluate_only"
    assert out["source_run"] == "main_s42" and out["best_epoch"] == 7 and out["best_val_ndcg10"] == 0.05
    assert fake_code_goc.calls[-1]["cfg"]["steps"] == 0


@pytest.fixture
def export_inputs(tmp_path, monkeypatch, fake_code_goc):
    checkpoint = tmp_path / "ckpt" / "main_s42" / "a.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    proc = make_cache(tmp_path)
    sem_ids = A.sem_ids_path(proc, "sentence-t5-base")
    sem_ids.write_text(json.dumps({asin: [0] * 32 for asin in ASINS}), encoding="utf-8")
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    (processed_dir / "test.jsonl").write_text("test", encoding="utf-8")
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    (splits_dir / "manifest.json").write_text("manifest", encoding="utf-8")
    manifest = {
        "max_history": 50,
        "artifacts": {"test.jsonl": {"sha256": preprocessing.sha256_file(processed_dir / "test.jsonl")}},
    }

    def verify(processed, splits):
        assert (processed, splits) == (processed_dir, splits_dir)
        return manifest

    monkeypatch.setattr(preprocessing, "verify_preprocessed", verify)
    monkeypatch.setattr(R, "patch_torchvision_videoreader", lambda: False)
    return types.SimpleNamespace(
        checkpoint=checkpoint, sem_ids=sem_ids, splits=splits_dir, manifest=manifest,
        flags=["--checkpoint", str(checkpoint), "--processed-dir", str(processed_dir),
               "--splits-dir", str(splits_dir), "--seed", "43"],
    )


def test_main_exports_rankings_and_provenance(tmp_path, monkeypatch, fake_code_goc, export_inputs):
    output = tmp_path / "rankings.jsonl"
    torch = types.ModuleType("torch")
    torch.__version__ = "test-version"
    monkeypatch.setitem(sys.modules, "torch", torch)

    def export(pipeline, processed, path, *, overwrite):
        assert not overwrite
        assert path == output and processed == tmp_path / "processed"
        assert fake_code_goc.calls[-1]["cfg"]["steps"] == 0
        path.write_bytes(b'{"user_id": 1, "ranked_items": [2]}\n')
        return pipeline.run(), 1, 1

    monkeypatch.setattr(rpg_rankings, "run_with_rankings", export)
    result = run(tmp_path, *export_inputs.flags, "--rankings-output", str(output))
    metadata = result["ranking_export"]
    assert result["run_id"] == "main_s42_rankings_s43" and result["gpu_hours"] == 0
    assert metadata["inference_seed"] == 43 and metadata["sha256"] == preprocessing.sha256_file(output)
    assert metadata["checkpoint_sha256"] == preprocessing.sha256_file(export_inputs.checkpoint)
    assert metadata["semantic_ids_sha256"] == preprocessing.sha256_file(export_inputs.sem_ids)
    assert metadata["test_split_file_sha256"] == export_inputs.manifest["artifacts"]["test.jsonl"]["sha256"]
    assert metadata["split_manifest_sha256"] == preprocessing.sha256_file(export_inputs.splits / "manifest.json")
    assert metadata["eval_batch_size"] == 32


@pytest.mark.parametrize("target", ["checkpoint", "sem_ids", "results"])
def test_main_rejects_collision_before_loading_checkpoint(tmp_path, fake_code_goc, export_inputs, target):
    path = (R.results_path(tmp_path, "main_s42_rankings_s43") if target == "results"
            else getattr(export_inputs, target))
    with pytest.raises(ValueError, match="Đường dẫn ranking phải khác"):
        run(tmp_path, *export_inputs.flags, "--rankings-output", str(path), "--overwrite_results")
    assert fake_code_goc.calls == []


def test_main_rejects_existing_ranking_before_pipeline_initialization(tmp_path, fake_code_goc, export_inputs):
    output = tmp_path / "rankings.jsonl"
    output.write_text("cũ", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(tmp_path, *export_inputs.flags, "--rankings-output", str(output))
    assert fake_code_goc.calls == []
    assert output.read_text(encoding="utf-8") == "cũ"


def test_main_rejects_mismatched_history_length(tmp_path, monkeypatch, export_inputs):
    export_inputs.manifest["max_history"] = 12
    monkeypatch.setattr(rpg_rankings, "run_with_rankings", lambda *a, **kw: pytest.fail("không được chấm"))
    with pytest.raises(ValueError, match="max_item_seq_len=50.*max_history=12"):
        run(tmp_path, *export_inputs.flags, "--rankings-output", str(tmp_path / "rankings.jsonl"))


def test_main_adapter_mode_b_with_24_codes(tmp_path, fake_code_goc):
    # control 24 mã văn bản: file adapter mang chuỗi OPQ24,IVF1,PQ24x8, config truyền n_codebook = 24
    proc = make_cache(tmp_path)
    A.write_semantic_ids(np.zeros((3, 24), dtype=int), proc, "text24", n_codebook=24)
    assert A.sem_ids_path(proc, "text24", 24).name == "text24_OPQ24,IVF1,PQ24x8.sem_ids"
    with pytest.raises(FileNotFoundError):                              # m mặc định 32: không thấy file
        run(tmp_path, "--sent_emb_model", "x/text24")
    out = run(tmp_path, "--sent_emb_model", "x/text24", "--n_codebook", "24")
    assert out["run_id"] == "text24_s42" and fake_code_goc.calls[0]["cfg"]["n_codebook"] == 24


def test_main_rejects_non_default_codebook_without_adapter(tmp_path, fake_code_goc):
    with pytest.raises(ValueError, match="adapter"):
        run(tmp_path, "--n_codebook", "24")
    assert fake_code_goc.calls == []


# --- Review PR #21 (A): tên run mặc định, bí danh cờ, ID 24 mã, thiết bị CUDA ---

def write_source_result(root, run, seed):
    path = R.results_path(root, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed}), encoding="utf-8")


@pytest.mark.parametrize("source_seed, seed, expected", [
    (43, 43, "custom_rankings"),            # seed lấy từ results/<run gốc>.json, không cần hậu tố _s<seed>
    (43, 42, "custom_rankings_s42"),
    (None, 42, "custom_rankings_s42"),      # không biết seed train: giữ seed trong tên
])
def test_default_export_run_id_uses_seed_of_source_run(tmp_path, source_seed, seed, expected):
    if source_seed is not None:
        write_source_result(tmp_path, "custom", source_seed)
    args = R.parse_args(["--root", str(tmp_path), "--checkpoint", str(tmp_path / "ckpt" / "custom" / "a.pth"),
                         "--rankings-output", str(tmp_path / "r.jsonl"), "--seed", str(seed)])
    assert R.default_run_id(args) == expected


def test_default_export_run_id_matches_summary_script():
    from scripts import summarize_rpg_rankings as S
    for runs in S.RUNS.values():
        for run in runs:
            seed = run.rsplit("_s", 1)[1]
            args = R.parse_args(["--root", "/r", "--checkpoint", f"/r/ckpt/{run}/a.pth",
                                 "--rankings-output", "/r/x.jsonl", "--seed", seed])
            # report_run đọc results/<run>_rankings.json
            assert R.default_run_id(args) == f"{run}_rankings"


def test_export_flags_accept_underscore_aliases():
    dashed = R.parse_args(["--checkpoint", "c", "--rankings-output", "r", "--processed-dir", "p", "--splits-dir", "s"])
    underscored = R.parse_args(["--checkpoint", "c", "--rankings_output", "r", "--processed_dir", "p", "--splits_dir", "s"])
    assert vars(dashed) == vars(underscored)
    assert (underscored.rankings_output, underscored.processed_dir, underscored.splits_dir) == (Path("r"), Path("p"), Path("s"))


def fake_export(monkeypatch, output, device_name=None):
    torch = types.ModuleType("torch")
    torch.__version__ = "test-version"
    torch.cuda = types.SimpleNamespace(get_device_name=lambda device: device_name)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def export(pipeline, processed, path, *, overwrite):
        path.write_bytes(b'{"user_id": 1, "ranked_items": [2]}\n')
        return pipeline.run(), 1, 1

    monkeypatch.setattr(rpg_rankings, "run_with_rankings", export)


def test_main_exports_rankings_for_24_code_ids(tmp_path, monkeypatch, fake_code_goc, export_inputs):
    proc = A.processed_dir(tmp_path / "cache")
    A.write_semantic_ids(np.zeros((3, 24), dtype=int), proc, "text24", n_codebook=24)
    sem_ids = proc / "text24_OPQ24,IVF1,PQ24x8.sem_ids"
    output = tmp_path / "rankings.jsonl"
    fake_export(monkeypatch, output)
    result = run(tmp_path, *export_inputs.flags, "--sent_emb_model", "x/text24", "--n_codebook", "24",
                 "--rankings-output", str(output))
    assert fake_code_goc.calls[-1]["cfg"]["n_codebook"] == 24
    assert result["ranking_export"]["semantic_ids_sha256"] == preprocessing.sha256_file(sem_ids)
    assert result["ranking_export"]["semantic_ids_sha256"] != preprocessing.sha256_file(export_inputs.sem_ids)


def test_main_export_on_cuda_keeps_gpu_hours_and_device_name(tmp_path, monkeypatch, fake_code_goc, export_inputs):
    monkeypatch.setattr(fake_code_goc, "__init__", _cuda_init(fake_code_goc.__init__))
    clock = iter([0.0])  # lần gọi đầu là t0, các lần sau sau 1,5 giờ
    monkeypatch.setattr(R, "time", types.SimpleNamespace(time=lambda: next(clock, 5400.0), strftime=time.strftime))
    output = tmp_path / "rankings.jsonl"
    fake_export(monkeypatch, output, device_name="Fake GPU")
    result = run(tmp_path, *export_inputs.flags, "--rankings-output", str(output))
    assert result["gpu_hours"] == 1.5
    assert (result["ranking_export"]["device"], result["ranking_export"]["gpu"]) == ("cuda:0", "Fake GPU")


def _cuda_init(init):
    def wrapped(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.accelerator = types.SimpleNamespace(device=_Device("cuda", "cuda:0"))
    return wrapped


class _Device(types.SimpleNamespace):
    def __init__(self, kind, text):
        super().__init__(type=kind)
        self._text = text

    def __str__(self):
        return self._text
