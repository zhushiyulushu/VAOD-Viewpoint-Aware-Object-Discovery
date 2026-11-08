import csv
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(payload: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(record: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_csv(records: list[dict[str, Any]], path: str | Path, fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for record in records for key in record.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def read_split_records(split_path: str | Path, split_names: list[str] | None = None) -> list[dict[str, Any]]:
    payload = read_json(split_path)
    splits = payload.get("splits", payload)
    if split_names is None:
        split_names = list(splits.keys())
    records: list[dict[str, Any]] = []
    for split_name in split_names:
        for record in splits[split_name]:
            row = dict(record)
            row.setdefault("split", split_name)
            records.append(row)
    return records


def read_target_types(path: str | Path) -> list[str]:
    payload = read_json(path)
    if isinstance(payload, list):
        return [str(x) for x in payload]
    if "target_types" in payload:
        return [str(x) for x in payload["target_types"]]
    if "targets" in payload:
        return [str(x) for x in payload["targets"]]
    raise ValueError(f"Cannot find target_types in {path}")


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower().strip()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Expected boolean-like value, got {value!r}")


def jsonl_has_records(path: str | Path) -> bool:
    path = Path(path)
    return path.exists() and path.is_file() and path.stat().st_size > 0


def refuse_nonempty_jsonl_outputs(paths: list[str | Path], *, resume: bool) -> None:
    """Prevent accidental JSONL appends when --resume false is used.

    Evaluation scripts append records by design. With resume=True they skip
    completed episode_ids. With resume=False a non-empty output file would turn
    800 completed episodes into 1600 duplicated records, so fail before loading
    heavy data or running any episode.
    """
    if resume:
        return
    nonempty = [str(Path(p)) for p in paths if jsonl_has_records(p)]
    if nonempty:
        joined = "\n  - ".join(nonempty)
        raise FileExistsError(
            "Refusing to append to existing JSONL outputs with --resume false. "
            "Use --resume true to continue missing episodes or choose a new --out_dir.\n"
            f"  - {joined}"
        )


def refuse_existing_model_outputs(paths: list[str | Path], *, input_paths: list[str | Path] | None = None) -> None:
    """Prevent training commands from overwriting frozen or existing models."""
    input_resolved = {Path(p).resolve() for p in (input_paths or []) if p}
    for raw in paths:
        path = Path(raw)
        parts = set(path.parts)
        if "models" in parts and "final_3seed" in parts:
            raise PermissionError(f"Refusing to write inside frozen model directory: {path}")
        if path.resolve() in input_resolved:
            raise ValueError(f"Input model path and output model path must differ: {path}")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing training output: {path}")
