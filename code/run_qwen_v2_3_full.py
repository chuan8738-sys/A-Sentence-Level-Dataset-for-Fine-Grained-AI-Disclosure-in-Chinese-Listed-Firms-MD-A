#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
BASE_RUNNER_PATH = WORKSPACE_ROOT / "formal_20260310" / "run_qwen_v2_2_full.py"


def load_base_runner(path: Path):
    spec = importlib.util.spec_from_file_location("run_qwen_v2_2_full_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load base runner from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load_base_runner(BASE_RUNNER_PATH)

now_str = BASE.now_str
safe_message = BASE.safe_message
format_eta = BASE.format_eta
read_text = BASE.read_text
atomic_write_text = BASE.atomic_write_text
atomic_write_json = BASE.atomic_write_json
count_jsonl_lines = BASE.count_jsonl_lines
mask_endpoint = BASE.mask_endpoint
normalize_key_value = BASE.normalize_key_value
normalize_sent_id = BASE.normalize_sent_id
sanitize_model_name = BASE.sanitize_model_name

DEFAULT_INPUT_CSV = str(
    Path("..")
    / "ai_candidate_extract_from_sentence_table_20260318_155631"
    / "outputs"
    / "AI_candidate_sentence_table_from_sentence_table.csv"
)
DEFAULT_SENTENCE_TABLE_CSV = str(Path("..") / "MDNA_pipeline_output_20260313_stage0_2_t2s" / "sentence_table.csv")
DEFAULT_SYSTEM_PROMPT = "System Prompt_v2_4.txt"
DEFAULT_USER_PROMPT = "User Prompt_v2_4.txt"
DEFAULT_API_FILE = "url+API.txt"
DEFAULT_API_FILES = (
    "url+API.txt",
    str(Path("..") / "formal_20260310" / "curl+API.txt"),
)
DEFAULT_API_RPMS = (10, 10)
DEFAULT_OUTPUT_ROOT = "."
DEFAULT_PLAN_FILE = "execution_plan_v2_4_full_qwen_20260321.md"

RUN_ID_PREFIX = "run_v2_3"
PRESSURE_RUN_ID_PREFIX = "run_v2_3_pressure"
PRIMARY_MODEL_CANDIDATES_DEFAULT = ("qwen-3.5", "qwen3.5-plus", "qwen3.5", "qwen3_5", "qwen3.5-flash", "qwen3.5_flash")
REVIEW_MODEL_CANDIDATES_DEFAULT = ("qwen3.5-plus", "qwen3.5_plus")
PRESSURE_RPM_STEPS_DEFAULT = (10, 20, 40, 60, 80, 100, 120)
PRESSURE_SAMPLE_SIZE_DEFAULT = 120
PRESSURE_SEED_DEFAULT = 20260321
SESSION_MAX_SECONDS_DEFAULT = 6 * 60 * 60
PLACEHOLDER_TOKENS = ("{sentence}", "{{sentence}}", "{context}", "{{context}}")
FLASH_STAGE_NAME = "flash_primary"
PLUS_STAGE_NAME = "plus_review"
CASCADE_RESULT_TAG = "flash_plus_cascade"
LENGTH_BUCKETS: Sequence[Tuple[str, int, Optional[int]]] = (
    ("fragment", 0, 20),
    ("short", 21, 60),
    ("medium", 61, 120),
    ("long", 121, 300),
    ("xlong", 301, None),
)
STRONG_SIGNAL_TERMS = (
    "已应用",
    "已运行",
    "已部署",
    "投入使用",
    "推广使用",
    "试运行",
    "试点运行",
    "已产生",
    "实现了",
    "提高了",
    "降低了",
    "研发",
    "开发",
    "建设",
    "搭建",
    "采购",
    "升级",
    "优化",
    "组建",
    "投入",
    "签约",
    "将",
    "拟",
    "计划",
    "未来",
    "尚未",
    "未能",
    "未达预期",
    "效果有限",
    "受限于",
)
LEADING_CONTEXT_CUES = (
    "其中",
    "同时",
    "并",
    "并且",
    "此外",
    "另外",
    "但",
    "但是",
    "然而",
    "且",
    "该",
    "其",
    "这",
    "上述",
    "前述",
)
TRAILING_CONTEXT_CHARS = ("：", ":", "，", ",", "、")


def resolve_path(path_str: str, base_dir: Path = SCRIPT_DIR) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def make_run_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"


def parse_csv_arg(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_int_csv_arg(text: str) -> List[int]:
    return [int(item) for item in parse_csv_arg(text)]


def parse_positive_int_csv_arg(text: str, field_name: str) -> List[int]:
    values = parse_int_csv_arg(text)
    if not values:
        return []
    if any(value <= 0 for value in values):
        raise ValueError(f"{field_name} must contain positive integers")
    return values


def parse_rpm_steps(text: str) -> List[int]:
    out: List[int] = []
    for item in parse_csv_arg(text):
        value = int(item)
        if value <= 0:
            raise ValueError("RPM steps must be positive integers")
        if value not in out:
            out.append(value)
    if not out:
        raise ValueError("At least one RPM step is required")
    return out


def resolve_primary_model_candidates(args: argparse.Namespace) -> List[str]:
    legacy = parse_csv_arg(getattr(args, "model_candidates", ""))
    if legacy:
        return legacy
    primary = parse_csv_arg(getattr(args, "primary_model_candidates", ""))
    if not primary:
        raise ValueError("Primary model candidates cannot be empty")
    return primary


def resolve_review_model_candidates(args: argparse.Namespace) -> List[str]:
    review = parse_csv_arg(getattr(args, "review_model_candidates", ""))
    if not review:
        raise ValueError("Review model candidates cannot be empty")
    return review


def resolve_route_weight_map(
    api_specs: Sequence[Dict],
    weight_text: str,
    field_name: str,
) -> Dict[str, int]:
    fallback_values = [max(int(spec["rpm_limit"]), 1) for spec in api_specs]
    if normalize_key_value(weight_text):
        values = parse_positive_int_csv_arg(weight_text, field_name)
        if len(values) > len(api_specs):
            raise ValueError(f"{field_name} has {len(values)} values but only {len(api_specs)} API files are configured")
        if len(values) < len(api_specs):
            values.extend([values[-1]] * (len(api_specs) - len(values)))
    else:
        values = fallback_values
    return {spec["route_id"]: int(values[idx]) for idx, spec in enumerate(api_specs)}


def apply_route_weight_map(routes: Sequence[Dict], route_weight_map: Dict[str, int]) -> List[Dict]:
    weighted_routes: List[Dict] = []
    for route in routes:
        weighted_route = dict(route)
        weighted_route["route_weight"] = max(int(route_weight_map.get(route["route_id"], route["rpm_limit"])), 1)
        weighted_routes.append(weighted_route)
    return weighted_routes


def build_weighted_route_cycle(routes: Sequence[Dict]) -> List[int]:
    if not routes:
        return []
    if len(routes) == 1:
        return [0]
    weights = [max(int(route.get("route_weight", route["rpm_limit"])), 1) for route in routes]
    total_weight = sum(weights)
    current_scores = [0] * len(weights)
    cycle: List[int] = []
    for _ in range(total_weight):
        best_idx = 0
        best_score: Optional[int] = None
        for idx, weight in enumerate(weights):
            current_scores[idx] += weight
            score = current_scores[idx]
            if best_score is None or score > best_score:
                best_idx = idx
                best_score = score
        current_scores[best_idx] -= total_weight
        cycle.append(best_idx)
    return cycle


def load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def normalize_api_file(path: Path) -> Tuple[str, str]:
    text = read_text(path)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    endpoint = ""
    api_key = ""
    endpoint_re = re.compile(r"https?://[^\s\"']+")
    key_re = re.compile(r"(sk-[A-Za-z0-9_\-]+)")
    auth_re = re.compile(r"Authorization\s*:\s*Bearer\s+([^\s\"']+)", re.IGNORECASE)
    for line in lines:
        if not endpoint:
            match = endpoint_re.search(line)
            if match:
                endpoint = match.group(0)
        if not api_key:
            match = auth_re.search(line)
            if match:
                api_key = match.group(1)
            else:
                match = key_re.search(line)
                if match:
                    api_key = match.group(1)
    if not endpoint or not api_key:
        raise ValueError(f"Cannot parse endpoint/api_key from {path}")
    return endpoint, api_key


def build_endpoint_candidates(raw_endpoint: str) -> List[str]:
    endpoint = raw_endpoint.strip().rstrip("/")
    if endpoint.endswith("/chat/completions"):
        return [endpoint]
    candidates = [f"{endpoint}/chat/completions"]
    if not endpoint.endswith("/v1"):
        candidates.append(f"{endpoint}/v1/chat/completions")
    uniq: List[str] = []
    for item in candidates:
        if item not in uniq:
            uniq.append(item)
    return uniq


def normalize_binary_flag(value, field_name: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        value = int(value)
        if value in {0, 1}:
            return value
    text = normalize_key_value(value)
    if text in {"0", "1"}:
        return int(text)
    raise ValueError(f"{field_name} must be 0 or 1")


def normalize_result_json_v23(obj: Dict) -> Dict:
    label = normalize_key_value(obj.get("label", ""))
    if label not in BASE.ALLOWED_LABELS:
        raise ValueError(f"Invalid label: {label}")
    review = normalize_binary_flag(obj.get("review", 0), "review")
    return {"label": label, "review": review}


def fill_user_prompt_v23(template: str, sentence: str, context: str) -> str:
    out = template.replace("{sentence}", sentence)
    out = out.replace("{context}", context)
    out = out.replace("{{sentence}}", sentence)
    out = out.replace("{{context}}", context)
    leaked = [token for token in PLACEHOLDER_TOKENS if token in out]
    if leaked:
        raise ValueError(f"Prompt placeholders were not fully replaced: {leaked}")
    return out


def ensure_offset_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "char_offset_start" not in df.columns:
        df["char_offset_start"] = df.get("clean_char_offset_start", "")
    if "char_offset_end" not in df.columns:
        df["char_offset_end"] = df.get("clean_char_offset_end", "")
    if "clean_char_offset_start" in df.columns:
        blank_mask = df["char_offset_start"].fillna("").astype(str).str.strip().eq("")
        df.loc[blank_mask, "char_offset_start"] = df.loc[blank_mask, "clean_char_offset_start"]
    if "clean_char_offset_end" in df.columns:
        blank_mask = df["char_offset_end"].fillna("").astype(str).str.strip().eq("")
        df.loc[blank_mask, "char_offset_end"] = df.loc[blank_mask, "clean_char_offset_end"]
    return df


def load_input_dataframe(input_csv: Path, limit: int = 0) -> pd.DataFrame:
    df = pd.read_csv(input_csv, dtype=str, low_memory=False).fillna("")
    if limit > 0:
        df = df.head(limit).copy()
    return normalize_input_dataframe(df)


def normalize_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_offset_columns(df)
    required = ["stock_code", "year", "paragraph_id", "sent_id", "sentence_text", "char_offset_start", "char_offset_end"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")
    for col in df.columns:
        df[col] = df[col].fillna("").astype(str)
    for col in ["stock_code", "year", "paragraph_id", "sentence_text", "char_offset_start", "char_offset_end"]:
        df[col] = df[col].map(normalize_key_value)
    for col in ["matched_keywords", "raw_text_md5", "clean_text_md5"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].map(normalize_key_value)
    df["sent_id"] = df["sent_id"].map(normalize_sent_id)
    return df.reset_index(drop=True)


def looks_like_fragment(sentence: str) -> bool:
    text = normalize_key_value(sentence)
    if not text:
        return True
    if len(text) <= 20:
        return True
    if text.endswith(TRAILING_CONTEXT_CHARS):
        return True
    if re.match(r"^[（(]?[一二三四五六七八九十0-9]+[)）、.．:：]", text):
        return True
    return False


def has_strong_signal(sentence: str) -> bool:
    return any(term in sentence for term in STRONG_SIGNAL_TERMS)


def choose_adaptive_context(row: Dict) -> Tuple[str, str, str]:
    sentence = normalize_key_value(row.get("sentence_text", ""))
    prev_txt = normalize_key_value(row.get("context_prev_sentence", ""))
    next_txt = normalize_key_value(row.get("context_next_sentence", ""))
    sentence_len = int(normalize_key_value(row.get("sentence_len", "")) or len(sentence))

    if not prev_txt and not next_txt:
        return "", "none", "no_neighbor_context"
    if sentence_len >= 140:
        return "", "none", "sentence_already_long"
    if has_strong_signal(sentence) and sentence_len >= 50:
        return "", "none", "strong_signal_in_sentence"
    if looks_like_fragment(sentence) or sentence_len <= 35:
        context = "\n".join([text for text in [prev_txt, next_txt] if text])
        return context, "prev_next", "short_or_fragment"
    if sentence.startswith(LEADING_CONTEXT_CUES) and prev_txt:
        return prev_txt, "prev_only", "leading_reference"
    if sentence.endswith(TRAILING_CONTEXT_CHARS) and next_txt:
        return next_txt, "next_only", "trailing_reference"
    if sentence_len <= 80:
        context = "\n".join([text for text in [prev_txt, next_txt] if text])
        return context, "prev_next", "medium_sentence"
    if prev_txt and not next_txt:
        return prev_txt, "prev_only", "single_prev_neighbor"
    if next_txt and not prev_txt:
        return next_txt, "next_only", "single_next_neighbor"
    return "", "none", "default_none"


def build_route_id(index: int, api_path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", api_path.stem).strip("_").lower() or "api"
    return f"route_{index + 1:02d}_{stem}"


def resolve_api_specs(args: argparse.Namespace) -> List[Dict]:
    file_tokens = parse_csv_arg(args.api_files) if normalize_key_value(args.api_files) else []
    if not file_tokens:
        file_tokens = [args.api_file]
    rpm_values = parse_int_csv_arg(args.api_rpms) if normalize_key_value(args.api_rpms) else []
    if not rpm_values:
        if args.global_rpm > 0:
            rpm_values = [args.global_rpm]
        else:
            rpm_values = [10]
    if len(rpm_values) < len(file_tokens):
        rpm_values.extend([rpm_values[-1]] * (len(file_tokens) - len(rpm_values)))

    specs: List[Dict] = []
    for idx, file_token in enumerate(file_tokens):
        api_path = resolve_path(file_token)
        raw_endpoint, api_key = normalize_api_file(api_path)
        specs.append(
            {
                "route_id": build_route_id(idx, api_path),
                "api_file": str(api_path),
                "api_file_name": api_path.name,
                "raw_endpoint": raw_endpoint,
                "api_key": api_key,
                "rpm_limit": int(rpm_values[idx]),
            }
        )
    return specs


def build_source_key(row: Dict) -> str:
    return "|".join(
        [
            normalize_key_value(row.get("stock_code", "")),
            normalize_key_value(row.get("year", "")),
            normalize_key_value(row.get("paragraph_id", "")),
            normalize_sent_id(row.get("sent_id", "")),
            normalize_key_value(row.get("char_offset_start", "")),
            normalize_key_value(row.get("char_offset_end", "")),
        ]
    )


def build_task_key(row_id: str, source_key: str, sentence_text: str) -> str:
    raw = f"{normalize_key_value(row_id)}|{source_key}|{normalize_key_value(sentence_text)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def assign_length_bucket(length: int) -> str:
    for name, min_len, max_len in LENGTH_BUCKETS:
        if length < min_len:
            continue
        if max_len is None or length <= max_len:
            return name
    return LENGTH_BUCKETS[-1][0]


def enrich_task_identity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    df["row_id"] = [str(idx + 1) for idx in range(len(df))]
    source_keys = []
    task_keys = []
    sentence_lens = []
    buckets = []
    for row in df.to_dict("records"):
        source_key = build_source_key(row)
        source_keys.append(source_key)
        task_keys.append(build_task_key(row["row_id"], source_key, row["sentence_text"]))
        sent_len = len(row["sentence_text"])
        sentence_lens.append(str(sent_len))
        buckets.append(assign_length_bucket(sent_len))
    df["source_key"] = source_keys
    df["task_key"] = task_keys
    df["sentence_len"] = sentence_lens
    df["length_bucket"] = buckets
    return df


def archive_reference_files(run_dir: Path) -> None:
    for src in [
        SCRIPT_PATH,
        resolve_path(DEFAULT_PLAN_FILE),
        resolve_path(DEFAULT_SYSTEM_PROMPT),
        resolve_path(DEFAULT_USER_PROMPT),
    ]:
        if src.exists():
            shutil.copy2(src, run_dir / src.name)


def prepare_input_with_context(
    run_dir: Path,
    sentence_table_csv: Path,
    tracker,
    chunksize: int,
    prepared_filename: str = "input_with_context.csv",
    input_csv: Optional[Path] = None,
    input_df: Optional[pd.DataFrame] = None,
    limit: int = 0,
) -> pd.DataFrame:
    prepared_path = run_dir / prepared_filename
    if prepared_path.exists():
        df = pd.read_csv(prepared_path, dtype=str, low_memory=False).fillna("")
        if "adaptive_context_mode" not in df.columns:
            adaptive_contexts: List[str] = []
            adaptive_modes: List[str] = []
            adaptive_reasons: List[str] = []
            for row in df.to_dict("records"):
                adaptive_context, adaptive_mode, adaptive_reason = choose_adaptive_context(row)
                adaptive_contexts.append(adaptive_context)
                adaptive_modes.append(adaptive_mode)
                adaptive_reasons.append(adaptive_reason)
            if "full_context" not in df.columns and "context" in df.columns:
                df["full_context"] = df["context"]
            df["adaptive_context"] = adaptive_contexts
            df["adaptive_context_mode"] = adaptive_modes
            df["adaptive_context_reason"] = adaptive_reasons
            df["context"] = df["adaptive_context"]
            tmp_path = prepared_path.with_suffix(prepared_path.suffix + ".tmp")
            df.to_csv(tmp_path, index=False, encoding="utf-8")
            tmp_path.replace(prepared_path)
        tracker.add_note(f"Loaded existing prepared input: {prepared_path.name}")
        return df

    tracker.set_stage("preparing_context")
    if input_df is None:
        if input_csv is None:
            raise ValueError("input_csv is required when input_df is not provided")
        df = load_input_dataframe(input_csv, limit=limit)
    else:
        df = normalize_input_dataframe(input_df)
        if limit > 0:
            df = df.head(limit).copy()

    df = enrich_task_identity(df)
    lookup = BASE.build_context_lookup(df, sentence_table_csv, tracker, chunksize)
    prev_values: List[str] = []
    next_values: List[str] = []
    context_values: List[str] = []
    for row in df.itertuples(index=False):
        prev_txt, next_txt, context_txt = BASE.build_context_triplet(row, lookup)
        prev_values.append(prev_txt)
        next_values.append(next_txt)
        context_values.append(context_txt)
    df["context_prev_sentence"] = prev_values
    df["context_next_sentence"] = next_values
    df["full_context"] = context_values
    adaptive_contexts: List[str] = []
    adaptive_modes: List[str] = []
    adaptive_reasons: List[str] = []
    for row in df.to_dict("records"):
        adaptive_context, adaptive_mode, adaptive_reason = choose_adaptive_context(row)
        adaptive_contexts.append(adaptive_context)
        adaptive_modes.append(adaptive_mode)
        adaptive_reasons.append(adaptive_reason)
    df["adaptive_context"] = adaptive_contexts
    df["adaptive_context_mode"] = adaptive_modes
    df["adaptive_context_reason"] = adaptive_reasons
    df["context"] = df["adaptive_context"]

    missing_context_rows = int(df["full_context"].fillna("").astype(str).map(normalize_key_value).eq("").sum())
    missing_adaptive_context_rows = int(df["adaptive_context"].fillna("").astype(str).map(normalize_key_value).eq("").sum())
    tracker.finish_prepare(len(df) - missing_adaptive_context_rows, missing_adaptive_context_rows)
    tmp_path = prepared_path.with_suffix(prepared_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    tmp_path.replace(prepared_path)
    atomic_write_json(
        run_dir / f"{prepared_path.stem}_summary.json",
        {
            "created_at": now_str(),
            "input_rows": len(df),
            "missing_context_rows": missing_context_rows,
            "missing_adaptive_context_rows": missing_adaptive_context_rows,
            "unique_paragraph_keys": int(df[["stock_code", "year", "paragraph_id"]].drop_duplicates().shape[0]),
            "length_bucket_counts": df["length_bucket"].value_counts().sort_index().to_dict(),
            "adaptive_context_mode_counts": df["adaptive_context_mode"].value_counts().sort_index().to_dict(),
        },
    )
    tracker.add_note(f"Prepared input saved: {prepared_path.name}")
    return df


def prompt_for_row(user_template: str, row: Dict) -> str:
    return fill_user_prompt_v23(user_template, row["sentence_text"], row.get("context", ""))


def extract_and_normalize_response(response_text: str) -> Tuple[str, Dict]:
    content = BASE.extract_chat_content(json.loads(response_text))
    parsed = normalize_result_json_v23(BASE.parse_model_json(content))
    return content, parsed


def select_pressure_sample(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    def stable_rank(task_key: str, salt: str) -> str:
        raw = f"{seed}|{salt}|{task_key}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for row in df.to_dict("records"):
        groups.setdefault((row["year"], row["length_bucket"]), []).append(row)

    selected: List[Dict] = []
    selected_keys = set()
    for group_key in sorted(groups):
        group_rows = sorted(groups[group_key], key=lambda row: stable_rank(row["task_key"], "group"))
        picked = group_rows[0]
        selected.append(picked)
        selected_keys.add(picked["task_key"])

    if len(selected) < sample_size:
        remaining: List[Tuple[int, str, Dict]] = []
        for group_key, group_rows in groups.items():
            group_size = len(group_rows)
            for row in group_rows:
                if row["task_key"] in selected_keys:
                    continue
                remaining.append((group_size, stable_rank(row["task_key"], "fill"), row))
        remaining.sort(key=lambda item: (item[0], item[1]))
        for _, _, row in remaining:
            if len(selected) >= sample_size:
                break
            selected.append(row)
            selected_keys.add(row["task_key"])

    if len(selected) > sample_size:
        selected = sorted(selected, key=lambda row: stable_rank(row["task_key"], "trim"))[:sample_size]

    sample_df = pd.DataFrame(selected).reset_index(drop=True)
    if sample_df.empty:
        raise ValueError("Pressure sample selection returned zero rows")
    return sample_df


def write_pressure_sample_artifacts(run_dir: Path, sample_df: pd.DataFrame) -> None:
    sample_df.to_csv(run_dir / "pressure_sample_source.csv", index=False, encoding="utf-8")
    atomic_write_json(
        run_dir / "pressure_sample_summary.json",
        {
            "created_at": now_str(),
            "sample_rows": len(sample_df),
            "years": sorted(sample_df["year"].astype(str).unique().tolist()),
            "length_bucket_counts": sample_df["length_bucket"].value_counts().sort_index().to_dict(),
        },
    )


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def describe_exception(exc: Exception) -> str:
    message = safe_message(exc)
    if isinstance(exc, HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            body = ""
        if body:
            message = f"{message}; body={body[:500]}"
    return message


def find_latest_pressure_report(output_root: Path) -> Optional[Path]:
    candidates = sorted(
        [path for path in output_root.iterdir() if path.is_dir() and path.name.startswith(PRESSURE_RUN_ID_PREFIX)],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        report = candidate / "pressure_test_report.json"
        if report.exists():
            return report
    return None


def find_latest_connection_profile(output_root: Path, endpoint_candidates: Sequence[str], model_candidate: str) -> Optional[Tuple[Path, Dict]]:
    run_dirs = sorted(
        [path for path in output_root.iterdir() if path.is_dir() and path.name.startswith("run_v2_3_")],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        candidate_paths: List[Path] = []
        top_level = run_dir / "connection_profile.json"
        if top_level.exists():
            candidate_paths.append(top_level)
        profiles_dir = run_dir / "connection_profiles"
        if profiles_dir.exists():
            candidate_paths.extend(sorted(profiles_dir.glob("*.json")))
        for profile_path in candidate_paths:
            try:
                profile = load_json(profile_path)
            except Exception:
                continue
            endpoint = normalize_key_value(profile.get("endpoint", ""))
            model = normalize_key_value(profile.get("model", ""))
            if endpoint in endpoint_candidates and model == model_candidate:
                return profile_path, profile
    return None


def resolve_effective_rpm(args: argparse.Namespace) -> Tuple[int, str]:
    if args.global_rpm > 0:
        return args.global_rpm, "cli"
    if args.pressure_report:
        report_path = resolve_path(args.pressure_report)
        report = load_json(report_path)
        return int(report.get("recommended_full_run_rpm", 100)), f"pressure_report:{report_path}"
    latest = find_latest_pressure_report(resolve_path(args.output_root))
    if latest is not None:
        report = load_json(latest)
        return int(report.get("recommended_full_run_rpm", 100)), f"latest_pressure_report:{latest}"
    return 100, "default_fallback_100"


def resolve_worker_count(configured_workers: int, total_pending: int, global_rpm: int) -> int:
    if total_pending <= 0:
        return 1
    if configured_workers > 0:
        return max(1, min(configured_workers, total_pending))
    auto = math.ceil(global_rpm / 10) + 2
    return max(1, min(auto, 16, total_pending))


def load_or_probe_connection_profile(
    run_dir: Path,
    output_root: Path,
    raw_endpoint: str,
    api_key: str,
    model_candidates: Sequence[str],
    system_prompt: str,
    user_template: str,
    sample_row: Dict,
    temperature: float,
    top_p: float,
    probe_timeout: int,
    profile_filename: str = "connection_profile.json",
) -> Dict:
    profile_path = run_dir / profile_filename
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    if profile_path.exists():
        return load_json(profile_path)

    endpoint_candidates = build_endpoint_candidates(raw_endpoint)
    prompt = prompt_for_row(user_template, sample_row)
    failures: List[Dict] = []
    for model in model_candidates:
        reusable = find_latest_connection_profile(output_root, endpoint_candidates, model)
        if reusable is not None:
            reusable_path, reusable_profile = reusable
            profile = dict(reusable_profile)
            profile["reused_at"] = now_str()
            profile["reused_from"] = str(reusable_path)
            atomic_write_json(profile_path, profile)
            return profile
        for endpoint in endpoint_candidates:
            started = time.time()
            try:
                response_text = BASE.call_chat_completion(
                    endpoint=endpoint,
                    api_key=api_key,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    temperature=temperature,
                    top_p=top_p,
                    timeout_seconds=probe_timeout,
                )
                content, parsed = extract_and_normalize_response(response_text)
                profile = {
                    "resolved_at": now_str(),
                    "endpoint": endpoint,
                    "endpoint_masked": mask_endpoint(endpoint),
                    "endpoint_candidates_masked": [mask_endpoint(item) for item in endpoint_candidates],
                    "model": model,
                    "model_candidates": list(model_candidates),
                    "probe_row_id": sample_row.get("row_id", ""),
                    "probe_task_key": sample_row.get("task_key", ""),
                    "latency_sec": round(time.time() - started, 3),
                    "probe_result": parsed,
                    "probe_raw_content": content,
                }
                atomic_write_json(profile_path, profile)
                return profile
            except Exception as exc:
                failures.append(
                    {
                        "endpoint_masked": mask_endpoint(endpoint),
                        "model": model,
                        "error": describe_exception(exc),
                    }
                )
    atomic_write_json(run_dir / "connection_probe_failures.json", {"checked_at": now_str(), "failures": failures})
    raise RuntimeError(f"Connection/model probe failed. See {run_dir / 'connection_probe_failures.json'}")


def resolve_active_routes(
    run_dir: Path,
    output_root: Path,
    api_specs: Sequence[Dict],
    model_candidates: Sequence[str],
    system_prompt: str,
    user_template: str,
    sample_row: Dict,
    temperature: float,
    top_p: float,
    probe_timeout: int,
) -> List[Dict]:
    routes: List[Dict] = []
    failures: List[Dict] = []
    for spec in api_specs:
        try:
            profile = load_or_probe_connection_profile(
                run_dir=run_dir,
                output_root=output_root,
                raw_endpoint=spec["raw_endpoint"],
                api_key=spec["api_key"],
                model_candidates=model_candidates,
                system_prompt=system_prompt,
                user_template=user_template,
                sample_row=sample_row,
                temperature=temperature,
                top_p=top_p,
                probe_timeout=probe_timeout,
                profile_filename=str(Path("connection_profiles") / f"{spec['route_id']}.json"),
            )
            routes.append(
                {
                    "route_id": spec["route_id"],
                    "api_file": spec["api_file"],
                    "api_file_name": spec["api_file_name"],
                    "api_key": spec["api_key"],
                    "endpoint": profile["endpoint"],
                    "endpoint_masked": profile["endpoint_masked"],
                    "model": profile["model"],
                    "rpm_limit": int(spec["rpm_limit"]),
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "route_id": spec["route_id"],
                    "api_file": spec["api_file"],
                    "rpm_limit": spec["rpm_limit"],
                    "error": safe_message(exc),
                }
            )
    atomic_write_json(
        run_dir / "route_probe_summary.json",
        {
            "created_at": now_str(),
            "working_routes": [
                {
                    "route_id": route["route_id"],
                    "api_file": route["api_file"],
                    "endpoint_masked": route["endpoint_masked"],
                    "model": route["model"],
                    "rpm_limit": route["rpm_limit"],
                }
                for route in routes
            ],
            "failed_routes": failures,
        },
    )
    if not routes:
        raise RuntimeError(f"No working API routes available. See {run_dir / 'route_probe_summary.json'}")
    return routes


class SessionController:
    def __init__(self, max_new_tasks: int, max_seconds: int, started_at: float):
        self.max_new_tasks = max_new_tasks
        self.max_seconds = max_seconds
        self.started_at = started_at
        self.scheduled_count = 0
        self.stop_reason = ""

    def can_schedule_more(self) -> bool:
        if self.stop_reason:
            return False
        if self.max_new_tasks > 0 and self.scheduled_count >= self.max_new_tasks:
            self.stop_reason = "session_max_new_tasks"
            return False
        if self.max_seconds > 0 and (time.time() - self.started_at) >= self.max_seconds:
            self.stop_reason = "session_max_seconds"
            return False
        return True

    def record_scheduled(self) -> None:
        self.scheduled_count += 1

    def snapshot(self) -> Dict:
        elapsed = int(time.time() - self.started_at)
        return {
            "max_new_tasks": self.max_new_tasks,
            "max_seconds": self.max_seconds,
            "scheduled_count": self.scheduled_count,
            "stop_reason": self.stop_reason,
            "elapsed_seconds": elapsed,
            "elapsed_text": format_eta(elapsed),
        }


def append_jsonl(path: Path, obj: Dict, io_lock: threading.Lock) -> None:
    with io_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def stage_state_path(stage_dir: Path) -> Path:
    return stage_dir / "logs" / "task_state.jsonl"


def load_stage_completed(stage_dir: Path) -> Dict[str, Dict]:
    return BASE.load_final_state(stage_state_path(stage_dir))


def review_trigger_for_flash(rec: Optional[Dict]) -> Tuple[bool, str]:
    if not rec:
        return False, ""
    status = normalize_key_value(rec.get("status", ""))
    if status != "success":
        return True, "flash_failed"
    parsed = rec.get("parsed_json", {})
    if isinstance(parsed, dict) and normalize_binary_flag(parsed.get("review", 0), "review") == 1:
        return True, "flash_review_1"
    return False, ""


def build_plus_review_queue(prepared_df: pd.DataFrame, flash_completed: Dict[str, Dict]) -> pd.DataFrame:
    rows: List[Dict] = []
    for row in prepared_df.to_dict("records"):
        rec = flash_completed.get(row["task_key"])
        needs_review, reason = review_trigger_for_flash(rec)
        if not needs_review:
            continue
        out = dict(row)
        parsed = rec.get("parsed_json", {}) if isinstance(rec, dict) else {}
        out["plus_review_reason"] = reason
        out["flash_call_status"] = rec.get("status", "") if isinstance(rec, dict) else ""
        out["flash_label"] = parsed.get("label", "") if isinstance(parsed, dict) else ""
        out["flash_review"] = parsed.get("review", None) if isinstance(parsed, dict) else None
        rows.append(out)
    return pd.DataFrame(rows)


def write_plus_review_queue_artifacts(run_dir: Path, review_df: pd.DataFrame) -> None:
    review_csv = run_dir / "plus_review_candidates.csv"
    review_df.to_csv(review_csv, index=False, encoding="utf-8")
    reason_counts: Dict[str, int] = {}
    if not review_df.empty and "plus_review_reason" in review_df.columns:
        for reason, count in review_df["plus_review_reason"].fillna("").value_counts().items():
            reason_counts[str(reason)] = int(count)
    atomic_write_json(
        run_dir / "plus_review_candidates_summary.json",
        {
            "created_at": now_str(),
            "review_candidate_rows": int(len(review_df)),
            "reason_counts": reason_counts,
        },
    )


def flatten_stage_record(prefix: str, rec: Optional[Dict]) -> Dict:
    parsed = rec.get("parsed_json", {}) if isinstance(rec, dict) and isinstance(rec.get("parsed_json", {}), dict) else {}
    if rec is None:
        return {
            f"{prefix}model": "",
            f"{prefix}call_status": "",
            f"{prefix}call_attempts": 0,
            f"{prefix}call_error": "",
            f"{prefix}request_ts": "",
            f"{prefix}response_ts": "",
            f"{prefix}latency_sec": None,
            f"{prefix}network_retries": 0,
            f"{prefix}api_route_id": "",
            f"{prefix}api_file_name": "",
            f"{prefix}api_endpoint_masked": "",
            f"{prefix}model_raw_content": "",
            f"{prefix}label": "",
            f"{prefix}review": None,
        }
    return {
        f"{prefix}model": rec.get("model", ""),
        f"{prefix}call_status": rec.get("status", ""),
        f"{prefix}call_attempts": rec.get("attempts", 0),
        f"{prefix}call_error": rec.get("error", ""),
        f"{prefix}request_ts": rec.get("request_ts", ""),
        f"{prefix}response_ts": rec.get("response_ts", ""),
        f"{prefix}latency_sec": rec.get("latency_sec", None),
        f"{prefix}network_retries": rec.get("network_retries", 0),
        f"{prefix}api_route_id": rec.get("api_route_id", ""),
        f"{prefix}api_file_name": rec.get("api_file_name", ""),
        f"{prefix}api_endpoint_masked": rec.get("api_endpoint_masked", ""),
        f"{prefix}model_raw_content": rec.get("raw_content", ""),
        f"{prefix}label": parsed.get("label", ""),
        f"{prefix}review": parsed.get("review", None),
    }


def final_status_for_records(flash_rec: Optional[Dict], plus_rec: Optional[Dict], plus_requested: bool) -> str:
    if plus_rec and plus_rec.get("status") == "success":
        return "success"
    if plus_requested:
        if plus_rec is None:
            return "pending_review"
        status = normalize_key_value(plus_rec.get("status", ""))
        if status == "failed":
            return "review_failed"
        if status:
            return status
        return "pending_review"
    if flash_rec is None:
        return "pending"
    return normalize_key_value(flash_rec.get("status", "")) or "pending"


def export_cascade_outputs(
    run_dir: Path,
    input_df: pd.DataFrame,
    flash_completed: Dict[str, Dict],
    plus_completed: Dict[str, Dict],
) -> Dict[str, str]:
    rows: List[Dict] = []
    for src in input_df.to_dict("records"):
        flash_rec = flash_completed.get(src["task_key"])
        plus_rec = plus_completed.get(src["task_key"])
        plus_requested, plus_reason = review_trigger_for_flash(flash_rec)
        final_success_plus = bool(plus_rec and plus_rec.get("status") == "success")
        final_source = ""
        final_model = ""
        final_label = ""
        final_review = None
        if final_success_plus:
            final_source = PLUS_STAGE_NAME
            final_model = plus_rec.get("model", "")
            parsed = plus_rec.get("parsed_json", {}) if isinstance(plus_rec.get("parsed_json", {}), dict) else {}
            final_label = parsed.get("label", "")
            final_review = parsed.get("review", None)
        elif flash_rec and flash_rec.get("status") == "success":
            final_source = FLASH_STAGE_NAME
            final_model = flash_rec.get("model", "")
            parsed = flash_rec.get("parsed_json", {}) if isinstance(flash_rec.get("parsed_json", {}), dict) else {}
            final_label = parsed.get("label", "")
            final_review = parsed.get("review", None)
        row = dict(src)
        row.update(flatten_stage_record("flash_", flash_rec))
        row.update(flatten_stage_record("plus_", plus_rec))
        row.update(
            {
                "plus_review_requested": 1 if plus_requested else 0,
                "plus_review_reason": plus_reason,
                "final_model": final_model,
                "final_call_status": final_status_for_records(flash_rec, plus_rec, plus_requested),
                "final_decision_source": final_source,
                "final_label": final_label,
                "final_review": final_review,
                "final_is_provisional": 1 if plus_requested and not final_success_plus else 0,
            }
        )
        rows.append(row)

    out_df = pd.DataFrame(rows)
    for col in out_df.columns:
        out_df[col] = out_df[col].map(lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value)

    result_csv = run_dir / f"results_{CASCADE_RESULT_TAG}.csv"
    failed_csv = run_dir / f"failed_tasks_{CASCADE_RESULT_TAG}.csv"
    retry_manifest_csv = run_dir / f"retry_manifest_{CASCADE_RESULT_TAG}.csv"
    out_df.to_csv(result_csv, index=False, encoding="utf-8")
    failed_df = out_df[out_df["final_call_status"] != "success"].copy()
    failed_df.to_csv(failed_csv, index=False, encoding="utf-8")
    retry_cols = [
        "row_id",
        "task_key",
        "source_key",
        "stock_code",
        "year",
        "paragraph_id",
        "sent_id",
        "char_offset_start",
        "char_offset_end",
        "sentence_text",
        "matched_keywords",
        "context_prev_sentence",
        "context_next_sentence",
        "context",
        "plus_review_requested",
        "plus_review_reason",
        "flash_call_status",
        "flash_call_attempts",
        "flash_call_error",
        "plus_call_status",
        "plus_call_attempts",
        "plus_call_error",
        "final_call_status",
    ]
    retry_cols = [col for col in retry_cols if col in failed_df.columns]
    failed_df[retry_cols].to_csv(retry_manifest_csv, index=False, encoding="utf-8")
    return {
        "result_csv": str(result_csv),
        "failed_csv": str(failed_csv),
        "retry_manifest_csv": str(retry_manifest_csv),
        "plus_review_candidates_csv": str(run_dir / "plus_review_candidates.csv"),
    }


def summarize_cascade_metrics(prepared_df: pd.DataFrame, flash_completed: Dict[str, Dict], plus_completed: Dict[str, Dict]) -> Dict:
    review_candidates = 0
    flash_success = 0
    flash_failed = 0
    plus_success = 0
    plus_failed = 0
    final_success = 0
    final_pending = 0
    final_failed = 0
    provisional_final = 0

    for row in prepared_df.to_dict("records"):
        flash_rec = flash_completed.get(row["task_key"])
        plus_rec = plus_completed.get(row["task_key"])
        plus_requested, _ = review_trigger_for_flash(flash_rec)
        if plus_requested:
            review_candidates += 1
        if flash_rec and flash_rec.get("status") == "success":
            flash_success += 1
        elif flash_rec and flash_rec.get("status") == "failed":
            flash_failed += 1
        if plus_rec and plus_rec.get("status") == "success":
            plus_success += 1
        elif plus_rec and plus_rec.get("status") == "failed":
            plus_failed += 1

        final_status = final_status_for_records(flash_rec, plus_rec, plus_requested)
        if final_status == "success":
            final_success += 1
        elif final_status in {"pending", "pending_review"}:
            final_pending += 1
        else:
            final_failed += 1
        if plus_requested and not (plus_rec and plus_rec.get("status") == "success"):
            provisional_final += 1

    return {
        "total_tasks": int(len(prepared_df)),
        "flash_success_records": flash_success,
        "flash_failed_records": flash_failed,
        "plus_review_candidates": review_candidates,
        "plus_success_records": plus_success,
        "plus_failed_records": plus_failed,
        "final_success_records": final_success,
        "final_pending_records": final_pending,
        "final_failed_records": final_failed,
        "provisional_final_records": provisional_final,
    }


def export_outputs(run_dir: Path, input_df: pd.DataFrame, completed: Dict[str, Dict], model: str) -> Dict[str, str]:
    rows: List[Dict] = []
    for src in input_df.to_dict("records"):
        rec = completed.get(src["task_key"])
        row = dict(src)
        if rec is None:
            row.update(
                {
                    "model": model,
                    "call_status": "pending",
                    "call_attempts": 0,
                    "call_error": "",
                    "request_ts": "",
                    "response_ts": "",
                    "latency_sec": None,
                    "network_retries": 0,
                    "api_route_id": "",
                    "api_file_name": "",
                    "api_endpoint_masked": "",
                    "model_raw_content": "",
                    "__json__": {},
                }
            )
        else:
            row.update(
                {
                    "model": rec.get("model", model),
                    "call_status": rec.get("status", ""),
                    "call_attempts": rec.get("attempts", 0),
                    "call_error": rec.get("error", ""),
                    "request_ts": rec.get("request_ts", ""),
                    "response_ts": rec.get("response_ts", ""),
                    "latency_sec": rec.get("latency_sec", None),
                    "network_retries": rec.get("network_retries", 0),
                    "api_route_id": rec.get("api_route_id", ""),
                    "api_file_name": rec.get("api_file_name", ""),
                    "api_endpoint_masked": rec.get("api_endpoint_masked", ""),
                    "model_raw_content": rec.get("raw_content", ""),
                    "__json__": rec.get("parsed_json", {}) if isinstance(rec.get("parsed_json", {}), dict) else {},
                }
            )
        rows.append(row)

    out_df = pd.DataFrame(rows)
    json_df = pd.json_normalize(out_df["__json__"])
    out_df = pd.concat([out_df.drop(columns=["__json__"]), json_df], axis=1)
    for col in out_df.columns:
        out_df[col] = out_df[col].map(lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value)

    model_key = sanitize_model_name(model)
    result_csv = run_dir / f"results_{model_key}.csv"
    failed_csv = run_dir / f"failed_tasks_{model_key}.csv"
    retry_manifest_csv = run_dir / f"retry_manifest_{model_key}.csv"
    out_df.to_csv(result_csv, index=False, encoding="utf-8")
    failed_df = out_df[out_df["call_status"] == "failed"].copy()
    failed_df.to_csv(failed_csv, index=False, encoding="utf-8")
    retry_cols = [
        "row_id",
        "task_key",
        "source_key",
        "stock_code",
        "year",
        "paragraph_id",
        "sent_id",
        "char_offset_start",
        "char_offset_end",
        "sentence_text",
        "matched_keywords",
        "context_prev_sentence",
        "context_next_sentence",
        "context",
        "call_status",
        "call_attempts",
        "call_error",
    ]
    retry_cols = [col for col in retry_cols if col in failed_df.columns]
    failed_df[retry_cols].to_csv(retry_manifest_csv, index=False, encoding="utf-8")
    return {
        "result_csv": str(result_csv),
        "failed_csv": str(failed_csv),
        "retry_manifest_csv": str(retry_manifest_csv),
    }


def summarize_metrics(run_dir: Path, completed: Dict[str, Dict], total_tasks: int) -> Dict:
    attempts = load_jsonl(run_dir / "logs" / "request_attempts.jsonl")
    network_events = load_jsonl(run_dir / "logs" / "network_events.jsonl")
    latencies = sorted(
        [
            float(item["latency_sec"])
            for item in completed.values()
            if item.get("status") == "success" and item.get("latency_sec") not in (None, "")
        ]
    )
    p95_latency = 0.0
    if latencies:
        p95_latency = round(latencies[int((len(latencies) - 1) * 0.95)], 3)
    attempts_values = [int(item.get("attempts", 0)) for item in completed.values()]
    network_retry_values = [int(item.get("network_retries", 0)) for item in completed.values()]
    retryable_errors = sum(1 for record in attempts if record.get("status") == "error" and record.get("retryable_network"))
    return {
        "total_tasks": total_tasks,
        "completed_records": len(completed),
        "success_records": sum(1 for item in completed.values() if item.get("status") == "success"),
        "failed_records": sum(1 for item in completed.values() if item.get("status") == "failed"),
        "pending_records": max(total_tasks - len(completed), 0),
        "request_attempts": len(attempts),
        "retryable_errors": retryable_errors,
        "retryable_error_rate": round(retryable_errors / max(len(attempts), 1), 4),
        "network_wait_events": sum(1 for event in network_events if event.get("event") == "network_wait"),
        "avg_attempts_per_record": round(sum(attempts_values) / max(len(attempts_values), 1), 4),
        "avg_network_retries_per_record": round(sum(network_retry_values) / max(len(network_retry_values), 1), 4),
        "p95_latency_sec": p95_latency,
        "max_latency_sec": round(latencies[-1], 3) if latencies else 0.0,
    }


def execute_requests(
    *,
    run_dir: Path,
    prepared_df: pd.DataFrame,
    system_prompt: str,
    user_template: str,
    routes: Sequence[Dict],
    max_retries: int,
    request_timeout: int,
    max_workers: int,
    network_backoff_base: int,
    network_backoff_max: int,
    temperature: float,
    top_p: float,
    session_max_new_tasks: int,
    session_max_seconds: int,
    mode: str,
    tracker=None,
    resume: bool = False,
    rerun_failed: bool = False,
) -> Dict:
    if not routes:
        raise ValueError("At least one active API route is required")
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = log_dir / "task_state.jsonl"
    attempts_path = log_dir / "request_attempts.jsonl"
    network_events_path = log_dir / "network_events.jsonl"
    completed = BASE.load_final_state(state_path)
    if rerun_failed:
        completed = {key: value for key, value in completed.items() if value.get("status") != "failed"}

    total_rpm = sum(int(route["rpm_limit"]) for route in routes)
    route_cycle = build_weighted_route_cycle(routes)
    if not route_cycle:
        raise ValueError("At least one weighted route slot is required")
    unique_models = sorted({route["model"] for route in routes})
    model_label = unique_models[0] if len(unique_models) == 1 else "+".join(unique_models)

    if tracker is None:
        tracker = BASE.ProgressTracker(run_dir, model_label, total_rpm)
    else:
        with tracker._lock:
            tracker.model = model_label
            tracker.global_rpm = total_rpm
            tracker.state["model"] = model_label
            tracker._write_summary()

    total_tasks = len(prepared_df)
    worker_count = resolve_worker_count(max_workers, total_tasks - len(completed), total_rpm)
    tracker.set_stage("running_requests")
    tracker.set_task_totals(
        total=total_tasks,
        completed=len(completed),
        success=sum(1 for record in completed.values() if record.get("status") == "success"),
        failed=sum(1 for record in completed.values() if record.get("status") == "failed"),
        attempts_total=count_jsonl_lines(attempts_path),
    )
    tracker.set_worker_count(worker_count)
    tracker.add_note(f"Effective worker_count={worker_count} under total {total_rpm} RPM across {len(routes)} routes.")
    tracker.add_note(
        "Route scheduling weights: "
        + "; ".join(f"{route['route_id']}={int(route.get('route_weight', route['rpm_limit']))}" for route in routes)
    )

    atomic_write_json(
        run_dir / "run_metadata.json",
        {
            "created_at": now_str(),
            "run_id": run_dir.name,
            "mode": mode,
            "resolved_models": unique_models,
            "global_rpm": total_rpm,
            "request_timeout": request_timeout,
            "max_retries": max_retries,
            "worker_count_effective": worker_count,
            "temperature": temperature,
            "top_p": top_p,
            "session_max_new_tasks": session_max_new_tasks,
            "session_max_seconds": session_max_seconds,
            "resume": resume,
            "rerun_failed": rerun_failed,
            "prepared_rows": len(prepared_df),
            "route_schedule_cycle": [routes[idx]["route_id"] for idx in route_cycle],
            "routes": [
                {
                    "route_id": route["route_id"],
                    "api_file": route["api_file"],
                    "api_file_name": route["api_file_name"],
                    "endpoint_masked": route["endpoint_masked"],
                    "model": route["model"],
                    "rpm_limit": route["rpm_limit"],
                    "route_weight": int(route.get("route_weight", route["rpm_limit"])),
                }
                for route in routes
            ],
        },
    )

    limiters = {route["route_id"]: BASE.SlidingWindowRateLimiter(int(route["rpm_limit"]), 60) for route in routes}
    io_lock = threading.Lock()
    session = SessionController(session_max_new_tasks, session_max_seconds, time.time())
    route_count = len(routes)

    def run_task(task: Dict) -> Dict:
        tracker.task_started()
        attempt = 0
        failure_retry_count = 0
        network_retry_count = 0
        last_error = ""
        while True:
            attempt += 1
            tracker.increment_attempts()
            route = routes[(task["route_start_idx"] + attempt - 1) % route_count]
            limiters[route["route_id"]].acquire()
            req_ts = now_str()
            response_text = ""
            started = time.time()
            try:
                response_text = BASE.call_chat_completion(
                    endpoint=route["endpoint"],
                    api_key=route["api_key"],
                    model=route["model"],
                    system_prompt=system_prompt,
                    user_prompt=task["prompt"],
                    temperature=temperature,
                    top_p=top_p,
                    timeout_seconds=request_timeout,
                )
                latency = round(time.time() - started, 3)
                resp_ts = now_str()
                content, parsed = extract_and_normalize_response(response_text)
                append_jsonl(
                    attempts_path,
                    {
                        "time": now_str(),
                        "row_id": task["row_id"],
                        "task_key": task["task_key"],
                        "source_key": task["source_key"],
                        "model": route["model"],
                        "api_route_id": route["route_id"],
                        "api_file_name": route["api_file_name"],
                        "api_endpoint_masked": route["endpoint_masked"],
                        "attempt": attempt,
                        "status": "success",
                        "latency_sec": latency,
                    },
                    io_lock,
                )
                tracker.task_finished("success")
                return {
                    "row_id": task["row_id"],
                    "task_key": task["task_key"],
                    "source_key": task["source_key"],
                    "model": route["model"],
                    "api_route_id": route["route_id"],
                    "api_file_name": route["api_file_name"],
                    "api_endpoint_masked": route["endpoint_masked"],
                    "status": "success",
                    "attempts": attempt,
                    "network_retries": network_retry_count,
                    "error": "",
                    "request_ts": req_ts,
                    "response_ts": resp_ts,
                    "latency_sec": latency,
                    "raw_content": content,
                    "parsed_json": parsed,
                }
            except Exception as exc:
                latency = round(time.time() - started, 3)
                last_error = describe_exception(exc)
                retryable_network, wait_hint = BASE.is_retryable_network_error(exc)
                append_jsonl(
                    attempts_path,
                    {
                        "time": now_str(),
                        "row_id": task["row_id"],
                        "task_key": task["task_key"],
                        "source_key": task["source_key"],
                        "model": route["model"],
                        "api_route_id": route["route_id"],
                        "api_file_name": route["api_file_name"],
                        "api_endpoint_masked": route["endpoint_masked"],
                        "attempt": attempt,
                        "status": "error",
                        "retryable_network": retryable_network,
                        "error": last_error,
                        "latency_sec": latency,
                        "response_excerpt": response_text[:500],
                    },
                    io_lock,
                )
                if retryable_network:
                    network_retry_count += 1
                    backoff = wait_hint if wait_hint is not None else min(
                        network_backoff_base * (2 ** min(network_retry_count - 1, 4)),
                        network_backoff_max,
                    )
                    backoff = int(backoff + random.uniform(0.2, 0.9))
                    append_jsonl(
                        network_events_path,
                        {
                            "time": now_str(),
                            "row_id": task["row_id"],
                            "task_key": task["task_key"],
                            "source_key": task["source_key"],
                            "api_route_id": route["route_id"],
                            "event": "network_wait",
                            "wait_seconds": backoff,
                            "error": last_error,
                        },
                        io_lock,
                    )
                    tracker.begin_network_wait(last_error, backoff, task["task_key"])
                    try:
                        time.sleep(backoff)
                    finally:
                        tracker.end_network_wait()
                    continue

                failure_retry_count += 1
                if failure_retry_count <= max_retries:
                    time.sleep(min((2 ** min(failure_retry_count - 1, 4)) + random.uniform(0.2, 0.8), 30))
                    continue

                tracker.task_finished(
                    "failed",
                    {
                        "time": now_str(),
                        "row_id": task["row_id"],
                        "task_key": task["task_key"],
                        "attempts": attempt,
                        "error": last_error,
                    },
                )
                return {
                    "row_id": task["row_id"],
                    "task_key": task["task_key"],
                    "source_key": task["source_key"],
                    "model": route["model"],
                    "api_route_id": route["route_id"],
                    "api_file_name": route["api_file_name"],
                    "api_endpoint_masked": route["endpoint_masked"],
                    "status": "failed",
                    "attempts": attempt,
                    "network_retries": network_retry_count,
                    "error": last_error,
                    "request_ts": "",
                    "response_ts": "",
                    "latency_sec": None,
                    "raw_content": "",
                    "parsed_json": {},
                }

    def pending_task_iter():
        route_cursor = 0
        for row in prepared_df.to_dict("records"):
            if row["task_key"] in completed:
                continue
            yield {
                "row_id": int(row["row_id"]),
                "task_key": row["task_key"],
                "source_key": row["source_key"],
                "prompt": prompt_for_row(user_template, row),
                "route_start_idx": route_cycle[route_cursor % len(route_cycle)],
            }
            route_cursor += 1

    tracker.add_note("Request stage started.")
    task_iterator = pending_task_iter()
    futures = set()

    def maybe_submit_next(pool) -> None:
        if not session.can_schedule_more():
            return
        try:
            task = next(task_iterator)
        except StopIteration:
            return
        session.record_scheduled()
        futures.add(pool.submit(run_task, task))

    if total_tasks - len(completed) > 0:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            for _ in range(worker_count):
                maybe_submit_next(pool)
            while futures:
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                for fut in done:
                    rec = fut.result()
                    completed[rec["task_key"]] = rec
                    append_jsonl(state_path, rec, io_lock)
                    maybe_submit_next(pool)

    if session.stop_reason:
        tracker.add_note(f"Session stopped early due to {session.stop_reason}. Resume the same run later.")

    tracker.set_stage("finalizing")
    outputs = export_outputs(run_dir, prepared_df, completed, model_label)
    metrics = summarize_metrics(run_dir, completed, total_tasks)
    final_stage = "session_paused" if metrics["pending_records"] > 0 and session.stop_reason else "completed"
    atomic_write_json(
        run_dir / "run_summary.json",
        {
            "completed_at": now_str(),
            "status": final_stage,
            "run_dir": str(run_dir),
            "model": model_label,
            "global_rpm": total_rpm,
            "metrics": metrics,
            "session": session.snapshot(),
            "outputs": outputs,
            "resume_command": f"python .\\run_qwen_v2_3_full.py --run-id {run_dir.name} --resume",
            "rerun_failed_command": f"python .\\run_qwen_v2_3_full.py --run-id {run_dir.name} --resume --rerun-failed",
        },
    )
    tracker.add_note("Final outputs exported.")
    tracker.set_stage(final_stage)
    return {"metrics": metrics, "outputs": outputs, "status": final_stage}


def evaluate_pressure_stage(current_metrics: Dict, previous_metrics: Optional[Dict]) -> Dict:
    reasons: List[str] = []
    if int(current_metrics.get("failed_records", 0)) > 0:
        reasons.append("permanent_failure")
    if float(current_metrics.get("retryable_error_rate", 0.0)) >= 0.05:
        reasons.append("retryable_error_rate")
    if int(current_metrics.get("network_wait_events", 0)) >= 3:
        reasons.append("sustained_network_wait")
    prev_p95 = float(previous_metrics.get("p95_latency_sec", 0.0)) if previous_metrics else 0.0
    curr_p95 = float(current_metrics.get("p95_latency_sec", 0.0))
    if prev_p95 > 0 and curr_p95 >= max(prev_p95 * 1.8, prev_p95 + 20.0):
        reasons.append("p95_latency_spike")
    return {"unstable": bool(reasons), "reasons": reasons}


def write_pressure_report(run_dir: Path, stage_records: List[Dict]) -> None:
    unstable_stage = next((record for record in stage_records if record["evaluation"]["unstable"]), None)
    if unstable_stage is None:
        upper_bound = f">={stage_records[-1]['rpm']}"
        lower_bound = stage_records[-1]["rpm"]
        recommended = 100 if stage_records[-1]["rpm"] >= 100 else stage_records[-1]["rpm"]
    else:
        upper_bound = unstable_stage["rpm"]
        previous = None
        for record in stage_records:
            if record["rpm"] == unstable_stage["rpm"]:
                break
            previous = record
        lower_bound = previous["rpm"] if previous else 0
        recommended = lower_bound

    atomic_write_json(
        run_dir / "pressure_test_report.json",
        {
            "created_at": now_str(),
            "stages": stage_records,
            "upper_bound_rpm": upper_bound,
            "stable_lower_bound_rpm": lower_bound,
            "recommended_full_run_rpm": recommended,
        },
    )
    pd.DataFrame(
        [
            {
                "rpm": item["rpm"],
                "status": "unstable" if item["evaluation"]["unstable"] else "stable",
                "reasons": ";".join(item["evaluation"]["reasons"]),
                "success_records": item["metrics"]["success_records"],
                "failed_records": item["metrics"]["failed_records"],
                "retryable_error_rate": item["metrics"]["retryable_error_rate"],
                "network_wait_events": item["metrics"]["network_wait_events"],
                "p95_latency_sec": item["metrics"]["p95_latency_sec"],
                "avg_attempts_per_record": item["metrics"]["avg_attempts_per_record"],
                "avg_network_retries_per_record": item["metrics"]["avg_network_retries_per_record"],
            }
            for item in stage_records
        ]
    ).to_csv(run_dir / "pressure_test_report.csv", index=False, encoding="utf-8")
    atomic_write_json(
        run_dir / "recommended_runtime_profile.json",
        {
            "created_at": now_str(),
            "recommended_full_run_rpm": recommended,
            "upper_bound_rpm": upper_bound,
            "stable_lower_bound_rpm": lower_bound,
        },
    )


def write_cascade_run_summary(
    run_dir: Path,
    *,
    status: str,
    prepared_df: pd.DataFrame,
    flash_completed: Dict[str, Dict],
    plus_completed: Dict[str, Dict],
    flash_result: Optional[Dict],
    plus_result: Optional[Dict],
    outputs: Dict[str, str],
    tracker: BASE.ProgressTracker,
) -> None:
    cascade_metrics = summarize_cascade_metrics(prepared_df, flash_completed, plus_completed)
    payload = {
        "completed_at": now_str(),
        "status": status,
        "run_dir": str(run_dir),
        "pipeline": {
            "primary_stage": FLASH_STAGE_NAME,
            "review_stage": PLUS_STAGE_NAME,
        },
        "metrics": cascade_metrics,
        "flash_stage": flash_result or {},
        "plus_stage": plus_result or {},
        "outputs": outputs,
        "resume_command": f"python .\\run_qwen_v2_3_full.py --run-id {run_dir.name} --resume",
        "rerun_failed_command": f"python .\\run_qwen_v2_3_full.py --run-id {run_dir.name} --resume --rerun-failed",
    }
    atomic_write_json(run_dir / "run_summary.json", payload)
    tracker.set_task_totals(
        total=cascade_metrics["total_tasks"],
        completed=cascade_metrics["final_success_records"] + cascade_metrics["final_failed_records"],
        success=cascade_metrics["final_success_records"],
        failed=cascade_metrics["final_failed_records"],
        attempts_total=(
            int((flash_result or {}).get("metrics", {}).get("request_attempts", 0))
            + int((plus_result or {}).get("metrics", {}).get("request_attempts", 0))
        ),
    )


def run_pressure_test(args: argparse.Namespace) -> Path:
    input_csv = resolve_path(args.input_csv)
    sentence_table_csv = resolve_path(args.sentence_table_csv)
    output_root = resolve_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    run_id = args.run_id or make_run_id(PRESSURE_RUN_ID_PREFIX)
    run_dir = output_root / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    archive_reference_files(run_dir)
    tracker = BASE.ProgressTracker(run_dir, "pressure_probe", 1)

    system_prompt = read_text(resolve_path(args.system_prompt)).strip()
    user_template = read_text(resolve_path(args.user_prompt)).strip()
    api_specs = resolve_api_specs(args)
    model_candidates = resolve_primary_model_candidates(args)
    route_weight_map = resolve_route_weight_map(
        api_specs,
        args.primary_route_weights or args.route_weights,
        "--route-weights",
    )

    raw_df = enrich_task_identity(load_input_dataframe(input_csv, limit=args.limit))
    sample_df = select_pressure_sample(raw_df, args.pressure_sample_size, args.pressure_seed)
    write_pressure_sample_artifacts(run_dir, sample_df)
    prepared_df = prepare_input_with_context(
        run_dir=run_dir,
        sentence_table_csv=sentence_table_csv,
        tracker=tracker,
        chunksize=args.context_chunksize,
        prepared_filename="pressure_sample_with_context.csv",
        input_df=sample_df,
    )
    routes = resolve_active_routes(
        run_dir=run_dir,
        output_root=output_root,
        api_specs=api_specs,
        model_candidates=model_candidates,
        system_prompt=system_prompt,
        user_template=user_template,
        sample_row=prepared_df.iloc[0].to_dict(),
        temperature=args.temperature,
        top_p=args.top_p,
        probe_timeout=args.probe_timeout,
    )
    routes = apply_route_weight_map(routes, route_weight_map)

    stage_records: List[Dict] = []
    previous_metrics: Optional[Dict] = None
    if len(routes) > 1:
        pressure_steps = [sum(int(route["rpm_limit"]) for route in routes)]
    else:
        pressure_steps = parse_rpm_steps(args.pressure_rpm_steps)

    for rpm in pressure_steps:
        stage_dir = run_dir / "stages" / f"rpm_{rpm:03d}"
        if len(routes) == 1:
            stage_routes = [dict(routes[0], rpm_limit=rpm)]
        else:
            stage_routes = [dict(route) for route in routes]
        result = execute_requests(
            run_dir=stage_dir,
            prepared_df=prepared_df,
            system_prompt=system_prompt,
            user_template=user_template,
            routes=stage_routes,
            max_retries=args.max_retries,
            request_timeout=args.request_timeout,
            max_workers=args.max_workers,
            network_backoff_base=args.network_backoff_base,
            network_backoff_max=args.network_backoff_max,
            temperature=args.temperature,
            top_p=args.top_p,
            session_max_new_tasks=0,
            session_max_seconds=0,
            mode="pressure_stage",
        )
        evaluation = evaluate_pressure_stage(result["metrics"], previous_metrics)
        stage_records.append({"rpm": rpm, "run_dir": str(stage_dir), "metrics": result["metrics"], "evaluation": evaluation})
        if evaluation["unstable"]:
            break
        previous_metrics = result["metrics"]

    write_pressure_report(run_dir, stage_records)
    tracker.set_stage("completed")
    return run_dir


def run_full(args: argparse.Namespace) -> Path:
    input_csv = resolve_path(args.input_csv)
    sentence_table_csv = resolve_path(args.sentence_table_csv)
    output_root = resolve_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    run_id = args.run_id or make_run_id(RUN_ID_PREFIX)
    run_dir = output_root / run_id
    if run_dir.exists() and not args.resume:
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    if args.resume and not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found for resume: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    archive_reference_files(run_dir)
    tracker = BASE.ProgressTracker(run_dir, "preparing", 1)

    system_prompt = read_text(resolve_path(args.system_prompt)).strip()
    user_template = read_text(resolve_path(args.user_prompt)).strip()
    api_specs = resolve_api_specs(args)
    prepared_df = prepare_input_with_context(
        run_dir=run_dir,
        sentence_table_csv=sentence_table_csv,
        tracker=tracker,
        chunksize=args.context_chunksize,
        input_csv=input_csv,
        limit=args.limit,
    )

    if args.prepare_only:
        tracker.set_stage("prepare_only_completed")
        tracker.add_note("Prepare-only mode completed.")
        return run_dir

    primary_model_candidates = resolve_primary_model_candidates(args)
    review_model_candidates = resolve_review_model_candidates(args)
    primary_route_weight_map = resolve_route_weight_map(
        api_specs,
        args.primary_route_weights or args.route_weights,
        "--primary-route-weights",
    )
    review_route_weight_map = resolve_route_weight_map(
        api_specs,
        args.review_route_weights or args.route_weights,
        "--review-route-weights",
    )

    flash_stage_dir = run_dir / "stages" / FLASH_STAGE_NAME
    plus_stage_dir = run_dir / "stages" / PLUS_STAGE_NAME
    flash_stage_dir.mkdir(parents=True, exist_ok=True)
    plus_stage_dir.mkdir(parents=True, exist_ok=True)

    flash_routes = resolve_active_routes(
        run_dir=flash_stage_dir,
        output_root=output_root,
        api_specs=api_specs,
        model_candidates=primary_model_candidates,
        system_prompt=system_prompt,
        user_template=user_template,
        sample_row=prepared_df.iloc[0].to_dict(),
        temperature=args.temperature,
        top_p=args.top_p,
        probe_timeout=args.probe_timeout,
    )
    flash_routes = apply_route_weight_map(flash_routes, primary_route_weight_map)
    tracker.add_note(
        "Resolved Flash routes: "
        + "; ".join(
            f"{route['route_id']}={route['endpoint_masked']}@{route['model']}:{route['rpm_limit']}rpm:w{route['route_weight']}"
            for route in flash_routes
        )
    )
    tracker.set_stage(FLASH_STAGE_NAME)
    tracker.add_note("Flash primary stage started.")
    flash_result = execute_requests(
        run_dir=flash_stage_dir,
        prepared_df=prepared_df,
        system_prompt=system_prompt,
        user_template=user_template,
        routes=flash_routes,
        max_retries=args.max_retries,
        request_timeout=args.request_timeout,
        max_workers=args.max_workers,
        network_backoff_base=args.network_backoff_base,
        network_backoff_max=args.network_backoff_max,
        temperature=args.temperature,
        top_p=args.top_p,
        session_max_new_tasks=args.session_max_new_tasks,
        session_max_seconds=args.session_max_seconds,
        mode=FLASH_STAGE_NAME,
        resume=args.resume,
        rerun_failed=args.rerun_failed,
    )
    flash_completed = load_stage_completed(flash_stage_dir)
    plus_completed = load_stage_completed(plus_stage_dir)

    if flash_result["status"] != "completed":
        write_plus_review_queue_artifacts(run_dir, build_plus_review_queue(prepared_df, flash_completed))
        outputs = export_cascade_outputs(run_dir, prepared_df, flash_completed, plus_completed)
        tracker.add_note("Flash primary stage paused before Plus review could start.")
        write_cascade_run_summary(
            run_dir,
            status="session_paused",
            prepared_df=prepared_df,
            flash_completed=flash_completed,
            plus_completed=plus_completed,
            flash_result=flash_result,
            plus_result=None,
            outputs=outputs,
            tracker=tracker,
        )
        tracker.set_stage("session_paused")
        return run_dir

    review_df = build_plus_review_queue(prepared_df, flash_completed)
    write_plus_review_queue_artifacts(run_dir, review_df)
    tracker.add_note(f"Flash primary stage completed. Plus review candidates={len(review_df)}.")

    plus_result: Optional[Dict] = None
    if len(review_df) > 0:
        plus_routes = resolve_active_routes(
            run_dir=plus_stage_dir,
            output_root=output_root,
            api_specs=api_specs,
            model_candidates=review_model_candidates,
            system_prompt=system_prompt,
            user_template=user_template,
            sample_row=review_df.iloc[0].to_dict(),
            temperature=args.temperature,
            top_p=args.top_p,
            probe_timeout=args.probe_timeout,
        )
        plus_routes = apply_route_weight_map(plus_routes, review_route_weight_map)
        tracker.add_note(
            "Resolved Plus routes: "
            + "; ".join(
                f"{route['route_id']}={route['endpoint_masked']}@{route['model']}:{route['rpm_limit']}rpm:w{route['route_weight']}"
                for route in plus_routes
            )
        )
        tracker.set_stage(PLUS_STAGE_NAME)
        tracker.add_note("Plus review stage started.")
        plus_result = execute_requests(
            run_dir=plus_stage_dir,
            prepared_df=review_df,
            system_prompt=system_prompt,
            user_template=user_template,
            routes=plus_routes,
            max_retries=args.max_retries,
            request_timeout=args.request_timeout,
            max_workers=args.max_workers,
            network_backoff_base=args.network_backoff_base,
            network_backoff_max=args.network_backoff_max,
            temperature=args.temperature,
            top_p=args.top_p,
            session_max_new_tasks=args.session_max_new_tasks,
            session_max_seconds=args.session_max_seconds,
            mode=PLUS_STAGE_NAME,
            resume=args.resume,
            rerun_failed=args.rerun_failed,
        )
        plus_completed = load_stage_completed(plus_stage_dir)
    else:
        tracker.add_note("Plus review stage skipped because Flash produced no review candidates.")
        atomic_write_json(
            plus_stage_dir / "run_summary.json",
            {
                "completed_at": now_str(),
                "status": "skipped",
                "run_dir": str(plus_stage_dir),
                "reason": "no_review_candidates",
                "review_candidate_rows": 0,
            },
        )

    outputs = export_cascade_outputs(run_dir, prepared_df, flash_completed, plus_completed)
    overall_status = "completed"
    if plus_result and plus_result["status"] != "completed":
        overall_status = "session_paused"
        tracker.add_note("Plus review stage paused. Resume the same run later.")
    elif not plus_result:
        tracker.add_note("Final outputs exported from Flash primary only.")
    else:
        tracker.add_note("Final outputs exported after Flash + Plus cascade.")

    write_cascade_run_summary(
        run_dir,
        status=overall_status,
        prepared_df=prepared_df,
        flash_completed=flash_completed,
        plus_completed=plus_completed,
        flash_result=flash_result,
        plus_result=plus_result,
        outputs=outputs,
        tracker=tracker,
    )
    tracker.set_stage(overall_status)
    return run_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prompt v2.4 qwen runner with Flash primary labeling, Plus review fallback, adaptive context, and session stop/resume.")
    p.add_argument("--input-csv", default=str(DEFAULT_INPUT_CSV))
    p.add_argument("--sentence-table-csv", default=str(DEFAULT_SENTENCE_TABLE_CSV))
    p.add_argument("--system-prompt", default=str(DEFAULT_SYSTEM_PROMPT))
    p.add_argument("--user-prompt", default=str(DEFAULT_USER_PROMPT))
    p.add_argument("--api-file", default=str(DEFAULT_API_FILE))
    p.add_argument("--api-files", default=",".join(DEFAULT_API_FILES))
    p.add_argument("--api-rpms", default=",".join(str(item) for item in DEFAULT_API_RPMS))
    p.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    p.add_argument("--run-id", default="")
    p.add_argument("--model-candidates", default="", help="Legacy alias for primary model candidates.")
    p.add_argument("--primary-model-candidates", default=",".join(PRIMARY_MODEL_CANDIDATES_DEFAULT))
    p.add_argument("--review-model-candidates", default=",".join(REVIEW_MODEL_CANDIDATES_DEFAULT))
    p.add_argument("--route-weights", default="", help="Global route weights aligned to --api-files. Defaults to --api-rpms.")
    p.add_argument("--primary-route-weights", default="", help="Primary-stage route weights aligned to --api-files.")
    p.add_argument("--review-route-weights", default="", help="Review-stage route weights aligned to --api-files.")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--global-rpm", type=int, default=0, help="0 means auto from a pressure report or fallback to 100.")
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--request-timeout", type=int, default=240)
    p.add_argument("--probe-timeout", type=int, default=90)
    p.add_argument("--max-workers", type=int, default=0, help="0 means auto.")
    p.add_argument("--context-chunksize", type=int, default=200000)
    p.add_argument("--network-backoff-base", type=int, default=15)
    p.add_argument("--network-backoff-max", type=int, default=300)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rerun-failed", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--pressure-test", action="store_true")
    p.add_argument("--pressure-report", default="")
    p.add_argument("--pressure-sample-size", type=int, default=PRESSURE_SAMPLE_SIZE_DEFAULT)
    p.add_argument("--pressure-rpm-steps", default=",".join(str(item) for item in PRESSURE_RPM_STEPS_DEFAULT))
    p.add_argument("--pressure-seed", type=int, default=PRESSURE_SEED_DEFAULT)
    p.add_argument("--session-max-seconds", type=int, default=SESSION_MAX_SECONDS_DEFAULT)
    p.add_argument("--session-max-new-tasks", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume and not args.run_id:
        raise ValueError("--resume requires --run-id")
    run_dir = run_pressure_test(args) if args.pressure_test else run_full(args)
    print(f"RUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
