"""Các hàm dùng chung cho bộ công cụ tạo dữ liệu Gold cục bộ."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.json"
DEFAULT_WORK_DIR = PROJECT_ROOT / "data" / "gold_work"
DEFAULT_GOLD_DIR = PROJECT_ROOT / "data" / "gold"


def utc_now_iso() -> str:
    """Trả về dấu thời gian UTC chuẩn ISO-8601."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def compute_sha256(path: Path) -> str:
    """Tính SHA-256 của một tệp nhị phân/văn bản."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    """Đọc tệp JSON UTF-8."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    """Ghi tệp JSON UTF-8 định dạng dễ đọc, tự tạo thư mục cha."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Nối một bản ghi JSONL vào tệp log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def append_audit_log(
    doc_work_dir: Path,
    event: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Ghi một sự kiện kiểm toán vào ``audit_log.jsonl`` trong thư mục làm việc của bài."""
    entry: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "event": event,
    }
    if details:
        entry.update(details)
    append_jsonl(doc_work_dir / "audit_log.jsonl", entry)


def format_chunk_id(chunk_index: int) -> str:
    """Chuẩn hóa tên chunk dạng ``chunk_001``."""
    return f"chunk_{chunk_index:03d}"


def normalize_chunk_id(raw_chunk_id: str | int) -> str:
    """Chấp nhận ``1``, ``'1'``, ``'001'`` hoặc ``'chunk_001'`` và trả về ``chunk_001``."""
    if isinstance(raw_chunk_id, int):
        return format_chunk_id(raw_chunk_id)
    text = str(raw_chunk_id).strip()
    if text.isdigit():
        return format_chunk_id(int(text))
    if text.startswith("chunk_") and text[6:].isdigit():
        return format_chunk_id(int(text[6:]))
    return text


def is_valid_int(value: Any) -> bool:
    """Kiểm tra số nguyên không âm (loại trừ ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0

