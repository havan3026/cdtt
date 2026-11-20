"""Nạp bộ tài liệu mẫu trong thư mục `demo_docs` (dùng cho `quycheneu demo`, `ui --demo` và `eval`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from quycheneu.app import App
from quycheneu.ingest import IngestResult, ingest_file
from quycheneu.ingest.parsers import SUPPORTED


def load_manifest(dataset_dir: Path, app: App) -> list[IngestResult]:
    manifest_file = dataset_dir / "manifest.json"
    entries: list[dict] = []
    seen: set[str] = set()
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        for entry in manifest.get("files", []):
            if (dataset_dir / entry["path"]).exists():
                entries.append(entry)
                seen.add(entry["path"].replace("\\", "/"))

    # Tự động quét thêm các file nằm trong library/ hoặc personal/ chưa khai báo trong manifest.json
    for kind in ("library", "personal"):
        sub = dataset_dir / kind
        if not sub.exists():
            continue
        for f in sorted(sub.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in SUPPORTED:
                continue
            rel = f.relative_to(dataset_dir).as_posix()
            if rel not in seen:
                entries.append({"path": rel, "kind": kind, "course": "Quy chế" if kind == "library" else None})
                seen.add(rel)

    results = [
        ingest_file(dataset_dir / entry["path"], app.db, app.vault, course=entry.get("course"),
                    semester=entry.get("semester"), kind=entry.get("kind"), rebuild_graph=False)
        for entry in entries
    ]
    if any(not r.duplicate for r in results):
        from quycheneu.graph import KnowledgeGraph

        KnowledgeGraph(app.db).rebuild()
    return results


def register_in_manifest(src_file: Path, dataset_dir: Path, *, course: str | None = None,
                         semester: int | None = None, kind: str | None = None) -> Path:
    """Sao chép file vào `demo_docs/library` (hoặc `personal`) và cập nhật `manifest.json`."""
    target_kind = kind or "library"
    dest_dir = dataset_dir / target_kind
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / src_file.name
    if src_file.resolve() != dest_file.resolve():
        shutil.copy2(src_file, dest_file)

    rel = dest_file.relative_to(dataset_dir).as_posix()
    manifest_file = dataset_dir / "manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    else:
        manifest = {"description": "Bộ dữ liệu văn bản Quy chế Học vụ NEU.", "files": []}

    if not any(e.get("path") == rel for e in manifest.get("files", [])):
        entry: dict = {"path": rel, "kind": target_kind}
        if course or target_kind == "library":
            entry["course"] = course or "Quy chế"
        if semester is not None:
            entry["semester"] = semester
        manifest.setdefault("files", []).append(entry)
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest_file


def unregister_from_manifest(filename: str, dataset_dir: Path, *, kind: str = "library") -> bool:
    """Xóa file khỏi `demo_docs/library` (hoặc `personal`) và gỡ khỏi `manifest.json`."""
    dest_file = dataset_dir / kind / filename
    removed = False
    if dest_file.exists():
        dest_file.unlink()
        removed = True
    rel = f"{kind}/{filename}"
    manifest_file = dataset_dir / "manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        before = len(manifest.get("files", []))
        manifest["files"] = [
            e for e in manifest.get("files", [])
            if e.get("path", "").replace("\\", "/") != rel and Path(e.get("path", "")).name != filename
        ]
        if len(manifest["files"]) != before:
            manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            removed = True
    return removed
