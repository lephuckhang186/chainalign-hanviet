"""Run CPU paper conditions with optional CUDA embedding preparation."""

import csv
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import tomllib
from urllib.parse import quote

import numpy as np

from encoders.document_cache import DocumentSpanCache, sha256_file
from .runner import condition_inputs, read_effective, run_condition, run_dtw
from .scoring import Counts, micro
from .systems import align_prepared


def _digest(values):
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(path.suffix + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    scratch.replace(path)


def _json(path, value):
    _write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


class SpanInputs:
    """Read full-document NPZ entries for the requested encoder profile."""

    def __init__(self, root, snapshot, profiles):
        self.root = Path(root)
        self.snapshot = snapshot
        self.profiles = profiles

    def read(self, document, condition, config):
        system = condition["system"]
        encoder = condition["encoder"]
        options = condition["parameters"]
        mode = "laser" if encoder == "laser" else "sentalign" if system == "sentalign" else "generic"
        if system == "sentalign":
            span = options["max_concatenations"]
        elif system == "vecalign":
            span = options["alignment_max_size"]
        else:
            span = options.get("max_align", config.seed.max_total_sentences) - 1
        corpus = condition["corpus"]
        requested = self.profiles.get(corpus, {}).get(encoder)
        base = self.root / corpus / "embedding_cache" / encoder
        matches = []
        doc_id = quote(document.id, safe="")
        paths = []
        for profile_root in sorted(base.glob("*")):
            if not profile_root.is_dir() or (requested and profile_root.name != requested):
                continue
            parts = document.id.split("/")
            nested = profile_root.joinpath(*parts)
            if len(parts) > 1 and all(part not in {"", ".", ".."} for part in parts) and nested.is_dir():
                directory = nested
            else:
                directory = profile_root / doc_id
            paths.extend((profile_root, path) for path in sorted(directory.glob(f"{mode}-k*.json")))
        for profile_root, path in paths:
            metadata = json.loads(path.read_text())
            context = metadata["context"]
            settings = context["encoder"]
            if settings.get("artifact_scope", "full-document") != "full-document":
                continue
            if encoder == "labse":
                fields = ("model_id", "revision", "batch_size", "max_sequence_length", "truncation")
                if any(settings.get(key) != getattr(config.embedding, key) for key in fields):
                    continue
            elif any(settings.get(key) != condition.get(key) for key in (
                "checkpoint_sha256", "tokenizer_sha256"
            )) or settings.get("backend") != condition.get("laser_backend", "official"):
                continue
            cached_span = metadata["span_settings"]["max_span"]
            if cached_span >= span:
                matches.append((profile_root, path, settings, cached_span))
        if not matches:
            raise ValueError(f"{document.id}: missing {mode} spans for current input/profile")
        if len(matches) != 1:
            raise ValueError(f"{document.id}: ambiguous {mode} cache; select a profile ID")
        profile_root, path, settings, cached_span = matches[0]
        cache = DocumentSpanCache(
            self.root, manifest_sha256=self.snapshot, corpus=corpus,
            document_id=document.id, source_texts=document.source, target_texts=document.target,
            encoder=settings, storage_root=path.parent,
        )
        entry = cache.load(mode, cached_span, document.source, document.target, path=path.with_suffix(".npz"))
        if entry is None:
            raise ValueError(f"{document.id}: missing {mode} cache payload")
        inputs = [{k: v for k, v in entry[side].items() if k <= span}
                  for side in ("source_embeddings", "target_embeddings")]
        width = 1024 if encoder == "laser" else 768
        if any(v.shape[1] != width for side in inputs for v in side.values()):
            raise ValueError(f"{document.id}: wrong embedding dimension")
        pad = None
        fingerprint = [entry["file_sha256"], sha256_file(path)]
        if system == "vecalign":
            pad_path = profile_root / "pad.npy"
            pad_info = json.loads(pad_path.with_suffix(".json").read_text())
            pad_hash = sha256_file(pad_path)
            pad = np.load(pad_path, allow_pickle=False)
            if (pad_info["file_sha256"] != pad_hash or pad_info["metadata"] != settings
                    or pad.shape != (width,) or pad.dtype != np.float32 or not np.isfinite(pad).all()):
                raise ValueError(f"{document.id}: invalid PAD for profile {profile_root.name}")
            fingerprint.append(pad_hash)
        return (*inputs, pad), fingerprint

    def prepare(self, doc, condition, config):
        (left, right, pad), _ = self.read(doc, condition, config)
        system = condition["system"]
        if system == "dtw":
            return partial(run_dtw, doc.source, doc.target, config, left, right)
        return partial(
            align_prepared, system, doc.source, doc.target, config, left, right,
            parameters=condition["parameters"], padding_embedding=pad,
            sentalign_python=condition.get("sentalign_python"),
        )


def build_plan(configs, manifest, cache, *, allow_encode=False,
               allow_gpu_encode=False, code_identity=""):
    """Collect the ready/blocked state before scheduling any condition."""
    planned = []
    manifest_hash = sha256_file(manifest)
    for path in configs:
        effective = read_effective(path)
        exp, corpus, system = (effective[k] for k in ("experiment", "corpus", "system"))
        row = dict(id=f"{exp}/{path.stem}", config=str(path), experiment=exp,
                   corpus=corpus, system=system, encoder=effective["encoder"],
                   status="ready", document_count=0, cache_hits=0, reason="")
        fingerprints = {}
        strategy = "runtime" if exp == "exp06" else "npz"
        try:
            condition, config, docs, _ = condition_inputs(effective, manifest)
            row["document_count"] = len(docs)
            failures = []
            if strategy == "npz":
                for doc in docs:
                    try:
                        _, fingerprints[doc.id] = cache.read(doc, condition, config)
                    except (OSError, ValueError, KeyError) as error:
                        failures.append(f"{doc.id}: {error}")
                row["cache_hits"] = len(fingerprints)
                if failures:
                    if allow_encode:
                        strategy = "encode"
                    else:
                        row["status"] = "blocked"
            if config.embedding.device not in {"cpu", "cuda"}:
                row["status"] = "blocked"
                failures.append("embedding.device must be cpu or cuda")
            elif config.embedding.device == "cuda" and not allow_gpu_encode:
                row["status"] = "blocked"
                failures.append("GPU embedding requires allow_gpu_encode=True")
            if system == "sentalign" and strategy != "runtime":
                interpreter = condition.get("sentalign_python")
                if interpreter and not Path(interpreter).is_file():
                    row["status"] = "blocked"
                    failures.append(f"missing SentAlign worker: {interpreter}")
            row["reason"] = " | ".join(failures)
        except (OSError, ValueError, KeyError) as error:
            row.update(status="blocked", reason=str(error))
        row["strategy"] = strategy
        row["identity"] = _digest([effective, manifest_hash, strategy, fingerprints, code_identity])
        planned.append(row)
    if not planned or len({item["id"] for item in planned}) != len(planned):
        raise ValueError("expected a nonempty selection of unique conditions")
    return planned


def _tsv(path, rows):
    import io
    stream = io.StringIO()
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    _write(path, stream.getvalue())


def _status(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def summarize(root, plan):
    rows = []
    for item in plan:
        directory = root / item["id"]
        status = _status(directory / "status.json")
        if status.get("identity") != item["identity"]:
            status = {}
        row = {**item, "status": status.get("status", item["status"])}
        row["error"] = status.get("message", "")
        for key in ("median_seconds", "successful_samples"):
            row[key] = status.get(key)
        results = directory / "results.json"
        if row["status"] == "ok" and results.is_file():
            documents = json.loads(results.read_text())
            for metric in ("strict", "lax"):
                if item["corpus"] == "opus_books":
                    values = {key: mean(doc[f"{metric}_metrics"][key] for doc in documents)
                              for key in ("precision", "recall", "f1")}
                else:
                    values = micro([Counts(**doc[metric]) for doc in documents]).metrics()
                row.update({f"{metric}_{key}": value for key, value in values.items()})
        rows.append(row)
    _tsv(root / "summary.tsv", rows)
    for exp in sorted({row["experiment"] for row in rows}):
        subset = [row for row in rows if row["experiment"] == exp]
        _tsv(root / exp / "summary.tsv", subset)
        _write(root / exp / "matrix.jsonl", "".join(json.dumps(row) + "\n" for row in subset))
        if exp == "exp04":
            _write(root / exp / "insertion_f1.svg", _insertion_svg(subset))
        elif exp == "exp06":
            timings = []
            for row in subset:
                timings.append({
                    "condition": row["id"],
                    "system": row["system"],
                    "size": row.get("source_count"),
                    "median_seconds": row.get("median_seconds"),
                    "successful_samples": row.get("successful_samples"),
                    "status": row["status"],
                    "error": row.get("error", ""),
                })
            _tsv(root / exp / "timings.tsv", timings)
            _write(root / exp / "runtime.svg", _runtime_svg(subset))
    return rows


def _insertion_svg(rows):
    width, height = 900, 530
    left, right, top, bottom = 78, 28, 60, 105
    plot_w, plot_h = width - left - right, height - top - bottom
    colors = {
        "chainalign": "#2563eb", "chainalign-no-length": "#0f766e",
        "bertalign": "#b45309", "sentalign": "#7c3aed", "vecalign": "#be123c",
    }
    values = {}
    for row in rows:
        name = row["id"].split("/", 1)[-1]
        system_position, ratio_text = name.rsplit("-", 1)
        position = "quarter" if system_position.endswith("-quarter") else "middle"
        system = system_position.removesuffix(f"-{position}")
        values.setdefault((system, position), []).append((int(ratio_text), row.get("strict_f1")))
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="450" y="30" text-anchor="middle" font-family="sans-serif" font-size="19">EXP-04 · Strict F1 theo tỷ lệ chèn</text>']
    for tick in range(0, 5):
        y = top + plot_h * tick / 4
        value = 1 - tick / 4
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#d1d5db"/>')
        lines.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.2f}</text>')
    for ratio in range(0, 61, 10):
        x = left + plot_w * ratio / 60
        lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="sans-serif" font-size="12">{ratio}%</text>')
    lines.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827"/>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#111827"/>')
    for (system, position), series in sorted(values.items()):
        series.sort()
        points = [(left + plot_w * ratio / 60, top + plot_h * (1 - value))
                  for ratio, value in series if value is not None]
        if points:
            point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            dash = ' stroke-dasharray="7 5"' if position == "middle" else ""
            color = colors.get(system, "#374151")
            lines.append(f'<polyline points="{point_text}" fill="none" stroke="{color}" stroke-width="2.2"{dash}/>')
            for x, y in points:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="{color}"/>')
    legend_y = top + plot_h + 52
    x = left
    for system, color in colors.items():
        lines.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 22}" y2="{legend_y}" stroke="{color}" stroke-width="2.2"/>')
        lines.append(f'<text x="{x + 28}" y="{legend_y + 4}" font-family="sans-serif" font-size="11">{system}</text>')
        x += 162
    lines.extend([f'<text x="{left + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="13">Câu chèn (% số câu nguồn)</text>',
                  f'<text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})" font-family="sans-serif" font-size="13">Strict F1</text>',
                  '<text x="680" y="52" font-family="sans-serif" font-size="11">liền: quarter · đứt: middle</text>', '</svg>'])
    return "\n".join(lines) + "\n"


def _runtime_svg(rows):
    import math

    width, height = 850, 500
    left, right, top, bottom = 85, 28, 58, 88
    plot_w, plot_h = width - left - right, height - top - bottom
    sizes = (200, 1000, 5000, 10000, 14000)
    colors = {"chainalign": "#2563eb", "bertalign": "#b45309",
              "sentalign": "#7c3aed", "vecalign": "#be123c"}
    values = {}
    for row in rows:
        name = row["id"].split("/", 1)[-1]
        system, size_text = name.rsplit("-", 1)
        value = row.get("median_seconds")
        if value is not None and value > 0:
            values[system, int(size_text)] = value
    positive = list(values.values())
    if positive:
        low = math.floor(math.log10(min(positive)))
        high = math.ceil(math.log10(max(positive)))
        if low == high:
            low -= 1
            high += 1
    else:
        low, high = -1, 1
    log_min, log_max = float(low), float(high)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="425" y="30" text-anchor="middle" font-family="sans-serif" font-size="19">EXP-06 · Thời gian gióng trên Colab CPU</text>']
    for exponent in range(low, high + 1):
        y = top + plot_h * (log_max - exponent) / (log_max - log_min)
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#d1d5db"/>')
        lines.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">10^{exponent}</text>')
    log_sizes = [math.log10(size) for size in sizes]
    min_size, max_size = log_sizes[0], log_sizes[-1]
    def x_position(size):
        return left + plot_w * (math.log10(size) - min_size) / (max_size - min_size)
    for size in sizes:
        x = x_position(size)
        lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="sans-serif" font-size="12">{size:,}</text>')
    lines.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827"/>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#111827"/>')
    for system, color in colors.items():
        points = [(x_position(size), top + plot_h * (log_max - math.log10(values[system, size])) / (log_max - log_min))
                  for size in sizes if (system, size) in values]
        if points:
            point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            lines.append(f'<polyline points="{point_text}" fill="none" stroke="{color}" stroke-width="2.2"/>')
            for x, y in points:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="{color}"/>')
    legend_y = top + plot_h + 52
    x = left + 90
    for system, color in colors.items():
        lines.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 22}" y2="{legend_y}" stroke="{color}" stroke-width="2.2"/>')
        lines.append(f'<text x="{x + 28}" y="{legend_y + 4}" font-family="sans-serif" font-size="12">{system}</text>')
        x += 150
    missing = sum(row.get("median_seconds") is None for row in rows)
    lines.extend([f'<text x="{left + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="13">Kích thước tiền tố N = M (câu, trục log)</text>',
                  f'<text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})" font-family="sans-serif" font-size="13">Trung vị giây (trục log)</text>',
                  f'<text x="{left}" y="{height - 2}" font-family="sans-serif" font-size="11">Không có trung vị: {missing}/{len(rows)} điều kiện timeout hoặc lỗi.</text>', '</svg>'])
    return "\n".join(lines) + "\n"


def execute(root, plan, manifest, cache, mode, *, provenance):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if mode == "summary":
        return summarize(root, _status(root / "run.json")["conditions"])
    if mode not in {"plan", "run", "resume"}:
        raise ValueError("mode must be plan, run, resume, or summary")
    _tsv(root / "plan.tsv", plan)
    _json(root / "run.json", {**provenance, "manifest": str(manifest), "conditions": plan})
    if mode == "plan":
        return plan

    finished = {item["id"]: item["status"] for item in plan if item["status"] == "blocked"}

    def event(state, item, **detail):
        record = dict(event=state, updated_at=datetime.now(timezone.utc).isoformat(),
                      condition=item["id"] if item else None, **detail)
        with (root / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        if item is not None:
            with (root / item["id"] / "run.log").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
        _json(root / "progress.json", {
            **record, "total": len(plan), "finished": len(finished),
            "succeeded": sum(v == "ok" for v in finished.values()),
            "blocked": sum(v == "blocked" for v in finished.values()),
            "errors": sum(v == "error" for v in finished.values()),
        })
        print(record, flush=True)

    for item in plan:
        directory = root / item["id"]
        directory.mkdir(parents=True, exist_ok=True)
        status_path = directory / "status.json"
        before = _status(status_path)
        if (mode == "resume" and item["status"] == "ready" and before.get("status") == "ok"
                and before.get("identity") == item["identity"]
                and (item["experiment"] == "exp06" or (directory / "results.json").is_file())):
            finished[item["id"]] = "ok"
            event("reused", item)
            continue
        if item["status"] == "blocked":
            _json(status_path, {"identity": item["identity"], "status": "blocked", "message": item["reason"]})
            event("blocked", item, reason=item["reason"])
            summarize(root, plan)
            continue
        _json(status_path, {"identity": item["identity"], "status": "running"})
        event("condition_started", item)
        try:
            status = run_condition(
                Path(item["config"]), manifest, directory,
                prepared=cache.prepare if item["strategy"] == "npz" else None,
                progress=lambda index, total, doc: event(
                    "document_started", item, document=doc, document_index=index, document_total=total),
            )
        except Exception as error:
            import traceback
            with (directory / "run.log").open("a", encoding="utf-8") as log:
                log.write(traceback.format_exc())
            status = {"status": "error", "message": str(error)}
        _json(status_path, {"identity": item["identity"], **status})
        finished[item["id"]] = "ok" if status["status"] == "ok" else "error"
        event("condition_finished", item, status=status["status"])
        summarize(root, plan)
    event("run_finished", None)
    return summarize(root, plan)
