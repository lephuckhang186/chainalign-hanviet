"""Render measured benchmark scores next to the paper values already transcribed in the spec."""
import argparse
import json
from pathlib import Path


EXP01_PAPER = {
    "chainalign": ((.941, .992), (.903, .998), (.881, .979)),
    "bertalign": ((.936, .989), (.899, .993), (.871, .975)),
    "sentalign": ((.932, .989), (.846, .973), (.867, .962)),
    "vecalign-labse": ((.863, .989), (.879, .996), (.863, .979)),
    "vecalign-laser": ((.904, .990), (.853, .984), (.851, .976)),
}
EXP02_PAPER = {
    "a0": (.915, .807), "a1": (.930, .874), "a2": (.940, .888), "a3": (.941, .903)
}
CORPORA = ("textberg", "mac_test", "opus_books")


def read_results(root):
    results = {}
    for path in root.glob("exp*/matrix.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            results[path.parent.name, Path(row["config"]).stem] = row
    return results


def number(value):
    return "—" if value is None else f"{value:.3f}"


def render(results):
    lines = ["# Đối chiếu kết quả ChainAlign", "",
             "Các mốc lấy từ bảng trong đặc tả. Dấu — biểu thị giá trị chưa thu được.",
             "Đầu vào OPUS hiện có chênh lệch số câu và nhóm gold so với báo cáo gốc. "
             "Xem [bảng đối chiếu dữ liệu](paper_comparison_status.md).", "",
             "| EXP | Điều kiện | Strict paper | Strict chạy | Δ strict | Lax paper | Lax chạy | Trạng thái |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]

    def row(exp, key, paper=None, paper_lax=None, result_key=None):
        observed = results.get(result_key or (exp, key), {})
        value, lax = observed.get("strict_f1"), observed.get("lax_f1")
        delta = None if value is None or paper is None else value - paper
        fields = [exp, key, number(paper), number(value), number(delta),
                  number(paper_lax), number(lax), observed.get("status", "chưa chạy")]
        lines.append("| " + " | ".join(fields) + " |")

    for system, expected in EXP01_PAPER.items():
        for corpus, scores in zip(CORPORA, expected, strict=True):
            row("exp01", f"{system}-{corpus}", *scores)
    for variant, expected in EXP02_PAPER.items():
        for corpus, score in zip(CORPORA[:2], expected, strict=True):
            row("exp02", f"{variant}-{corpus}", score)
    for corpus, score, baseline in zip(CORPORA, (.922, .897, .876),
                                       EXP01_PAPER["chainalign"], strict=True):
        row("exp03", f"dtw-{corpus}", score)
        row("exp03", f"chainalign-{corpus}", baseline[0],
            result_key=("exp01", f"chainalign-{corpus}"))
    for system in ("chainalign", "chainalign-no-length", "bertalign", "sentalign", "vecalign"):
        for position in ("quarter", "middle"):
            for ratio in range(0, 61, 10):
                score = None
                if system == "chainalign" and ratio == 60:
                    score = .929 if position == "quarter" else .920
                row("exp04", f"{system}-{position}-{ratio:02}", score)
    for name, score in (("individual", .941), ("single_reordered", .721), ("multi_reordered", .927)):
        row("exp05", name, score)

    lines.extend(["", "## Chênh lệch giữa các điều kiện", "",
                  "| So sánh | Δ strict F1 chạy |", "| --- | ---: |"])

    def difference(label, first, second):
        left = results.get(first, {}).get("strict_f1")
        right = results.get(second, {}).get("strict_f1")
        lines.append(f"| {label} | {number(None if left is None or right is None else right - left)} |")

    for corpus in CORPORA[:2]:
        for level in range(1, 4):
            difference(f"EXP-02 {corpus}, A{level} − A{level - 1}",
                       ("exp02", f"a{level - 1}-{corpus}"), ("exp02", f"a{level}-{corpus}"))
    for corpus in CORPORA:
        difference(f"EXP-03 {corpus}, ChainAlign − DTW",
                   ("exp03", f"dtw-{corpus}"), ("exp01", f"chainalign-{corpus}"))
    for position in ("quarter", "middle"):
        for system in ("chainalign", "chainalign-no-length", "bertalign", "sentalign", "vecalign"):
            difference(f"EXP-04 {system} {position}, 60% − 0%",
                       ("exp04", f"{system}-{position}-00"), ("exp04", f"{system}-{position}-60"))
    difference("EXP-05 multi-chain − single-chain",
               ("exp05", "single_reordered"), ("exp05", "multi_reordered"))

    lines.extend(["", "## EXP-06", "",
                  "Thời gian là trung vị năm lượt sau bốn lượt khởi động. "
                  "Hình 4 dùng CPU và đầu vào khác phép đo thay thế của dự án.", "",
                  "| Điều kiện | Trung vị (giây) | Số mẫu đo | Trạng thái |",
                  "| --- | ---: | ---: | --- |"])
    for system in ("chainalign", "bertalign", "sentalign", "vecalign"):
        for size in (200, 1000, 5000, 10000, 14000):
            key = f"{system}-{size}"
            observed = results.get(("exp06", key), {})
            median = observed.get("median_seconds")
            lines.append(f"| {key} | {number(median)} | {observed.get('successful_samples', '—')} | "
                         f"{observed.get('status', 'chưa chạy')} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(render(read_results(args.matrix_root)), encoding="utf-8")


if __name__ == "__main__":
    main()
