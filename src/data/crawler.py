import argparse
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

BASE_INDEX_URL = (
    "https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext?uiLang=vn"
)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ChainAlign-HanViet-NLP/1.0)"
}
LMPOPUP_RE = re.compile(r"LMPopUp\(\s*'([^']+)'\s*,\s*(true\vert{}false)\s*\)")
GOTO_PAGE_RE = re.compile(r"GotoPage\((\d+)\)")
PAGE_LABEL_RE = re.compile(r"Trang:\s*<font[^>]*>([^<]+)</font>", flags=re.I)
DECLARED_PAGES_RE = re.compile(r"\[\s*(\d+)\s*trang\s*\]", flags=re.I)
FOLIO_COORD_RE = re.compile(r"^\[\s*([^*\]]+?)\s*\*\s*(\d+)\s*\*\s*(\d+)\s*\]$")
TERM_BEFORE_CONT_RE = re.compile(r'(?:[?!。！？]|[.?!。！？]["”’)\]]+)\s*$')
TERMINAL_PUNCT_RE = re.compile(r'[.!?…:]["”’)\]]*$')
C1_CTRL_RE = re.compile(r"[\x80-\x9f]+")


def slugify_vn(text: str) -> str:
    """Chuyển tên thư mục tiếng Việt có dấu thành tên thư mục ASCII an toàn."""
    text = unicodedata.normalize("NFD", text.strip())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D").lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unknown"


def parse_menu_tree(index_html: str, base_url: str = BASE_INDEX_URL) -> List[Dict[str, object]]:
    """
    Dựng toàn bộ cây thư mục nhiều cấp từ PHP Layers Menu của Nom Foundation.
    """
    soup = BeautifulSoup(index_html, "html.parser")

    # 1. Đọc toàn bộ các layer submenu (<div id="L..." class="submenu">)
    layer_children: Dict[str, List[Dict[str, str]]] = {}
    child_layer_ids = set()

    for layer_div in soup.find_all("div", id=re.compile(r"^L\d+$")):
        layer_id = layer_div["id"]
        items: List[Dict[str, str]] = []
        for item_div in layer_div.find_all("div", class_="item"):
            a = item_div.find("a", href=True)
            if not a:
                continue
            label = " ".join(a.get_text(" ", strip=True).split())
            href = a["href"].strip()

            if href == "#":
                m_folder = re.search(
                    r"LMPopUp\(\s*['\"](L\d+)['\"]\s*,\s*false\s*\)",
                    a.get("onmouseover", ""),
                    flags=re.I,
                )
                m_ref = re.match(r"^ref(L\d+)$", item_div.get("id", ""))
                target_layer = (
                    m_folder.group(1) if m_folder
                    else (m_ref.group(1) if m_ref else None)
                )
                if target_layer:
                    child_layer_ids.add(target_layer)
                    items.append({
                        "type": "folder",
                        "label": label,
                        "target_layer": target_layer,
                    })
            elif "Fulltext/" in href:
                full_url = urljoin(base_url, href)
                slug = href.split("Fulltext/")[-1].split("?")[0].strip("/")
                items.append({
                    "type": "leaf",
                    "label": label,
                    "slug": slug,
                    "url": full_url,
                })
        if items:
            layer_children[layer_id] = items

    # 2. Lấy nhãn của các mục gốc cấp 1 trực tiếp từ thanh menu ngang (div.horbaritem)
    horbar_labels: Dict[str, str] = {}
    for div in soup.find_all("div", class_="horbaritem"):
        a = div.find("a")
        if not a:
            continue
        label = " ".join(a.get_text(" ", strip=True).split())
        m = LMPOPUP_RE.search(a.get("onmouseover", ""))
        lid = m.group(1) if m else None
        if not lid:
            m_id = re.search(r"(L\d+)$", div.get("id", ""))
            lid = m_id.group(1) if m_id else None
        if lid and label:
            horbar_labels[lid] = label

    # Layer gốc là mọi layer không nằm làm thư mục con của layer nào khác
    root_layer_ids = [lid for lid in layer_children if lid not in child_layer_ids]

    # 3. DFS trải phẳng cây thư mục thành danh sách trang lá kèm hierarchy đầy đủ
    leaves: List[Dict[str, object]] = []
    visited_layers = set()

    def dfs(layer_id: str, path_labels: List[str]) -> None:
        if layer_id in visited_layers:
            return
        visited_layers.add(layer_id)
        for node in layer_children.get(layer_id, []):
            if node["type"] == "folder":
                dfs(node["target_layer"], path_labels + [node["label"]])
            elif node["type"] == "leaf":
                leaves.append({
                    "slug": node["slug"],
                    "title": node["label"],
                    "url": node["url"],
                    "hierarchy": path_labels,
                    "folder_parts": [slugify_vn(p) for p in path_labels],
                })

    for root_id in root_layer_ids:
        root_label = horbar_labels.get(root_id, root_id)
        dfs(root_id, [root_label])

    return leaves


def parse_detail_page(html: str) -> Dict[str, object]:
    """
    Bóc tách DOM một tờ mộc bản (1 trang curPg) của DVSKTT:
    - page_title, page_label (VD: '1a'), max_goto_page
    - segments: danh sách (lzh_raw, folio_ref, phien_am_raw)
    - dich_nghia_paragraphs: giữ nguyên thẻ inline như [Chú giải], chỉ ngắt dòng tại <br>
    """
    soup = BeautifulSoup(html, "html.parser")

    page_title = ""
    title_p = soup.find("p", class_="title_hd", align=re.compile(r"center", re.I))
    if title_p:
        page_title = title_p.get_text(" ", strip=True)

    m_declared = DECLARED_PAGES_RE.search(page_title)
    declared_pages = int(m_declared.group(1)) if m_declared else None

    m_lbl = PAGE_LABEL_RE.search(html)
    page_label = m_lbl.group(1).strip() if m_lbl else ""
    goto_indices = [int(x) for x in GOTO_PAGE_RE.findall(html)]
    max_goto_page = max(goto_indices) if goto_indices else 0

    # 1. Trích xuất khối "Tách câu và Phiên âm"
    aligned_han_phienam: List[Dict[str, str]] = []
    han_td = None
    for span in soup.find_all("span", class_="hnTextSpaced"):
        han_td = span.find_parent("td")
        if han_td:
            break

    if han_td:
        current_han: Optional[str] = None
        current_folio: str = ""
        phien_am_buf: List[str] = []

        def flush_segment() -> None:
            nonlocal current_han, current_folio, phien_am_buf
            if current_han is not None:
                aligned_han_phienam.append({
                    "lzh_raw": current_han,
                    "folio_ref": current_folio,
                    "phien_am_raw": " ".join(phien_am_buf).strip(),
                })
            current_han = None
            current_folio = ""
            phien_am_buf = []

        for child in han_td.children:
            if isinstance(child, Tag):
                if child.name == "span" and "hnTextSpaced" in (child.get("class") or []):
                    flush_segment()
                    current_han = child.get_text(strip=True)
                elif child.name == "a" and current_han is not None:
                    link_txt = child.get_text(strip=True)
                    if re.match(r"^\[\d+[ab]\*\d+\*\d+\]$", link_txt):
                        current_folio = link_txt
            elif isinstance(child, NavigableString) and current_han is not None:
                txt = str(child).strip()
                if txt:
                    phien_am_buf.append(txt)
        flush_segment()

    # 2. Trích xuất khối "Dịch Quốc Ngữ" (không bẻ dòng tại thẻ inline như <a>[Chú giải]</a>)
    dich_nghia_paragraphs: List[str] = []
    for u_tag in soup.find_all("u"):
        if "Dịch Quốc Ngữ" in u_tag.get_text():
            dn_td = u_tag.find_parent("td")
            if dn_td:
                for hd in dn_td.find_all("p", class_="title_hd"):
                    hd.decompose()
                for nav_a in dn_td.find_all("a", href=re.compile(r"GotoPage", re.I)):
                    nav_a.decompose()
                for br in dn_td.find_all("br"):
                    br.replace_with("\n")
                for line in dn_td.get_text("").splitlines():
                    cleaned_line = line.strip()
                    if cleaned_line:
                        dich_nghia_paragraphs.append(cleaned_line)
            break

    return {
        "page_title": page_title,
        "declared_pages": declared_pages,
        "page_label": page_label,
        "max_goto_page": max_goto_page,
        "segments": aligned_han_phienam,
        "dich_nghia_paragraphs": dich_nghia_paragraphs,
    }


def _should_merge_cross_page_segment(prev: Dict[str, str], nxt: Dict[str, str]) -> bool:
    """
    Kiểm tra điều kiện nối an toàn đoạn cuối trang trước với đoạn đầu trang sau:
    - Chấp nhận nối khi Hán/phiên âm kết thúc bằng '...'/'…' hoặc phiên âm kết thúc bằng '..'.
    - Chặn nối nếu ngay trước ký hiệu nối đã có dấu kết thúc câu thật ([?!。！？] hoặc [.?!。！？] trước ngoặc đóng).
    - Riêng với dấu 2 chấm '..', yêu cầu tọa độ đầu trang sau ở cột 1 dòng 1 (*1*1) khi có folio_ref hợp lệ
      để tránh nối qua đoạn bị khuyết hoặc mục sự kiện mới (VD: [18b*5*5], [6b*1*2]).
    """
    prev_lzh_raw = prev["lzh_raw"].rstrip()
    prev_pa_raw = prev["phien_am_raw"].rstrip()

    is_ellipsis = prev_pa_raw.endswith(("...", "…")) or prev_lzh_raw.endswith(("...", "…"))
    is_two_dot = (not is_ellipsis) and prev_pa_raw.endswith("..")
    if not (is_ellipsis or is_two_dot):
        return False

    pa_base = re.sub(r"(\.\.\.|…|\.\.)+\s*$", "", prev_pa_raw).rstrip()
    lzh_base = re.sub(r"(\.\.\.|…)+\s*$", "", prev_lzh_raw).rstrip()
    if TERM_BEFORE_CONT_RE.search(pa_base) or TERM_BEFORE_CONT_RE.search(lzh_base):
        return False

    if is_two_dot:
        nxt_folio = nxt.get("folio_ref", "").strip()
        mf = FOLIO_COORD_RE.match(nxt_folio)
        if mf and (int(mf.group(2)) != 1 or int(mf.group(3)) != 1):
            return False

    return True


def normalize_intra_page_folio_order(
    segments: List[Dict[str, str]],
) -> Tuple[List[Dict[str, str]], bool]:
    """
    Sắp xếp lại các đoạn Hán văn bị đảo cột trong cùng một tờ mộc bản trên HTML nguồn
    (VD: cột 7 bị đẩy lên đầu trang trước cột 1 ở bài 64, hoặc cột 1 dòng 1 bị đẩy xuống
    cuối trang ở bài 86).

    Điều kiện kích hoạt bảo thủ (tránh đụng các trường hợp gõ nhầm dòng hoặc nhiều tờ trên 1 trang):
    - Trang có >= 2 đoạn và mọi đoạn đều có folio_ref hợp lệ theo FOLIO_COORD_RE.
    - Mọi đoạn trên trang dùng chung một nhãn tờ (không phân biệt hoa/thường).
    - Tồn tại ít nhất một cặp kề nhau bị đảo cột nghiêm ngặt (col[i] > col[i+1]).
    """
    if len(segments) < 2:
        return list(segments), False

    parsed: List[Tuple[int, int, int, Dict[str, str]]] = []
    folio_labels = set()
    for idx, seg in enumerate(segments):
        m = FOLIO_COORD_RE.match((seg.get("folio_ref") or "").strip())
        if not m:
            return list(segments), False
        folio_labels.add(m.group(1).strip().lower())
        parsed.append((int(m.group(2)), int(m.group(3)), idx, seg))

    if len(folio_labels) != 1:
        return list(segments), False

    has_col_inversion = any(
        parsed[i][0] > parsed[i + 1][0] for i in range(len(parsed) - 1)
    )
    if not has_col_inversion:
        return list(segments), False

    ordered = [item[3] for item in sorted(parsed, key=lambda x: (x[0], x[1], x[2]))]
    return ordered, True


def rebuild_raw_json_from_pages(json_path: Path) -> Tuple[Dict[str, object], int, bool]:
    """
    Tái dựng trường `segments` và `dich_nghia_paragraphs` của tệp JSON thô từ các tệp HTML
    đã lưu trong `pages[*].raw_html_path` (áp dụng chuẩn hóa thứ tự cột theo folio_ref
    và nối câu vắt trang). Chỉ ghi đè tệp khi nội dung thực sự thay đổi.

    Trả về: (payload, số trang đã sắp xếp lại cột, có ghi đè tệp hay không).
    """
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    pages_meta = payload.get("pages") or []
    if not pages_meta:
        return payload, 0, False

    parsed_pages: List[Dict[str, object]] = []
    reordered_pages = 0
    for pinfo in pages_meta:
        html_path = Path(pinfo.get("raw_html_path", ""))
        if not html_path.exists():
            raise FileNotFoundError(f"Thiếu tệp HTML gốc để tái dựng: {html_path}")
        parsed = parse_detail_page(html_path.read_text(encoding="utf-8", errors="replace"))
        _, was_reordered = normalize_intra_page_folio_order(parsed["segments"])  # type: ignore[arg-type]
        if was_reordered:
            reordered_pages += 1
        parsed_pages.append(parsed)

    merged_segs, merged_dn = merge_parsed_pages(parsed_pages)
    changed = (
        merged_segs != payload.get("segments")
        or merged_dn != payload.get("dich_nghia_paragraphs")
    )
    if changed:
        payload["segments"] = merged_segs
        payload["dich_nghia_paragraphs"] = merged_dn
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return payload, reordered_pages, changed


def merge_parsed_pages(
    pages: List[Dict[str, object]],
) -> Tuple[List[Dict[str, str]], List[str]]:
    """
    Ghép nội dung nhiều tờ mộc bản của cùng 1 bài thành văn bản liền mạch,
    tự động chuẩn hóa thứ tự cột bị đảo trong từng tờ theo folio_ref rồi nối
    các câu bị cắt ngang ở cuối tờ trước và tiếp nối ở đầu tờ sau.
    """
    merged_segments: List[Dict[str, str]] = []
    merged_dich_nghia: List[str] = []

    for page in pages:
        page_segs: List[Dict[str, str]] = [
            dict(seg) for seg in page.get("segments", [])  # type: ignore[union-attr]
        ]
        page_segs, _ = normalize_intra_page_folio_order(page_segs)
        page_dn: List[str] = list(page.get("dich_nghia_paragraphs", []))  # type: ignore[arg-type]

        # Nối Hán văn & Phiên âm nếu cuối trang trước bị cắt ngang và vượt qua các guard an toàn
        if merged_segments and page_segs and _should_merge_cross_page_segment(merged_segments[-1], page_segs[0]):
            prev = merged_segments[-1]
            nxt = page_segs[0]
            prev_lzh_raw = prev["lzh_raw"].rstrip()
            prev_pa_raw = prev["phien_am_raw"].rstrip()
            prev_lzh_clean = re.sub(r"(\.\.\.|…)+\s*$", "", prev_lzh_raw)
            prev["lzh_raw"] = prev_lzh_clean + nxt["lzh_raw"]
            prev_pa_clean = re.sub(r"(\.\.\.|…|\.\.)+\s*$", "", prev_pa_raw).strip()
            nxt_pa_clean = re.sub(r"^\s*(\.\.\.|…|\.\.)+", "", nxt["phien_am_raw"]).strip()
            prev["phien_am_raw"] = f"{prev_pa_clean} {nxt_pa_clean}".strip()
            if nxt["folio_ref"]:
                prev["folio_ref"] = (
                    f"{prev['folio_ref']}+{nxt['folio_ref']}"
                    if prev["folio_ref"]
                    else nxt["folio_ref"]
                )
            merged_segments.extend(page_segs[1:])
        else:
            merged_segments.extend(page_segs)

        # Nối Dịch Quốc Ngữ nếu đoạn cuối trang trước chưa có dấu kết thúc câu
        if merged_dich_nghia and page_dn:
            tail_visible = C1_CTRL_RE.sub("", merged_dich_nghia[-1]).strip()
            if tail_visible and not TERMINAL_PUNCT_RE.search(tail_visible):
                merged_dich_nghia[-1] = (
                    merged_dich_nghia[-1].rstrip() + " " + page_dn[0].lstrip()
                )
                merged_dich_nghia.extend(page_dn[1:])
            else:
                merged_dich_nghia.extend(page_dn)
        else:
            merged_dich_nghia.extend(page_dn)

    return merged_segments, merged_dich_nghia


def crawl_chapter_all_pages(
    session: requests.Session,
    url: str,
    pages_dir: Path,
    page_delay: float = 0.5,
    max_pages_cap: int = 300,
) -> Tuple[List[Dict[str, object]], List[Dict[str, str]]]:
    """Tải toàn bộ các tờ mộc bản (curPg=0..max_pg) của một bài."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    parsed_pages: List[Dict[str, object]] = []
    page_provenance: List[Dict[str, str]] = []
    seen_hashes = set()

    pg = 0
    max_pg = 0
    declared_pages: Optional[int] = None
    while pg <= max_pg and pg < max_pages_cap:
        if pg > 0 and page_delay > 0:
            time.sleep(page_delay)

        if pg == 0:
            resp = session.get(url, headers=HEADERS, timeout=30)
        else:
            resp = session.post(url, data={"curPg": str(pg)}, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        resp.encoding = "utf-8"

        html_bytes = resp.text.encode("utf-8")
        html_sha = hashlib.sha256(html_bytes).hexdigest()
        if html_sha in seen_hashes:
            break

        parsed = parse_detail_page(resp.text)
        page_label = str(parsed["page_label"])
        if declared_pages is None and parsed.get("declared_pages"):
            declared_pages = int(parsed["declared_pages"])  # type: ignore[arg-type]

        # Không dừng sớm khi page_label lặp lại trên web (VD: 14-Ky-nha-ngo curPg=13 lặp '26a')
        # miễn nội dung/hash trang vẫn khác; chống lặp vô hạn bằng seen_hashes + max_pages_cap.
        seen_hashes.add(html_sha)

        html_path = pages_dir / f"page_{pg:03d}.html"
        html_path.write_text(resp.text, encoding="utf-8")

        parsed_pages.append(parsed)
        page_provenance.append({
            "curPg": str(pg),
            "page_label": page_label,
            "raw_html_path": str(html_path),
            "raw_html_sha256": html_sha,
        })

        max_pg = max(max_pg, int(parsed["max_goto_page"]))  # type: ignore[arg-type]
        if declared_pages is not None:
            max_pg = max(max_pg, declared_pages - 1)
        pg += 1

    if declared_pages is not None and len(parsed_pages) != declared_pages:
        print(
            f"[WARN] {url}: crawled {len(parsed_pages)} pages, "
            f"nhưng page_title khai báo {declared_pages} trang."
        )

    return parsed_pages, page_provenance


def crawl_dvsktt(
    raw_root: Path,
    filter_prefix: Optional[str] = None,
    slug: Optional[str] = None,
    limit: Optional[int] = None,
    delay: float = 1.0,
    page_delay: float = 0.5,
) -> List[Dict[str, object]]:
    """
    Cào dữ liệu DVSKTT đủ tất cả các tờ mộc bản theo đúng cây thư mục phân cấp:
    data/raw/dvsktt/<cap_1>/<cap_2>/<slug>_pages/page_XXX.html & <slug>.json
    """
    session = requests.Session()
    idx_resp = session.get(BASE_INDEX_URL, headers=HEADERS, timeout=30)
    idx_resp.raise_for_status()
    idx_resp.encoding = "utf-8"

    leaves = parse_menu_tree(idx_resp.text, BASE_INDEX_URL)

    if slug:
        leaves = [item for item in leaves if item["slug"] == slug]
    elif filter_prefix:
        leaves = [
            item for item in leaves
            if any(filter_prefix.lower() in h.lower() for h in item["hierarchy"])
        ]

    if limit is not None:
        leaves = leaves[:limit]

    manifest_entries: List[Dict[str, object]] = []
    for i, leaf in enumerate(leaves):
        if i > 0:
            time.sleep(delay)

        url = str(leaf["url"])
        folder_parts: List[str] = leaf["folder_parts"]  # type: ignore[assignment]
        target_dir = raw_root.joinpath(*folder_parts)
        target_dir.mkdir(parents=True, exist_ok=True)

        safe_slug = str(leaf["slug"]).replace("-", "_").lower()
        pages_dir = target_dir / f"{safe_slug}_pages"
        json_path = target_dir / f"{safe_slug}.json"

        parsed_pages, page_prov = crawl_chapter_all_pages(
            session=session,
            url=url,
            pages_dir=pages_dir,
            page_delay=page_delay,
        )
        merged_segments, merged_dich_nghia = merge_parsed_pages(parsed_pages)
        section_str = " / ".join(leaf["hierarchy"])  # type: ignore[arg-type]

        doc_payload = {
            "doc_id": f"dvsktt_{safe_slug}",
            "slug": leaf["slug"],
            "title": leaf["title"],
            "page_title": parsed_pages[0]["page_title"] if parsed_pages else "",
            "hierarchy": leaf["hierarchy"],
            "section": section_str,
            "source_url": url,
            "total_pages_crawled": len(parsed_pages),
            "pages": page_prov,
            "segments": merged_segments,
            "dich_nghia_paragraphs": merged_dich_nghia,
        }
        json_path.write_text(json.dumps(doc_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        json_sha = hashlib.sha256(json_path.read_bytes()).hexdigest()

        entry = {
            "doc_id": doc_payload["doc_id"],
            "section": section_str,
            "source_url": url,
            "total_pages_crawled": len(parsed_pages),
            "parsed_json_path": str(json_path),
            "parsed_json_sha256": json_sha,
            "lzh_segment_count": len(merged_segments),
            "dich_nghia_paragraph_count": len(merged_dich_nghia),
        }
        manifest_entries.append(entry)
        print(
            f"[OK] {section_str} / {leaf['slug']} ({len(parsed_pages)} trang) -> "
            f"{entry['lzh_segment_count']} câu Hán, {entry['dich_nghia_paragraph_count']} đoạn Dịch"
        )

    return manifest_entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl DVSKTT (all pages) with nested folder hierarchy")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/dvsktt"))
    parser.add_argument("--filter", type=str, default=None, help="Lọc theo tên bộ/kỷ, VD: 'Kỷ nhà Lý'")
    parser.add_argument("--slug", type=str, default=None, help="Tải 1 bài cụ thể, VD: 100-Tuc-bien-tu")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số bài tải")
    parser.add_argument("--delay", type=float, default=1.0, help="Độ trễ giữa các bài (giây)")
    parser.add_argument("--page-delay", type=float, default=0.5, help="Độ trễ giữa các trang trong 1 bài (giây)")
    args = parser.parse_args()

    entries = crawl_dvsktt(
        raw_root=args.raw_root,
        filter_prefix=args.filter,
        slug=args.slug,
        limit=args.limit,
        delay=args.delay,
        page_delay=args.page_delay,
    )
    print(json.dumps(entries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()