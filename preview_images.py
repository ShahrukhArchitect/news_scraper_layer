import argparse
import base64
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from playwright.sync_api import sync_playwright
import requests

load_dotenv()

RAW_FILE = Path("output/raw_articles.json")
POSTS_FILE = Path("output/classified_urdu_posts.json")
PAGES_FILE = Path("config/pages.json")
IMAGES_DIR = Path("output/generated_images")
RENDERED_DIR = Path("output/rendered_posts")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

DEFAULT_PAGES = [
    {
        "page_name": "Khabar Point",
        "template_bg": "templates/khabar_point_template.jpg",
        "template_html": "templates/post_template_khabar_point.html",
        "brand_tag": "#KhabarPoint",
        "width": 1080,
        "height": 1350,
    },
    {
        "page_name": "Awami Point",
        "template_bg": "templates/awami_point_template.jpg",
        "template_html": "templates/post_template_awami_point.html",
        "brand_tag": "#AwamiPoint",
        "logo_path": "templates/awami_point_logo.png",
        "width": 1080,
        "height": 1080,
    },
]


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "page").lower()).strip("_") or "page"


def load_pages() -> list[dict]:
    if PAGES_FILE.exists():
        try:
            data = json.loads(PAGES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception as e:
            print(f"[!] Warning reading {PAGES_FILE}: {e}")
    return DEFAULT_PAGES


def get_api_keys() -> list[str]:
    keys: list[str] = []
    raw_multi = os.getenv("GEMINI_API_KEYS", "").strip()
    for k in raw_multi.split(","):
        clean = k.strip().strip('"').strip("'")
        if clean and clean not in keys:
            keys.append(clean)
    single_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if single_key and single_key not in keys:
        keys.insert(0, single_key)
    return keys


def clean_headline_ending(text: str) -> str:
    cleaned = (text or "").strip().strip('"').strip("'").strip()
    cleaned = re.sub(r"[۔.\-–—ـ]+\s*$", "", cleaned).strip()
    return cleaned


def enforce_ratio_1_height_2_width(img_bytes: bytes, target_width: int = 1600) -> bytes:
    target_height = target_width // 2
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = im.size
    desired_ratio = 2.0
    current_ratio = w / h

    if current_ratio > desired_ratio:
        new_w = int(h * desired_ratio)
        left = (w - new_w) // 2
        im = im.crop((left, 0, left + new_w, h))
    elif current_ratio < desired_ratio:
        new_h = int(w / desired_ratio)
        top = (h - new_h) // 2
        im = im.crop((0, top, w, top + new_h))

    im = im.resize((target_width, target_height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def file_to_data_uri(file_path: Path) -> str:
    ext = file_path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def get_target_size(page_cfg: dict, bg_path: Path) -> tuple[int, int]:
    vp = page_cfg.get("viewport") or {}
    w = page_cfg.get("width") if page_cfg.get("width") is not None else vp.get("width")
    h = page_cfg.get("height") if page_cfg.get("height") is not None else vp.get("height")
    if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
        return w, h

    if bg_path.exists():
        try:
            with Image.open(bg_path) as im:
                bw, bh = im.size
                if bw > 0 and bh > 0:
                    return bw, bh
        except Exception:
            pass

    return 1080, 1350


def generate_two_line_headline(source_text: str, keys: list[str], key_index: int, dead_keys: set[int]) -> tuple[str, int]:
    if not keys:
        words = (source_text or "").split("۔")[0].split()
        return clean_headline_ending(" ".join(words[:11])), key_index

    num_keys = len(keys)
    idx = key_index % num_keys
    prompt = f"""
نیچے دی گئی خبر کے لیے ایک مختصر، زوردار اردو سرخی لکھیں جو صرف 2 لائنوں میں آسانی سے آ جائے۔

ہدایات:
- تقریباً 8 سے 12 الفاظ لکھیں۔
- آخر میں فل سٹاپ (۔ یا .) یا ڈیش (- / –) ہرگز نہ لگائیں۔
- صرف خالص اردو رسم الخط استعمال کریں۔

خبر:
{(source_text or '')[:1200]}
"""
    for _ in range(num_keys):
        if idx in dead_keys:
            idx = (idx + 1) % num_keys
            continue
        client = genai.Client(api_key=keys[idx])
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.3),
            )
            hl = clean_headline_ending(resp.text or "")
            if hl:
                return hl, idx
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                if "per day" in err.lower() or "daily" in err.lower():
                    dead_keys.add(idx)
                time.sleep(2)
        idx = (idx + 1) % num_keys

    words = (source_text or "").split("۔")[0].split()
    return clean_headline_ending(" ".join(words[:11])), idx


def prepare_photo(post: dict, art_id: str, ref_map: dict) -> Path:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    out_img = IMAGES_DIR / f"{art_id}.png"
    if out_img.exists():
        return out_img

    ref_url = post.get("reference_image") or ref_map.get(art_id)
    if ref_url:
        try:
            resp = requests.get(ref_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            out_img.write_bytes(enforce_ratio_1_height_2_width(resp.content, 1600))
            return out_img
        except Exception:
            pass

    bg = Image.new("RGB", (1600, 800), (18, 32, 58))
    buf = io.BytesIO()
    bg.save(buf, format="PNG")
    out_img.write_bytes(buf.getvalue())
    return out_img


def load_source_posts(pages: list[dict]) -> list[dict]:
    ref_map = {}
    raw_items = []
    if RAW_FILE.exists():
        try:
            raw_items = json.loads(RAW_FILE.read_text(encoding="utf-8"))
            ref_map = {item.get("id"): item for item in raw_items if item.get("id")}
        except Exception:
            raw_items = []

    posts = []
    if POSTS_FILE.exists():
        try:
            loaded = json.loads(POSTS_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                for idx, p in enumerate(loaded):
                    raw = ref_map.get(p.get("id"), {})
                    p.setdefault("page_name", raw.get("page_name") or pages[idx % len(pages)]["page_name"])
                    p.setdefault("reference_image", raw.get("reference_image"))
                    p.setdefault("title", raw.get("title", ""))
                    p.setdefault("content", raw.get("content", ""))
                posts = loaded
        except Exception:
            posts = []

    existing_ids = {p.get("id") for p in posts if p.get("id")}
    for idx, art in enumerate(raw_items):
        art_id = art.get("id") or hashlib.md5(str(idx).encode()).hexdigest()[:12]
        if art_id in existing_ids:
            continue
        page_cfg = pages[idx % len(pages)]
        posts.append({
            "id": art_id,
            "page_name": art.get("page_name") or page_cfg["page_name"],
            "title": art.get("title", ""),
            "urdu_paragraph": art.get("content", ""),
            "reference_image": art.get("reference_image"),
        })

    return posts


def resolve_page_config(page_name: str, pages: list[dict]) -> dict:
    for p in pages:
        if (p.get("page_name") or "").strip().lower() == (page_name or "").strip().lower():
            return p
    return pages[0]


def select_preview_posts(posts: list[dict], pages: list[dict], all_pages_sample: bool, limit: int | None) -> list[dict]:
    if not all_pages_sample:
        return posts[:limit] if limit else posts

    picked = []
    used_ids = set()
    for pg in pages:
        pg_name = (pg.get("page_name") or "").strip().lower()
        match = next(
            (p for p in posts if (p.get("page_name") or "").strip().lower() == pg_name and p.get("id") not in used_ids),
            None,
        )
        if match:
            picked.append(match)
            used_ids.add(match.get("id"))
        elif posts:
            base = dict(posts[0])
            base["id"] = f"{base.get('id', 'sample')}_{slugify(pg.get('page_name', 'page'))}"
            base["page_name"] = pg.get("page_name")
            base.pop("headline_ur", None)
            picked.append(base)

    return picked[:limit] if limit else picked


def render_with_template(
    page,
    html_str: str,
    bg_uri: str,
    news_uri: str,
    headline: str,
    width: int,
    height: int,
    logo_uri: str = "",
) -> bytes:
    rendered_html = (
        html_str.replace("{{TEMPLATE_BG}}", bg_uri)
        .replace("{{NEWS_IMAGE}}", news_uri)
        .replace("{{LOGO_IMAGE}}", logo_uri)
        .replace("{{HEADLINE_UR}}", headline)
        .replace("{{WIDTH}}", str(width))
        .replace("{{HEIGHT}}", str(height))
        .replace("{{FONT_SIZE}}", "84")
    )
    page.set_content(rendered_html, wait_until="networkidle")
    return page.screenshot(type="png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-pages", action="store_true", help="Render at least one preview per configured page")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of rendered previews")
    args = parser.parse_args()

    pages = load_pages()
    all_posts = load_source_posts(pages)
    if not all_posts:
        print("[!] Koi posts nahi mile (na classified_urdu_posts.json na raw_articles.json).")
        return

    posts = select_preview_posts(all_posts, pages, all_pages_sample=args.all_pages, limit=args.limit)

    ref_map = {}
    if RAW_FILE.exists():
        try:
            raw_items = json.loads(RAW_FILE.read_text(encoding="utf-8"))
            ref_map = {item.get("id"): item.get("reference_image") for item in raw_items}
        except Exception:
            ref_map = {}

    keys = get_api_keys()
    key_idx = 0
    dead_keys: set[int] = set()

    RENDERED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[i] Rendering preview images for {len(posts)} post(s) into {RENDERED_DIR}...\n")

    with sync_playwright() as p:
        browser = p.chromium.launch()

        for idx, post in enumerate(posts, start=1):
            art_id = post.get("id") or f"post_{idx}"
            page_cfg = resolve_page_config(post.get("page_name", ""), pages)
            p_name = page_cfg.get("page_name", "Page")

            bg_path = Path(page_cfg.get("template_bg", "templates/khabar_point_template.jpg"))
            html_path = Path(page_cfg.get("template_html", "templates/post_template_khabar_point.html"))
            target_w, target_h = get_target_size(page_cfg, bg_path)

            if not bg_path.exists() or not html_path.exists():
                print(f"  [{idx}/{len(posts)}] Skip {art_id}: missing {bg_path} or {html_path}")
                continue

            headline = clean_headline_ending(post.get("headline_ur") or "")
            if not headline:
                src_text = post.get("urdu_paragraph") or post.get("title") or ""
                headline, key_idx = generate_two_line_headline(src_text, keys, key_idx, dead_keys)
                post["headline_ur"] = headline

            logo_uri = ""
            logo_raw = page_cfg.get("logo_path")
            if logo_raw:
                logo_path = Path(logo_raw)
                if logo_path.exists():
                    logo_uri = file_to_data_uri(logo_path)
                else:
                    print(f"  [!] Logo not found at: {logo_path}")

            photo_path = prepare_photo(post, art_id, ref_map)
            bg_uri = file_to_data_uri(bg_path)
            news_uri = file_to_data_uri(photo_path)
            html_str = html_path.read_text(encoding="utf-8")

            ctx_page = browser.new_page(viewport={"width": target_w, "height": target_h}, device_scale_factor=1)
            png_bytes = render_with_template(
                ctx_page, html_str, bg_uri, news_uri, headline, target_w, target_h, logo_uri=logo_uri
            )
            ctx_page.close()

            out_file = RENDERED_DIR / f"{slugify(p_name)}_{art_id}.png"
            out_file.write_bytes(png_bytes)
            print(f"  [{idx}/{len(posts)}] [{p_name}] -> {out_file.name} ({target_w}x{target_h})")

        browser.close()

    print(f"\nDone. Preview images saved in: {RENDERED_DIR.resolve()}")


if __name__ == "__main__":
    main()