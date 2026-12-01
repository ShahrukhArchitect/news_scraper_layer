import base64
import csv
import hashlib
import importlib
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

from sync_to_supabase import sync_posts

load_dotenv()

RAW_FILE = Path("output/raw_articles.json")
RULES_FILE = Path("config/filter_rules.json")
POSTS_JSON = Path("output/classified_urdu_posts.json")
IMAGES_DIR = Path("output/generated_images")
RENDERED_DIR = Path("output/rendered_posts")
SHEET_CSV = Path("output/posts_sheet.csv")
TEMPLATE_BG = Path("templates/base_template.jpg")
TEMPLATE_HTML = Path("templates/post_template.html")

DEFAULT_CATEGORIES = ["Politics", "Business", "Sports", "Crime", "Tech", "Other"]
FIXED_BRAND_TAG = "#KhabarPoint"
DISCLAIMER_LINE = (
    "Disclaimer: This post is only published for educational and informational purposes. "
    "All rights and credits belong to the respective original news sources."
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


def get_api_keys() -> list[str]:
    raw_multi = os.getenv("GEMINI_API_KEYS", "").strip()
    keys: list[str] = []
    for k in raw_multi.split(","):
        clean = k.strip().strip('"').strip("'")
        if clean and clean not in keys:
            keys.append(clean)

    single_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if single_key and single_key not in keys:
        keys.insert(0, single_key)

    if not keys:
        raise RuntimeError(".env ya environment mein GEMINI_API_KEYS ya GEMINI_API_KEY missing hai.")
    return keys


def format_full_fb_caption(paragraph: str, hashtags: str) -> str:
    clean_para = (paragraph or "").strip()
    clean_tags = ensure_brand_hashtag(hashtags)
    parts = [p for p in (clean_para, DISCLAIMER_LINE, clean_tags) if p]
    return "\n\n".join(parts)


def ensure_brand_hashtag(hashtags: str) -> str:
    tags = [t.strip() for t in (hashtags or "").split() if t.strip()]
    if not any(t.lower() == FIXED_BRAND_TAG.lower() for t in tags):
        tags.append(FIXED_BRAND_TAG)
    return " ".join(tags)


def clean_headline_ending(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'").strip()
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


def run_scraper_step() -> list[dict]:
    if Path("scraper.py").exists():
        try:
            mod = importlib.import_module("scraper")
            for fn_name in ("run_scraper", "scrape_articles", "main"):
                fn = getattr(mod, fn_name, None)
                if callable(fn):
                    print(f"[1/5] Running scraper.{fn_name}()...")
                    res = fn()
                    if isinstance(res, list) and res:
                        return res
                    break
        except Exception as e:
            print(f"  [!] Scraper module note: {e}")

    if RAW_FILE.exists():
        data = json.loads(RAW_FILE.read_text(encoding="utf-8"))
        print(f"[1/5] Loaded {len(data)} articles from {RAW_FILE}")
        return data

    print("[!] Koi raw articles nahi mile.")
    return []


def load_categories() -> list[str]:
    if RULES_FILE.exists():
        try:
            rules = json.loads(RULES_FILE.read_text(encoding="utf-8"))
            cats = [c for c in (rules.get("allowed_categories") or []) if c in DEFAULT_CATEGORIES]
            if "Other" not in cats:
                cats.append("Other")
            if cats:
                return cats
        except Exception:
            pass
    return DEFAULT_CATEGORIES


def fallback_hashtags(category: str) -> str:
    mapping = {
        "Politics": "#pakistanPolitics #politicalNews #breakingNews",
        "Business": "#pakistanEconomy #businessNews #marketUpdate",
        "Sports": "#sportsNews #pakistanSports #matchUpdate",
        "Crime": "#crimeControl #policeArrest #lawAndOrder",
        "Tech": "#techNews #digitalPakistan #scienceTech",
        "Other": "#pakistanNews #breakingNews #latestUpdates",
    }
    return ensure_brand_hashtag(mapping.get(category, "#pakistanNews #breakingNews #latestUpdates"))


def parse_ai_output(raw_text: str, categories: list[str], default_cat: str) -> tuple[str, str, str, str]:
    category = default_cat
    cat_m = re.search(r"CATEGORY:\s*([^\n\r]+)", raw_text, flags=re.IGNORECASE)
    if cat_m:
        found = cat_m.group(1).strip().strip("[]'\"")
        for c in categories:
            if c.lower() == found.lower():
                category = c
                break

    ver_m = re.search(r"VERIFIED:\s*([^\n\r]+)", raw_text, flags=re.IGNORECASE)
    verified = (ver_m.group(1).strip() if ver_m else "Verified").strip()

    tags_m = re.search(r"HASHTAGS:\s*([^\n\r]+)", raw_text, flags=re.IGNORECASE)
    hashtags_raw = tags_m.group(1).strip() if tags_m else ""
    tags = [t.strip() for t in re.split(r"[\s,]+", hashtags_raw) if t.strip()]
    normalized_tags = []
    for t in tags:
        t_clean = re.sub(r"[^\w\u0600-\u06FF#]", "", t)
        if not t_clean:
            continue
        if not t_clean.startswith("#"):
            t_clean = "#" + t_clean
        if t_clean.lower() == FIXED_BRAND_TAG.lower():
            continue
        if t_clean not in normalized_tags:
            normalized_tags.append(t_clean)
        if len(normalized_tags) == 3:
            break

    if len(normalized_tags) < 3:
        for ft in fallback_hashtags(category).split():
            if ft.lower() != FIXED_BRAND_TAG.lower() and ft not in normalized_tags:
                normalized_tags.append(ft)
            if len(normalized_tags) == 3:
                break

    hashtags = ensure_brand_hashtag(" ".join(normalized_tags[:3]))

    para_m = re.search(r"PARAGRAPH:\s*(.+?)(?=\nHASHTAGS:|\Z)", raw_text, flags=re.IGNORECASE | re.DOTALL)
    if para_m:
        paragraph = para_m.group(1).strip()
    else:
        paragraph = re.sub(r"(?im)^(CATEGORY|VERIFIED|HASHTAGS):.*$", "", raw_text).strip()

    return category, verified, paragraph, hashtags


def process_article_with_ai(
    article: dict,
    categories: list[str],
    keys: list[str],
    key_index: int,
    dead_keys: set[int],
) -> tuple[dict, int]:
    cats_text = ", ".join(categories)
    prompt = f"""
نیچے دی گئی خبر کی جانچ کریں، اس کی کیٹیگری بتائیں، خالص اردو میں صرف ایک جامع پیراگراف لکھیں، اور خبر کے مطابق 3 ہیش ٹیگز دیں۔

کیٹیگریز: [{cats_text}]

لازمی فارمیٹ:
CATEGORY: <صرف ایک کیٹیگری>
VERIFIED: <Verified یا Unverified>
PARAGRAPH: <صرف ایک رواں صحافتی اردو پیراگراف، 70 سے 105 الفاظ، رومن اردو یا ہندی نہیں>
HASHTAGS: <3 relevant English camelCase hashtags only, e.g. #pakistanNews #rescue1122 #policeArrest>

عنوان: {article.get('title', '')}
ذریعہ: {article.get('source', '')}
مواد:
{article.get('content', '')[:3000]}
"""
    num_keys = len(keys)
    idx = key_index % num_keys

    for _ in range(num_keys):
        if idx in dead_keys:
            idx = (idx + 1) % num_keys
            continue

        client = genai.Client(api_key=keys[idx])
        rate_limit_hits = 0
        busy_hits = 0

        while rate_limit_hits < 2 and busy_hits < 2:
            try:
                resp = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.3),
                )
                text = (resp.text or "").strip()
                if not text:
                    raise RuntimeError("Empty Gemini response")

                cat, ver, para, tags = parse_ai_output(text, categories, "Other")
                return {
                    "category": cat,
                    "verification_status": ver,
                    "urdu_paragraph": para,
                    "hashtags": tags,
                }, idx

            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    if "per day" in err.lower() or "daily" in err.lower():
                        print(f"  [x] Key #{idx + 1} daily quota exhausted.")
                        dead_keys.add(idx)
                        break
                    rate_limit_hits += 1
                    print(f"  [⏳] Key #{idx + 1} rate limit (429) hit #{rate_limit_hits}/2")
                    if rate_limit_hits < 2:
                        time.sleep(5)
                elif "503" in err or "UNAVAILABLE" in err:
                    busy_hits += 1
                    print(f"  [⏳] Key #{idx + 1} busy (503) hit #{busy_hits}/2. Waiting 5s...")
                    if busy_hits < 2:
                        time.sleep(5)
                else:
                    print(f"  [!] Error on Key #{idx + 1}: {e}")
                    break

        idx = (idx + 1) % num_keys
        print(f"  [↻] Rotating to Key #{idx + 1}...")

    fallback_para = (article.get("content") or article.get("title") or "").strip()[:500]
    return {
        "category": "Other",
        "verification_status": "Pending",
        "urdu_paragraph": fallback_para,
        "hashtags": fallback_hashtags("Other"),
    }, idx


def generate_two_line_headline(
    urdu_paragraph: str,
    keys: list[str],
    key_index: int,
    dead_keys: set[int],
) -> tuple[str, int]:
    num_keys = len(keys)
    idx = key_index % num_keys
    prompt = f"""
نیچے دی گئی خبر کے لیے ایک مختصر، زوردار اردو سرخی لکھیں جو صرف 2 لائنوں میں آسانی سے آ جائے۔

ہدایات:
- تقریباً 9 سے 13 الفاظ لکھیں۔
- آخر میں فل سٹاپ (۔ یا .) یا ڈیش (- / –) ہرگز نہ لگائیں۔
- صرف خالص اردو رسم الخط استعمال کریں۔

خبر:
{urdu_paragraph}
"""
    for _ in range(num_keys):
        if idx in dead_keys:
            idx = (idx + 1) % num_keys
            continue
        client = genai.Client(api_key=keys[idx])
        retries = 0
        while retries < 2:
            try:
                resp = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.3),
                )
                hl = clean_headline_ending(resp.text or "")
                if hl:
                    return hl, idx
                break
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    if "per day" in err.lower() or "daily" in err.lower():
                        dead_keys.add(idx)
                        break
                    retries += 1
                    time.sleep(4)
                elif "503" in err or "UNAVAILABLE" in err:
                    retries += 1
                    time.sleep(4)
                else:
                    break
        idx = (idx + 1) % num_keys

    words = urdu_paragraph.split("۔")[0].split()
    return clean_headline_ending(" ".join(words[:12])), idx


def prepare_1_to_2_image(post: dict, art_id: str) -> Path | None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    out_img = IMAGES_DIR / f"{art_id}.png"
    if out_img.exists():
        return out_img

    ref_url = post.get("reference_image")
    if ref_url:
        try:
            resp = requests.get(ref_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            cropped = enforce_ratio_1_height_2_width(resp.content, target_width=1600)
            out_img.write_bytes(cropped)
            return out_img
        except Exception:
            pass

    bg = Image.new("RGB", (1600, 800), (18, 32, 58))
    buf = io.BytesIO()
    bg.save(buf, format="PNG")
    out_img.write_bytes(buf.getvalue())
    return out_img


def fit_headline_to_two_lines(page, html_template: str, bg_uri: str, news_uri: str, headline: str) -> bytes:
    for font_size in (64, 58, 52, 46, 42, 38, 34):
        final_html = (
            html_template.replace("{{TEMPLATE_BG}}", bg_uri)
            .replace("{{NEWS_IMAGE}}", news_uri)
            .replace("{{HEADLINE_UR}}", headline)
            .replace("{{FONT_SIZE}}", str(font_size))
        )
        page.set_content(final_html, wait_until="networkidle")
        metrics = page.evaluate(
            """() => {
                const el = document.getElementById('headline');
                if (!el) return { fits: true };
                const style = getComputedStyle(el);
                const lh = parseFloat(style.lineHeight) || 90;
                const maxTwoLineHeight = lh * 2.15;
                const overflows = el.scrollHeight > maxTwoLineHeight || el.clientHeight > 375;
                return { fits: !overflows };
            }"""
        )
        if metrics.get("fits", True):
            return page.screenshot(type="png")

    return page.screenshot(type="png")


def write_posts_sheet(posts: list[dict]) -> None:
    SHEET_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "category",
        "verification_status",
        "headline_ur",
        "caption_ur",
        "hashtags",
        "full_fb_caption",
        "rendered_post_image",
        "source_url",
    ]
    with SHEET_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in posts:
            para = (p.get("urdu_paragraph") or "").strip()
            tags = ensure_brand_hashtag(p.get("hashtags") or "")
            full_caption = format_full_fb_caption(para, tags)
            writer.writerow({
                "id": p.get("id", ""),
                "category": p.get("category", "Other"),
                "verification_status": p.get("verification_status", "Verified"),
                "headline_ur": p.get("headline_ur", ""),
                "caption_ur": para,
                "hashtags": tags,
                "full_fb_caption": full_caption,
                "rendered_post_image": p.get("rendered_post_image", ""),
                "source_url": p.get("url", ""),
            })


def run_pipeline():
    if not TEMPLATE_BG.exists() or not TEMPLATE_HTML.exists():
        print("[!] templates/base_template.jpg ya templates/post_template.html missing hai.")
        return

    raw_articles = run_scraper_step()
    if not raw_articles:
        return

    existing_posts = []
    if POSTS_JSON.exists():
        try:
            existing_posts = json.loads(POSTS_JSON.read_text(encoding="utf-8"))
        except Exception:
            existing_posts = []

    posts_by_id = {p.get("id"): p for p in existing_posts if p.get("id")}
    categories = load_categories()
    keys = get_api_keys()
    key_idx = 0
    dead_keys: set[int] = set()

    print(f"[2/5] Classifying, verifying & preparing images for {len(raw_articles)} articles...")
    ordered_posts: list[dict] = []

    for idx, art in enumerate(raw_articles, start=1):
        art_id = art.get("id") or hashlib.md5((art.get("url") or art.get("title") or str(idx)).encode()).hexdigest()[:12]
        art["id"] = art_id
        post = posts_by_id.get(art_id, {}).copy()
        post.update({
            "id": art_id,
            "source": art.get("source", post.get("source", "")),
            "url": art.get("url", post.get("url", "")),
            "reference_image": art.get("reference_image", post.get("reference_image")),
        })

        if not post.get("urdu_paragraph") or not post.get("hashtags"):
            print(f"  [{idx}/{len(raw_articles)}] AI processing: {art.get('title', art_id)[:60]}...")
            ai_data, key_idx = process_article_with_ai(art, categories, keys, key_idx, dead_keys)
            post.update(ai_data)
            time.sleep(2)

        post["hashtags"] = ensure_brand_hashtag(post.get("hashtags", ""))

        img_1_2 = prepare_1_to_2_image(post, art_id)
        if img_1_2:
            post["generated_image"] = str(img_1_2)

        if not post.get("headline_ur"):
            hl, key_idx = generate_two_line_headline(post.get("urdu_paragraph", ""), keys, key_idx, dead_keys)
            post["headline_ur"] = clean_headline_ending(hl)
        else:
            post["headline_ur"] = clean_headline_ending(post["headline_ur"])

        ordered_posts.append(post)

    print(f"[3/5] Rendering 2-line FB post images into {RENDERED_DIR}...")
    RENDERED_DIR.mkdir(parents=True, exist_ok=True)
    html_template = TEMPLATE_HTML.read_text(encoding="utf-8")
    bg_uri = file_to_data_uri(TEMPLATE_BG)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1080, "height": 1350}, device_scale_factor=1)

        for idx, post in enumerate(ordered_posts, start=1):
            art_id = post["id"]
            img_path = Path(post.get("generated_image", ""))
            if not img_path.exists():
                print(f"  [{idx}/{len(ordered_posts)}] Skip {art_id}: image missing.")
                continue

            news_uri = file_to_data_uri(img_path)
            png_bytes = fit_headline_to_two_lines(
                page=page,
                html_template=html_template,
                bg_uri=bg_uri,
                news_uri=news_uri,
                headline=post["headline_ur"],
            )
            out_file = (RENDERED_DIR / f"{art_id}.png").resolve()
            out_file.write_bytes(png_bytes)
            post["rendered_post_image"] = str(out_file)
            print(f"  [{idx}/{len(ordered_posts)}] [✓] {out_file.name} | {post['hashtags']}")

        browser.close()

    POSTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    POSTS_JSON.write_text(json.dumps(ordered_posts, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[4/5] Writing captions & hashtags sheet to {SHEET_CSV}...")
    write_posts_sheet(ordered_posts)

    print("[5/5] Syncing rendered posts & metadata to Supabase...")
    try:
        synced_count = sync_posts(ordered_posts)
        print(f"\nDone! {synced_count} posts synced to Supabase -> Dashboard mein ab live check kar sakte hain.")
    except Exception as exc:
        print(f"\n[!] Local files ban gayin, lekin Supabase sync fail hua: {exc}")


if __name__ == "__main__":
    run_pipeline()