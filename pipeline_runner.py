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
PAGES_FILE = Path("config/pages.json")
POSTS_JSON = Path("output/classified_urdu_posts.json")
IMAGES_DIR = Path("output/generated_images")
RENDERED_DIR = Path("output/rendered_posts")
SHEET_CSV = Path("output/posts_sheet.csv")

DEFAULT_CATEGORIES = ["Politics", "Business", "Sports", "Crime", "Tech", "Other"]
DEFAULT_BRAND_TAG = "#KhabarPoint"
DISCLAIMER_LINE = (
    "Disclaimer: This post is only published for educational and informational purposes. "
)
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


def has_urdu_script(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def is_english_page(page_cfg: dict) -> bool:
    return (page_cfg.get("language") or "ur").strip().lower() == "en"


def load_pages() -> list[dict]:
    if PAGES_FILE.exists():
        try:
            data = json.loads(PAGES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception as e:
            print(f"[!] Warning reading {PAGES_FILE}: {e}")
    return DEFAULT_PAGES


def resolve_page_config(page_name: str | None, pages: list[dict], fallback_idx: int = 0) -> dict:
    clean = (page_name or "").strip().lower()
    if clean:
        for pg in pages:
            if (pg.get("page_name") or "").strip().lower() == clean:
                return pg
    return pages[fallback_idx % len(pages)]


def normalize_brand_tag(tag: str | None, fallback: str = DEFAULT_BRAND_TAG) -> str:
    raw = (tag or fallback or DEFAULT_BRAND_TAG).strip()
    cleaned = re.sub(r"[^\w\u0600-\u06FF#]", "", raw)
    if not cleaned:
        return DEFAULT_BRAND_TAG
    return cleaned if cleaned.startswith("#") else "#" + cleaned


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


def ensure_brand_hashtag(hashtags: str, brand_tag: str = DEFAULT_BRAND_TAG) -> str:
    brand = normalize_brand_tag(brand_tag)
    tags = [t.strip() for t in (hashtags or "").split() if t.strip()]
    if not any(t.lower() == brand.lower() for t in tags):
        tags.append(brand)
    return " ".join(tags)


def format_full_fb_caption(paragraph: str, hashtags: str, brand_tag: str = DEFAULT_BRAND_TAG) -> str:
    clean_para = (paragraph or "").strip()
    clean_tags = ensure_brand_hashtag(hashtags, brand_tag=brand_tag)
    parts = [p for p in (clean_para, DISCLAIMER_LINE, clean_tags) if p]
    return "\n\n".join(parts)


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


def get_page_categories(page_cfg: dict, default_cats: list[str]) -> list[str]:
    page_cats = [str(c).strip() for c in (page_cfg.get("categories") or []) if str(c).strip()]
    return page_cats if page_cats else default_cats


def fallback_hashtags(category: str, brand_tag: str = DEFAULT_BRAND_TAG) -> str:
    mapping = {
        "Politics": "#pakistanPolitics #politicalNews #breakingNews",
        "Business": "#pakistanEconomy #businessNews #marketUpdate",
        "Economic": "#pakistanEconomy #economicUpdate #financeNews",
        "Growth": "#economicGrowth #pakistanBusiness #development",
        "Finance": "#financeNews #pakistanMarkets #investmentUpdate",
        "Automobile": "#autoNews #pakistanAuto #evUpdate",
        "Real Estate": "#pakistanRealEstate #propertyNews #urbanDevelopment",
        "Startups": "#pakistanStartups #entrepreneurship #startupEcosystem",
        "Innovation": "#innovation #futureTech #digitalTransformation",
        "Lifestyle": "#pakistanLifestyle #cultureUpdate #trendingNow",
        "Dramas": "#pakistaniDramas #entertainmentNews #tvUpdate",
        "Sports": "#sportsNews #pakistanSports #matchUpdate",
        "Crime": "#crimeControl #policeArrest #lawAndOrder",
        "Tech": "#techNews #digitalPakistan #scienceTech",
        "Other": "#pakistanNews #breakingNews #latestUpdates",
    }
    return ensure_brand_hashtag(mapping.get(category, "#pakistanNews #breakingNews #latestUpdates"), brand_tag=brand_tag)


def parse_ai_output(
    raw_text: str,
    categories: list[str],
    default_cat: str,
    brand_tag: str = DEFAULT_BRAND_TAG,
) -> tuple[bool, str, str, str, str, str]:
    brand = normalize_brand_tag(brand_tag)

    dec_m = re.search(r"DECISION:\s*([^\n\r]+)", raw_text, flags=re.IGNORECASE)
    if dec_m and "skip" in dec_m.group(1).strip().lower():
        return False, default_cat, "Skipped", "", "", ""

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

    hl_m = re.search(r"HEADLINE:\s*([^\n\r]+)", raw_text, flags=re.IGNORECASE)
    headline = clean_headline_ending(hl_m.group(1)) if hl_m else ""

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
        if t_clean.lower() == brand.lower():
            continue
        if t_clean not in normalized_tags:
            normalized_tags.append(t_clean)
        if len(normalized_tags) == 3:
            break

    if len(normalized_tags) < 3:
        for ft in fallback_hashtags(category, brand_tag=brand).split():
            if ft.lower() != brand.lower() and ft not in normalized_tags:
                normalized_tags.append(ft)
            if len(normalized_tags) == 3:
                break

    hashtags = ensure_brand_hashtag(" ".join(normalized_tags[:3]), brand_tag=brand)

    para_m = re.search(r"PARAGRAPH:\s*(.+?)(?=\nHASHTAGS:|\Z)", raw_text, flags=re.IGNORECASE | re.DOTALL)
    if para_m:
        paragraph = para_m.group(1).strip()
    else:
        paragraph = re.sub(r"(?im)^(DECISION|CATEGORY|VERIFIED|HEADLINE|HASHTAGS):.*$", "", raw_text).strip()

    return True, category, verified, headline, paragraph, hashtags


def process_article_with_ai(
    article: dict,
    categories: list[str],
    keys: list[str],
    key_index: int,
    dead_keys: set[int],
    brand_tag: str = DEFAULT_BRAND_TAG,
    language: str = "ur",
) -> tuple[dict, int]:
    cats_text = ", ".join(categories)
    default_cat = categories[0] if categories else "Other"
    lang = (language or "ur").strip().lower()

    if lang == "en":
        prompt = f"""
Analyze the news article below, pick the single best category, write a punchy English social media headline, write a crisp journalistic English summary paragraph, and provide 3 relevant hashtags.

Allowed Categories: [{cats_text}]

Required Output Format:
DECISION: KEEP
CATEGORY: <one category from the list above>
VERIFIED: <Verified or Unverified>
HEADLINE: <punchy English headline, 8 to 12 words, NO trailing period or dash, pure English only>
PARAGRAPH: <one clean journalistic English paragraph, 65 to 95 words, pure English only>
HASHTAGS: <3 relevant English camelCase hashtags only, e.g. #pakistanEconomy #techNews #startupUpdate>

Title: {article.get('title', '')}
Source: {article.get('source', '')}
Content:
{article.get('content', '')[:3000]}
"""
    else:
        prompt = f"""
آپ پاکستان کے ایک مقبول ڈیجیٹل نیوز پیج کے سینئر اردو ایڈیٹر ہیں۔ نیچے دی گئی خبر کو غور سے پڑھیں اور پہلے فیصلہ کریں کہ آیا یہ خبر ہمارے پاکستانی اردو پیج کے معیار پر پوری اترتی ہے یا نہیں۔

خبروں کے انتخاب کے سخت اصول (فلٹر):
1. صرف پاکستان کی سیاسی خبروں، حکومتی و اپوزیشن بیانات، اسمبلی/عدالتی معاملات، مہنگائی/بجلی/پٹرول، یا ایسے عوامی و متنازعہ موضوعات کو KEEP کریں جن پر لوگ کمنٹس میں بحث اور رائے زنی کریں۔
2. بیرونِ ملک کی غیر متعلقہ خبروں، شوبز/کھیل کی معمولی گپ شپ، یا بے مقصد "فارغ" خبروں کو فوراً SKIP لکھ کر مسترد کر دیں (صرف وہ عالمی خبر رکھیں جس کا براہِ راست تعلق پاکستان سے ہو)۔

خالص پاکستانی اردو اور املا کے سخت اصول:
- صرف مستند، رواں اور خالص پاکستانی صحافتی اردو لکھیں۔
- ہندی کے الفاظ (مثلاً پرتیکریا، سماچار، نردیش، مکھیا منتری، سنسد وغیرہ) ہرگز استعمال نہ کریں؛ ان کی جگہ اردو الفاظ (ردعمل، خبر، ہدایات، وزیراعلیٰ، پارلیمان) لکھیں۔
- پاکستانی سیاستدانوں اور شخصیات کے ناموں کی اردو املا بالکل درست لکھیں (مثلاً: خواجہ آصف، شہباز شریف، عمران خان، نواز شریف، مریم نواز، بلاول بھٹو زرداری، بیرسٹر گوہر، علی امین گنڈاپور) — انگریزی نام کا غلط یا بگڑا ہوا ترجمہ ہرگز نہ کریں۔
- سرخی اور پیراگراف میں بحث کو جنم دینے والا (controversial / thought-provoking) صحافتی انداز رکھیں، مگر گالی یا جھوٹ سے پرہیز کریں۔

اجازت شدہ کیٹیگریز: [{cats_text}]

لازمی آؤٹ پٹ فارمیٹ (اگر خبر مسترد کرنی ہو تو صرف DECISION: SKIP لکھیں):
DECISION: <KEEP یا SKIP>
CATEGORY: <صرف ایک کیٹیگری>
VERIFIED: <Verified یا Unverified>
HEADLINE: <زوردار اور بحث چھیڑنے والی خالص اردو سرخی، 9 سے 13 الفاظ، آخر میں فل سٹاپ یا ڈیش ہرگز نہ لگائیں>
PARAGRAPH: <صرف ایک رواں خالص پاکستانی اردو پیراگراف، 70 سے 105 الفاظ، آخر میں قارئین کی رائے جاننے والا ایک مختصر جملہ یا سوال بھی شامل کریں>
HASHTAGS: <3 relevant English camelCase hashtags only, e.g. #pakistanPolitics #breakingNews #islamabad>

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
                    config=types.GenerateContentConfig(temperature=0.25),
                )
                text = (resp.text or "").strip()
                if not text:
                    raise RuntimeError("Empty Gemini response")

                keep, cat, ver, hl, para, tags = parse_ai_output(text, categories, default_cat, brand_tag=brand_tag)
                if not keep:
                    return {
                        "skip_post": True,
                        "category": default_cat,
                        "verification_status": "Skipped",
                    }, idx

                res = {
                    "skip_post": False,
                    "category": cat,
                    "verification_status": ver,
                    "urdu_paragraph": para,
                    "hashtags": tags,
                }
                if hl:
                    res["headline_ur"] = hl
                    if lang == "en":
                        res["headline_en"] = hl
                return res, idx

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
    fallback_hl = clean_headline_ending((article.get("title") or "").strip())
    return {
        "skip_post": False,
        "category": default_cat,
        "verification_status": "Pending",
        "urdu_paragraph": fallback_para,
        "headline_ur": fallback_hl,
        "headline_en": fallback_hl if lang == "en" else "",
        "hashtags": fallback_hashtags(default_cat, brand_tag=brand_tag),
    }, idx


def generate_two_line_headline(
    paragraph: str,
    keys: list[str],
    key_index: int,
    dead_keys: set[int],
    language: str = "ur",
) -> tuple[str, int]:
    num_keys = len(keys)
    idx = key_index % num_keys
    lang = (language or "ur").strip().lower()

    if lang == "en":
        prompt = f"""
Write a short, high-impact English news headline for the story below that fits cleanly in 3 to 4 bold lines.

Rules:
- Write 8 to 12 words in crisp journalistic English.
- Do NOT end with a period (.) or dash (-).
- Output ONLY the headline text in English.

Story:
{paragraph}
"""
    else:
        prompt = f"""
نیچے دی گئی خبر کے لیے ایک مختصر، زوردار اور بحث چھیڑنے والی خالص پاکستانی اردو سرخی لکھیں جو صرف 2 لائنوں میں آسانی سے آ جائے۔

ہدایات:
- تقریباً 9 سے 13 الفاظ لکھیں۔
- آخر میں فل سٹاپ (۔ یا .) یا ڈیش (- / –) ہرگز نہ لگائیں۔
- صرف خالص پاکستانی اردو رسم الخط استعمال کریں؛ ہندی الفاظ یا غلط انگریزی ترجمہ ہرگز نہ ہو۔
- شخصیات کے ناموں کی اردو املا درست رکھیں (مثلاً خواجہ آصف، شہباز شریف، عمران خان، مریم نواز)۔

خبر:
{paragraph}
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
                    config=types.GenerateContentConfig(temperature=0.25),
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

    words = paragraph.split(".")[0].split("۔")[0].split()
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


def fit_headline_to_two_lines(
    page,
    html_template: str,
    bg_uri: str,
    news_uri: str,
    headline: str,
    width: int,
    height: int,
    logo_uri: str = "",
    is_english: bool = False,
) -> bytes:
    if is_english:
        final_html = (
            html_template.replace("{{TEMPLATE_BG}}", bg_uri)
            .replace("{{NEWS_IMAGE}}", news_uri)
            .replace("{{LOGO_IMAGE}}", logo_uri)
            .replace("{{HEADLINE_EN}}", headline)
            .replace("{{HEADLINE_UR}}", headline)
            .replace("{{TITLE}}", headline)
            .replace("{{WIDTH}}", str(width))
            .replace("{{HEIGHT}}", str(height))
        )
        page.set_content(final_html, wait_until="networkidle")
        return page.screenshot(type="png")

    for font_size in (64, 58, 52, 46, 42, 38, 34):
        final_html = (
            html_template.replace("{{TEMPLATE_BG}}", bg_uri)
            .replace("{{NEWS_IMAGE}}", news_uri)
            .replace("{{LOGO_IMAGE}}", logo_uri)
            .replace("{{HEADLINE_UR}}", headline)
            .replace("{{HEADLINE_EN}}", headline)
            .replace("{{TITLE}}", headline)
            .replace("{{WIDTH}}", str(width))
            .replace("{{HEIGHT}}", str(height))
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


def write_posts_sheet(posts: list[dict], pages: list[dict]) -> None:
    SHEET_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "page_name",
        "brand_tag",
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
        for idx, p in enumerate(posts):
            page_cfg = resolve_page_config(p.get("page_name"), pages, fallback_idx=idx)
            p_name = p.get("page_name") or page_cfg.get("page_name", "Khabar Point")
            brand_tag = normalize_brand_tag(p.get("brand_tag") or page_cfg.get("brand_tag"))
            para = (p.get("urdu_paragraph") or "").strip()
            tags = ensure_brand_hashtag(p.get("hashtags") or "", brand_tag=brand_tag)
            full_caption = format_full_fb_caption(para, tags, brand_tag=brand_tag)
            writer.writerow({
                "id": p.get("id", ""),
                "page_name": p_name,
                "brand_tag": brand_tag,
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
    pages = load_pages()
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
    default_categories = load_categories()
    keys = get_api_keys()
    key_idx = 0
    dead_keys: set[int] = set()

    urdu_pages = [pg for pg in pages if not is_english_page(pg)]
    english_pages = [pg for pg in pages if is_english_page(pg)]

    print(
        f"[2/5] Processing {len(raw_articles)} articles across "
        f"{len(urdu_pages)} Urdu + {len(english_pages)} English page(s)..."
    )
    ordered_posts: list[dict] = []
    urdu_rr_idx = 0
    eng_rr_idx = 0

    for idx, art in enumerate(raw_articles):
        art_id = art.get("id") or hashlib.md5((art.get("url") or art.get("title") or str(idx + 1)).encode()).hexdigest()[:12]
        art["id"] = art_id
        post = posts_by_id.get(art_id, {}).copy()

        if post.get("skip_post"):
            continue

        explicit_page = art.get("page_name") or post.get("page_name")
        if explicit_page:
            page_cfg = resolve_page_config(explicit_page, pages, fallback_idx=idx)
        else:
            art_lang = (art.get("language") or "").strip().lower()
            if art_lang == "en" and english_pages:
                page_cfg = english_pages[eng_rr_idx % len(english_pages)]
                eng_rr_idx += 1
            elif urdu_pages:
                page_cfg = urdu_pages[urdu_rr_idx % len(urdu_pages)]
                urdu_rr_idx += 1
            else:
                page_cfg = pages[idx % len(pages)]

        brand_tag = normalize_brand_tag(page_cfg.get("brand_tag"))
        lang = "en" if is_english_page(page_cfg) else "ur"
        page_categories = get_page_categories(page_cfg, default_categories)

        post.update({
            "id": art_id,
            "page_name": page_cfg.get("page_name", "Khabar Point"),
            "brand_tag": brand_tag,
            "language": lang,
            "source": art.get("source", post.get("source", "")),
            "url": art.get("url", post.get("url", "")),
            "reference_image": art.get("reference_image", post.get("reference_image")),
        })

        wrong_lang_cached = (
            (
                lang == "en"
                and (
                    has_urdu_script(post.get("urdu_paragraph", ""))
                    or has_urdu_script(post.get("headline_ur", ""))
                )
            )
            or (
                lang == "ur"
                and bool((post.get("urdu_paragraph") or "").strip())
                and not has_urdu_script(post.get("urdu_paragraph", ""))
            )
        )

        if not post.get("urdu_paragraph") or not post.get("hashtags") or wrong_lang_cached:
            print(
                f"  [{idx + 1}/{len(raw_articles)}] AI processing "
                f"[{post['page_name']} | {lang.upper()}]: {art.get('title', art_id)[:60]}..."
            )
            ai_data, key_idx = process_article_with_ai(
                art,
                page_categories,
                keys,
                key_idx,
                dead_keys,
                brand_tag=brand_tag,
                language=lang,
            )
            post.update(ai_data)
            time.sleep(2)

        if post.get("skip_post"):
            print(f"  [↷] Skipped (irrelevant/foreign/low-engagement): {art.get('title', art_id)[:55]}")
            posts_by_id[art_id] = post
            continue

        post["hashtags"] = ensure_brand_hashtag(post.get("hashtags", ""), brand_tag=brand_tag)

        img_1_2 = prepare_1_to_2_image(post, art_id)
        if img_1_2:
            post["generated_image"] = str(img_1_2)

        need_new_hl = (
            not post.get("headline_ur")
            or (lang == "en" and has_urdu_script(post.get("headline_ur", "")))
            or (lang == "ur" and not has_urdu_script(post.get("headline_ur", "")))
        )
        if need_new_hl:
            hl, key_idx = generate_two_line_headline(
                post.get("urdu_paragraph", ""),
                keys,
                key_idx,
                dead_keys,
                language=lang,
            )
            post["headline_ur"] = clean_headline_ending(hl)
        else:
            post["headline_ur"] = clean_headline_ending(post["headline_ur"])

        if lang == "en":
            post["headline_en"] = post["headline_ur"]

        ordered_posts.append(post)

    print(f"[3/5] Rendering {len(ordered_posts)} filtered post images into {RENDERED_DIR}...")
    RENDERED_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()

        for idx, post in enumerate(ordered_posts):
            art_id = post["id"]
            page_cfg = resolve_page_config(post.get("page_name"), pages, fallback_idx=idx)
            p_name = page_cfg.get("page_name", "Page")
            bg_path = Path(page_cfg.get("template_bg", "templates/khabar_point_template.jpg"))
            html_path = Path(page_cfg.get("template_html", "templates/post_template_khabar_point.html"))
            target_w, target_h = get_target_size(page_cfg, bg_path)
            eng_flag = is_english_page(page_cfg)

            img_path = Path(post.get("generated_image", ""))
            if not img_path.exists():
                print(f"  [{idx + 1}/{len(ordered_posts)}] Skip {art_id}: generated image missing.")
                continue
            if not html_path.exists():
                print(f"  [{idx + 1}/{len(ordered_posts)}] Skip {art_id} [{p_name}]: missing {html_path}.")
                continue

            html_template = html_path.read_text(encoding="utf-8")
            uses_bg = "{{TEMPLATE_BG}}" in html_template
            if uses_bg and not bg_path.exists():
                print(f"  [{idx + 1}/{len(ordered_posts)}] Skip {art_id} [{p_name}]: missing {bg_path}.")
                continue

            logo_uri = ""
            logo_raw = page_cfg.get("logo_path")
            if logo_raw:
                logo_path = Path(logo_raw)
                if logo_path.exists():
                    logo_uri = file_to_data_uri(logo_path)

            bg_uri = file_to_data_uri(bg_path) if bg_path.exists() else ""
            news_uri = file_to_data_uri(img_path)

            ctx_page = browser.new_page(viewport={"width": target_w, "height": target_h}, device_scale_factor=1)
            png_bytes = fit_headline_to_two_lines(
                page=ctx_page,
                html_template=html_template,
                bg_uri=bg_uri,
                news_uri=news_uri,
                headline=post["headline_ur"],
                width=target_w,
                height=target_h,
                logo_uri=logo_uri,
                is_english=eng_flag,
            )
            ctx_page.close()

            out_file = (RENDERED_DIR / f"{slugify(p_name)}_{art_id}.png").resolve()
            out_file.write_bytes(png_bytes)
            post["rendered_post_image"] = str(out_file)
            print(f"  [{idx + 1}/{len(ordered_posts)}] [{p_name}] [✓] {out_file.name} ({target_w}x{target_h}) | {post['hashtags']}")

        browser.close()

    all_saved = ordered_posts + [p for p in posts_by_id.values() if p.get("skip_post")]
    POSTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    POSTS_JSON.write_text(json.dumps(all_saved, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[4/5] Writing captions & hashtags sheet to {SHEET_CSV}...")
    write_posts_sheet(ordered_posts, pages)

    print("[5/5] Syncing rendered posts & metadata to Supabase...")
    try:
        synced_count = sync_posts(ordered_posts)
        print(f"\nDone! {synced_count} posts synced to Supabase -> Dashboard mein ab live check kar sakte hain.")
    except Exception as exc:
        print(f"\n[!] Local files ban gayin, lekin Supabase sync fail hua: {exc}")


if __name__ == "__main__":
    run_pipeline()
