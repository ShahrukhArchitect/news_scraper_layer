import json
import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

RAW_FILE = Path("output/raw_articles.json")
RULES_FILE = Path("config/filter_rules.json")
QUEUES_DIR = Path("output/queues")
ALL_OUT_FILE = Path("output/classified_urdu_posts.json")

DEFAULT_CATEGORIES = ["Politics", "Business", "Sports", "Crime", "Tech", "Other"]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


def load_api_keys() -> list[str]:
    keys: list[str] = []

    env_multi = os.getenv("GEMINI_API_KEYS", "").strip()
    if env_multi:
        for raw_key in env_multi.split(","):
            clean = raw_key.strip().strip('"').strip("'")
            if clean and clean not in keys:
                keys.append(clean)

    env_single = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if env_single and env_single not in keys:
        keys.insert(0, env_single)

    return keys


def load_categories() -> list[str]:
    if RULES_FILE.exists():
        try:
            rules = json.loads(RULES_FILE.read_text(encoding="utf-8"))
            cats = rules.get("allowed_categories") or []
            cleaned = [c for c in cats if c in DEFAULT_CATEGORIES]
            if "Other" not in cleaned:
                cleaned.append("Other")
            if cleaned:
                return cleaned
        except Exception:
            pass
    return DEFAULT_CATEGORIES


def build_prompt(article: dict, categories: list[str]) -> str:
    cats_text = ", ".join(categories)
    return f"""
نیچے دی گئی خبر کی بنیاد پر پہلے یہ بتائیں کہ یہ خبر دی گئی کیٹیگریز میں سے کس کیٹیگری میں آتی ہے، اور پھر خالص اردو رسم الخط (Urdu script) میں صرف ایک جامع، پیشہ ورانہ اور رواں پیراگراف تحریر کریں۔

دستیاب کیٹیگریز: [{cats_text}]

جواب دینے کا لازمی فارمیٹ (بالکل اسی ترتیب سے لکھیں):
CATEGORY: <ان میں سے صرف ایک کیٹیگری کا نام>
PARAGRAPH: <صرف ایک اردو پیراگراف>

سخت ہدایات:
- CATEGORY کی لائن میں صرف [{cats_text}] میں سے ایک نام لکھیں۔
- PARAGRAPH کی لائن میں صرف ایک پیراگراف لکھیں (کوئی سرخی، بلٹ پوائنٹس، یا اضافی ہیڈنگ نہ لکھیں)۔
- رومن اردو یا ہندی ہرگز استعمال نہ کریں، صرف معیاری صحافتی اردو لکھیں۔
- انداز پاکستانی نیوز ایجنسی / سوشل میڈیا نیوز پوسٹ جیسا رکھیں (اہم معلومات، بیانات یا اعداد و شمار ایک ہی مربوط پیراگراف میں)۔
- پیراگراف کی لمبائی تقریباً 70 سے 110 الفاظ کے درمیان رکھیں۔

خبر کا عنوان: {article.get('title', '')}
ذریعہ: {article.get('source', '')}
مواد:
{article.get('content', '')[:3000]}
"""


def parse_category_and_paragraph(raw_text: str, categories: list[str]) -> tuple[str, str]:
    category = "Other"
    paragraph = raw_text.strip()

    cat_match = re.search(r"CATEGORY:\s*([^\n\r]+)", raw_text, flags=re.IGNORECASE)
    if cat_match:
        found = cat_match.group(1).strip().strip("[]'\"")
        for c in categories:
            if c.lower() == found.lower():
                category = c
                break

    para_match = re.search(r"PARAGRAPH:\s*(.+)", raw_text, flags=re.IGNORECASE | re.DOTALL)
    if para_match:
        paragraph = para_match.group(1).strip()
    else:
        paragraph = re.sub(r"(?im)^CATEGORY:.*$", "", raw_text).strip()

    return category, paragraph


def append_to_category_queue(category: str, record: dict) -> None:
    QUEUES_DIR.mkdir(parents=True, exist_ok=True)
    queue_file = QUEUES_DIR / f"{category.lower()}_queue.json"
    existing = []
    if queue_file.exists():
        try:
            existing = json.loads(queue_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    existing.append(record)
    queue_file.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_with_key_rotation(
    article: dict,
    categories: list[str],
    keys: list[str],
    key_index: int,
) -> tuple[str, str, int]:
    """
    429 (rate limit) aur 503 (server busy) dono par max 2 attempts ke baad
    next key par rotate karta hai.
    Returns: (category, paragraph, updated_key_index)
    """
    prompt = build_prompt(article, categories)
    num_keys = len(keys)
    idx = key_index % num_keys

    for _ in range(num_keys):
        current_key = keys[idx]
        client = genai.Client(api_key=current_key)
        rate_limit_hits = 0
        server_busy_hits = 0

        while rate_limit_hits < 2 and server_busy_hits < 2:
            try:
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.3),
                )
                text = (response.text or "").strip()
                if not text:
                    raise RuntimeError("Empty response from Gemini")
                category, paragraph = parse_category_and_paragraph(text, categories)
                return category, paragraph, idx

            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    rate_limit_hits += 1
                    print(f"  [⏳] Key #{idx + 1} rate limit (429) hit #{rate_limit_hits}/2")
                    if rate_limit_hits < 2:
                        time.sleep(5)
                elif "503" in err or "UNAVAILABLE" in err:
                    server_busy_hits += 1
                    print(f"  [⏳] Server busy (503) on Key #{idx + 1} hit #{server_busy_hits}/2. 6s wait...")
                    if server_busy_hits < 2:
                        time.sleep(6)
                else:
                    print(f"  [!] Error on Key #{idx + 1}: {e}")
                    break

        idx = (idx + 1) % num_keys
        print(f"  [↻] Rotating to Key #{idx + 1}...")

    raise RuntimeError("Tamam API keys par request fail ho gayi.")


def run_classifier():
    valid_keys = load_api_keys()

    if not valid_keys:
        print("[!] Koi valid API key nahi mili. GEMINI_API_KEY ya GEMINI_API_KEYS set karein.")
        return

    if not RAW_FILE.exists():
        print("[!] output/raw_articles.json nahi mili. Pehle scraper.py chalayein.")
        return

    articles = json.loads(RAW_FILE.read_text(encoding="utf-8"))
    categories = load_categories()
    print(f"[i] Total articles: {len(articles)} | Keys loaded: {len(valid_keys)} | Model: {GEMINI_MODEL}")
    print(f"[i] Categories: {', '.join(categories)}\n")

    current_key_idx = 0
    all_results = []

    for idx, article in enumerate(articles, start=1):
        title = article.get("title", "No Title")
        print(f"=== [{idx}/{len(articles)}] {title[:70]} ===")

        try:
            category, paragraph, current_key_idx = generate_with_key_rotation(
                article=article,
                categories=categories,
                keys=valid_keys,
                key_index=current_key_idx,
            )
            record = {
                "id": article.get("id"),
                "source": article.get("source"),
                "url": article.get("url"),
                "category": category,
                "urdu_paragraph": paragraph,
            }
            all_results.append(record)
            append_to_category_queue(category, record)

            print(f"Category: {category} (using Key #{current_key_idx + 1})")
            print(paragraph)
            print("\n" + "-" * 60 + "\n")

        except Exception as e:
            print(f"[!] Article skip ho gaya: {e}\n")

        if idx < len(articles):
            time.sleep(3)

    ALL_OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ALL_OUT_FILE.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. Total processed: {len(all_results)} -> {ALL_OUT_FILE}")


if __name__ == "__main__":
    run_classifier()