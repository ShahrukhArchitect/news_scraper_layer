import base64
import json
import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from playwright.sync_api import sync_playwright

load_dotenv()

POSTS_FILE = Path("output/classified_urdu_posts.json")
IMAGES_DIR = Path("output/generated_images")
TEMPLATE_BG = Path("templates/base_template.jpg")
TEMPLATE_HTML = Path("templates/post_template.html")
OUTPUT_DIR = Path("output/rendered_posts")

VIEWPORT_WIDTH = 1080
VIEWPORT_HEIGHT = 1350

API_KEYS = [
    "AIzaSyA9jPB8C4NwpIaL3-on5A1eGjYDTwc1fG0",
    "AIzaSyC7oIMoZ-xTEKVAMPA66h2CMUyADlhJU7Q",
    "AIzaSyB-sl589ewhEdA5n89Cr5W4FgaKtslTWuY",
    "AIzaSyDRpXWwcGGkBGSTJdbwxl2FtdP3hxQ6Qlo",
    "AIzaSyCvh-p-UQWVTX6LG59lJ352cmGrvKARDic",
    "AIzaSyBKK4wkarBXWqHSzUfDvEJn-mxyDvtZ9x0",
    "AIzaSyBuwzTl0fL_Gnim_6y7wzcel9XQkZO4QQU",
    "AIzaSyApG-WCiFJFvFz6GO4N-3ajaWCzXi4v3Yc",
    "AIzaSyAgRLyqZxwcKkTx5S6hhG8E0PmJnDvXk2c",
    "AIzaSyAsd14bS_GKYx0LzZPb5P4ZmAXFOajhbT0",
]


def load_all_keys() -> list[str]:
    keys: list[str] = []
    env_multi = os.getenv("GEMINI_API_KEYS", "").strip()
    if env_multi:
        for k in env_multi.split(","):
            clean = k.strip().strip('"').strip("'")
            if clean and clean not in keys:
                keys.append(clean)

    env_single = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if env_single and env_single not in keys:
        keys.insert(0, env_single)

    for k in API_KEYS:
        clean = k.strip()
        if clean and clean not in keys:
            keys.append(clean)

    return keys


def clean_headline_ending(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'").strip()
    cleaned = re.sub(r"[۔.\-–—ـ]+\s*$", "", cleaned).strip()
    return cleaned


def file_to_data_uri(file_path: Path) -> str:
    ext = file_path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def find_article_image(post: dict) -> Path | None:
    saved_path = post.get("generated_image")
    if saved_path and Path(saved_path).exists():
        return Path(saved_path)

    art_id = post.get("id", "")
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = IMAGES_DIR / f"{art_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def fallback_headline_from_paragraph(urdu_paragraph: str) -> str:
    text = urdu_paragraph.strip()
    first_sentence = text.split("۔")[0].strip()
    words = first_sentence.split()
    if len(words) > 14:
        return clean_headline_ending(" ".join(words[:14]))
    return clean_headline_ending(first_sentence)


def generate_urdu_headline(
    urdu_paragraph: str,
    keys: list[str],
    key_index: int,
    dead_keys: set[int],
) -> tuple[str, int]:
    num_keys = len(keys)
    idx = key_index % num_keys

    prompt = f"""
نیچے دی گئی اردو خبر کی بنیاد پر سوشل میڈیا پوسٹ گرافک کے اوپر لگانے کے لیے ایک زوردار، مختصر اور واضح اردو سرخی (Headline) لکھیں۔

سخت ہدایات:
- صرف 9 سے 13 الفاظ کی ایک سرخی لکھیں۔
- آخر میں فل سٹاپ (۔ یا .) یا ڈیش (- / –) ہرگز نہ لگائیں۔
- صرف خالص اردو رسم الخط استعمال کریں (کوئی انگریزی، رومن اردو یا ہیش ٹیگ نہ لکھیں)۔
- صرف سرخی لکھیں، کوئی اضافی لفظ یا عنوان نہ لکھیں۔

خبر:
{urdu_paragraph}
"""

    for _ in range(num_keys):
        if idx in dead_keys:
            idx = (idx + 1) % num_keys
            continue

        client = genai.Client(api_key=keys[idx])
        for _attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.3),
                )
                headline = clean_headline_ending(resp.text or "")
                if headline:
                    return headline, idx
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    if "per day" in err.lower() or "daily" in err.lower():
                        dead_keys.add(idx)
                        break
                    time.sleep(4)
                elif "503" in err or "UNAVAILABLE" in err:
                    time.sleep(5)
                else:
                    break

        idx = (idx + 1) % num_keys

    return fallback_headline_from_paragraph(urdu_paragraph), idx


def pick_initial_font_size(headline: str) -> int:
    char_len = len(headline)
    if char_len <= 50:
        return 200
    elif char_len <= 75:
        return 80
    elif char_len <= 100:
        return 68
    return 60


def render_fitted_screenshot(page, html_raw: str, bg_uri: str, news_uri: str, headline: str) -> bytes:
    start_size = pick_initial_font_size(headline)
    candidates = [s for s in (64, 58, 52, 46, 42, 38, 34) if s <= start_size] or [34]

    for font_size in candidates:
        final_html = (
            html_raw.replace("{{TEMPLATE_BG}}", bg_uri)
            .replace("{{NEWS_IMAGE}}", news_uri)
            .replace("{{HEADLINE_UR}}", headline)
            .replace("{{FONT_SIZE}}", str(font_size))
        )
        page.set_content(final_html, wait_until="networkidle")
        fits = page.evaluate(
            """() => {
                const el = document.getElementById('headline');
                if (!el) return true;
                const style = getComputedStyle(el);
                const lh = parseFloat(style.lineHeight) || 95;
                const maxThreeLineHeight = lh * 3.15;
                return el.scrollHeight <= maxThreeLineHeight && el.clientHeight <= 475;
            }"""
        )
        if fits:
            return page.screenshot(type="png")

    return page.screenshot(type="png")


def render_all_posts():
    if not TEMPLATE_BG.exists():
        print(f"[!] Template image nahi mili: {TEMPLATE_BG}")
        return
    if not TEMPLATE_HTML.exists():
        print(f"[!] HTML file nahi mili: {TEMPLATE_HTML}")
        return
    if not POSTS_FILE.exists():
        print(f"[!] Posts file nahi mili: {POSTS_FILE}")
        return

    valid_keys = load_all_keys()
    posts = json.loads(POSTS_FILE.read_text(encoding="utf-8"))
    html_raw = TEMPLATE_HTML.read_text(encoding="utf-8")
    bg_uri = file_to_data_uri(TEMPLATE_BG)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    current_key_idx = 0
    dead_keys: set[int] = set()
    rendered_count = 0

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            device_scale_factor=1,
        )

        for idx, post in enumerate(posts, start=1):
            art_id = post.get("id", f"post_{idx}")
            img_path = find_article_image(post)
            urdu_para = (post.get("urdu_paragraph") or "").strip()

            if not img_path or not urdu_para:
                print(f"[{idx}/{len(posts)}] Skip {art_id}: image ya urdu_paragraph missing.")
                continue

            headline_ur = clean_headline_ending(post.get("headline_ur") or "")
            if not headline_ur:
                if valid_keys:
                    headline_ur, current_key_idx = generate_urdu_headline(
                        urdu_paragraph=urdu_para,
                        keys=valid_keys,
                        key_index=current_key_idx,
                        dead_keys=dead_keys,
                    )
                else:
                    headline_ur = fallback_headline_from_paragraph(urdu_paragraph)
            post["headline_ur"] = headline_ur

            news_img_uri = file_to_data_uri(img_path)
            png_bytes = render_fitted_screenshot(
                page=page,
                html_raw=html_raw,
                bg_uri=bg_uri,
                news_uri=news_img_uri,
                headline=headline_ur,
            )

            out_file = (OUTPUT_DIR / f"{art_id}.png").resolve()
            out_file.write_bytes(png_bytes)

            post["rendered_post_image"] = str(out_file)
            rendered_count += 1
            print(f"[{idx}/{len(posts)}] [✓] {out_file.name} | {headline_ur}")

        browser.close()

    POSTS_FILE.write_text(json.dumps(posts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone! Total {rendered_count} complete FB posts export ho kar {OUTPUT_DIR} mein save ho gayin.")


if __name__ == "__main__":
    render_all_posts()