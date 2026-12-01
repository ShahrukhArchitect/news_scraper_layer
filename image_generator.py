import io
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
import requests
from google import genai
from google.genai import types

load_dotenv()

INPUT_FILE = Path("output/classified_urdu_posts.json")
RAW_FILE = Path("output/raw_articles.json")
IMAGES_DIR = Path("output/generated_images")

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


def enforce_ratio_1_height_2_width(img_bytes: bytes, target_width: int = 1600) -> bytes:
    """Image ko exact 1:2 ratio (height : width = 1 : 2, yani 1600x800) mein crop/resize karta hai."""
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
    out = io.BytesIO()
    im.save(out, format="PNG", optimize=True)
    return out.getvalue()


def build_prompt_with_rotation(
    urdu_paragraph: str,
    keys: list[str],
    key_index: int,
    dead_keys: set[int],
) -> tuple[str, int]:
    num_keys = len(keys)
    idx = key_index % num_keys

    for _ in range(num_keys):
        if idx in dead_keys:
            idx = (idx + 1) % num_keys
            continue

        client = genai.Client(api_key=keys[idx])
        prompt_maker = f"""
Read this Urdu news paragraph and write ONE short, simple visual scene description for a clean editorial news image.

Strict rules:
- Keep it minimal with very few objects and clean background so details stay sharp and uncluttered.
- NO text, NO letters, NO numbers, NO watermarks, NO banners, NO logos, NO screens with writing.
- Only show a simple relevant setting/object/symbolic scene (or a relevant city landmark/setting if a city is central to the news).
- High quality realistic photography style, natural lighting, wide composition.
- Output ONLY the final English image prompt (max 35 words).

Urdu news:
{urdu_paragraph}
"""
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt_maker,
                    config=types.GenerateContentConfig(temperature=0.3),
                )
                text = (resp.text or "").strip().strip('"')
                if text:
                    return text, idx
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    if "per day" in err.lower() or "daily" in err.lower():
                        print(f"  [x] Key #{idx + 1} daily quota exhausted. Skipping key.")
                        dead_keys.add(idx)
                        break
                    print(f"  [⏳] Key #{idx + 1} RPM limit hit (attempt {attempt + 1}/2)...")
                    time.sleep(5)
                elif "503" in err or "UNAVAILABLE" in err:
                    time.sleep(6)
                else:
                    print(f"  [!] Prompt error on Key #{idx + 1}: {e}")
                    break

        idx = (idx + 1) % num_keys

    raise RuntimeError("Tamam keys ka text/prompt quota khatam ho chuka hai.")


def generate_ai_image_with_rotation(
    visual_prompt: str,
    keys: list[str],
    key_index: int,
    dead_keys: set[int],
) -> tuple[bytes | None, int]:
    num_keys = len(keys)
    idx = key_index % num_keys

    for _ in range(num_keys):
        if idx in dead_keys:
            idx = (idx + 1) % num_keys
            continue

        client = genai.Client(api_key=keys[idx])
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model="gemini-3-pro-image",
                    contents=visual_prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(aspect_ratio="16:9"),
                    ),
                )
                for part in response.candidates[0].content.parts:
                    if part.inline_data and part.inline_data.data:
                        return enforce_ratio_1_height_2_width(part.inline_data.data, 1600), idx
                return None, idx
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    if "per day" in err.lower() or "daily" in err.lower():
                        dead_keys.add(idx)
                        break
                    time.sleep(5)
                elif "400" in err or "403" in err or "404" in err:
                    # Free tier ya model access/billing issue
                    return None, idx
                else:
                    break

        idx = (idx + 1) % num_keys

    return None, idx


def try_reference_image_fallback(ref_url: str | None) -> bytes | None:
    if not ref_url:
        return None
    try:
        resp = requests.get(ref_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        return enforce_ratio_1_height_2_width(resp.content, 1600)
    except Exception:
        return None


def run_image_generation():
    valid_keys = [k.strip() for k in API_KEYS if k and k.strip()]
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key not in valid_keys:
        valid_keys.insert(0, env_key)

    if not INPUT_FILE.exists():
        print("[!] output/classified_urdu_posts.json nahi mili.")
        return

    posts = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    ref_map = {}
    if RAW_FILE.exists():
        try:
            raw_items = json.loads(RAW_FILE.read_text(encoding="utf-8"))
            ref_map = {item.get("id"): item.get("reference_image") for item in raw_items}
        except Exception:
            ref_map = {}

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    current_key_idx = 0
    dead_keys: set[int] = set()
    updated_posts = []

    print(f"[i] Total posts: {len(posts)} | Keys: {len(valid_keys)}\n")

    for idx, post in enumerate(posts, start=1):
        art_id = post.get("id", f"item_{idx}")
        urdu_para = post.get("urdu_paragraph", "")
        print(f"=== [{idx}/{len(posts)}] ID: {art_id} ({post.get('category', 'Other')}) ===")

        img_bytes = None
        img_prompt = None

        if urdu_para and valid_keys:
            try:
                img_prompt, current_key_idx = build_prompt_with_rotation(
                    urdu_para=urdu_para,
                    keys=valid_keys,
                    key_index=current_key_idx,
                    dead_keys=dead_keys,
                )
                print(f"  [i] Prompt: {img_prompt}")
                img_bytes, current_key_idx = generate_ai_image_with_rotation(
                    visual_prompt=img_prompt,
                    keys=valid_keys,
                    key_index=current_key_idx,
                    dead_keys=dead_keys,
                )
            except Exception as e:
                print(f"  [!] AI step issue: {e}")

        if img_bytes is None:
            ref_url = post.get("reference_image") or ref_map.get(art_id)
            img_bytes = try_reference_image_fallback(ref_url)
            if img_bytes:
                print("  [i] Used reference_image fallback (1600x800, 1:2).")
            else:
                # Last-resort clean minimal gradient card (1600x800)
                bg = Image.new("RGB", (1600, 800), (20, 30, 48))
                buf = io.BytesIO()
                bg.save(buf, format="PNG")
                img_bytes = buf.getvalue()
                print("  [i] Used clean minimal dark canvas (1600x800, 1:2).")

        img_path = IMAGES_DIR / f"{art_id}.png"
        img_path.write_bytes(img_bytes)
        post["generated_image"] = str(img_path)
        if img_prompt:
            post["image_prompt"] = img_prompt
        print(f"  [✓] Saved: {img_path}\n")
        updated_posts.append(post)

    INPUT_FILE.write_text(json.dumps(updated_posts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. All images ready in {IMAGES_DIR}")


if __name__ == "__main__":
    run_image_generation()