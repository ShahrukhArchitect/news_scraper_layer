import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()

POSTS_JSON = Path("output/classified_urdu_posts.json")
PAGES_FILE = Path("config/pages.json")
RENDERED_DIR = Path("output/rendered_posts")
INTERVAL_MINUTES = 45
DEFAULT_BRAND_TAG = "#KhabarPoint"
DEFAULT_PAGE_NAME = "Khabar Point"

DEFAULT_PAGES = [
    {
        "page_name": "Khabar Point",
        "brand_tag": "#KhabarPoint",
    },
    {
        "page_name": "Awami Point",
        "brand_tag": "#AwamiPoint",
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


def resolve_page_meta(post: dict, pages: list[dict], fallback_idx: int = 0) -> tuple[str, str]:
    raw_page = (post.get("page_name") or "").strip()
    matched = None
    if raw_page:
        for pg in pages:
            if (pg.get("page_name") or "").strip().lower() == raw_page.lower():
                matched = pg
                break
    if not matched:
        matched = pages[fallback_idx % len(pages)]

    page_name = raw_page or (matched.get("page_name") or DEFAULT_PAGE_NAME).strip()
    brand_raw = (post.get("brand_tag") or matched.get("brand_tag") or DEFAULT_BRAND_TAG).strip()
    cleaned_tag = re.sub(r"[^\w\u0600-\u06FF#]", "", brand_raw)
    if not cleaned_tag:
        cleaned_tag = DEFAULT_BRAND_TAG
    elif not cleaned_tag.startswith("#"):
        cleaned_tag = "#" + cleaned_tag

    return page_name, cleaned_tag


def ensure_brand_hashtag(hashtags: str, brand_tag: str = DEFAULT_BRAND_TAG) -> str:
    tags = [t.strip() for t in (hashtags or "").split() if t.strip()]
    if not any(t.lower() == brand_tag.lower() for t in tags):
        tags.append(brand_tag)
    return " ".join(tags)


def fetch_existing_statuses(supabase_url: str, service_key: str) -> dict[str, dict]:
    resp = requests.get(
        f"{supabase_url}/rest/v1/news_posts",
        params={"select": "id,status,scheduled_time,image_url,fb_post_id,page_name"},
        headers={
            "apikey": service_key,
            "Authorization": f"Bearer {service_key}",
        },
        timeout=30,
    )
    if resp.status_code != 200:
        return {}
    return {row["id"]: row for row in resp.json() if row.get("id")}


def upload_image_to_supabase(
    supabase_url: str,
    service_key: str,
    bucket: str,
    local_path: Path,
    remote_name: str,
) -> str:
    upload_url = f"{supabase_url}/storage/v1/object/{bucket}/{remote_name}"
    headers = {
        "Authorization": f"Bearer {service_key}",
        "apikey": service_key,
        "Content-Type": "image/png",
        "x-upsert": "true",
    }
    resp = requests.post(upload_url, headers=headers, data=local_path.read_bytes(), timeout=30)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Storage upload failed ({remote_name}): {resp.text}")
    return f"{supabase_url}/storage/v1/object/public/{bucket}/{remote_name}"


def sync_posts(posts_data: list[dict] | None = None) -> int:
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    bucket = os.getenv("SUPABASE_BUCKET", "rendered-posts").strip()

    if not supabase_url or not service_key:
        raise RuntimeError(".env mein SUPABASE_URL ya SUPABASE_SERVICE_ROLE_KEY missing hai.")

    if posts_data is None:
        if not POSTS_JSON.exists():
            print(f"[!] {POSTS_JSON} nahi mili.")
            return 0
        posts = json.loads(POSTS_JSON.read_text(encoding="utf-8"))
    else:
        posts = posts_data

    if not posts:
        print("[!] Sync karne ke liye koi post nahi hai.")
        return 0

    pages = load_pages()
    existing_map = fetch_existing_statuses(supabase_url, service_key)
    rest_url = f"{supabase_url}/rest/v1/news_posts?on_conflict=id"
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=minimal",
    }

    next_slot = datetime.now(timezone.utc) + timedelta(minutes=20)
    rows = []

    for idx, post in enumerate(posts, start=1):
        art_id = post.get("id", f"post_{idx}")
        existing_row = existing_map.get(art_id, {})
        page_name, brand_tag = resolve_page_meta(post, pages, fallback_idx=idx - 1)

        default_rendered = RENDERED_DIR / f"{slugify(page_name)}_{art_id}.png"
        img_local = Path(post.get("rendered_post_image") or default_rendered)
        image_url = post.get("image_url") or existing_row.get("image_url") or ""

        if img_local.exists():
            remote_file = f"{slugify(page_name)}_{art_id}.png"
            image_url = upload_image_to_supabase(supabase_url, service_key, bucket, img_local, remote_file)

        sched_str = (
            existing_row.get("scheduled_time")
            or post.get("scheduled_time")
            or next_slot.strftime("%Y-%m-%d %H:%M UTC")
        )
        next_slot += timedelta(minutes=INTERVAL_MINUTES)

        # Agar post pehle se DB mein approved/published hai to uska status reset na karein
        preserved_status = existing_row.get("status") or post.get("status") or "pending_review"
        final_tags = ensure_brand_hashtag(post.get("hashtags", ""), brand_tag=brand_tag)

        rows.append({
            "id": art_id,
            "page_name": page_name,
            "category": post.get("category", "Other"),
            "verification_status": post.get("verification_status", "Verified"),
            "headline_ur": post.get("headline_ur", ""),
            "caption_ur": post.get("urdu_paragraph", ""),
            "hashtags": final_tags,
            "reference_url": post.get("url", ""),
            "image_url": image_url,
            "scheduled_time": sched_str,
            "status": preserved_status,
        })

    resp = requests.post(rest_url, headers=headers, json=rows, timeout=30)
    if resp.status_code not in (200, 201, 204):
        raise RuntimeError(f"Database upsert failed: {resp.text}")

    print(f"[✓] Synced {len(rows)} posts to Supabase ({bucket}).")
    return len(rows)


if __name__ == "__main__":
    sync_posts()