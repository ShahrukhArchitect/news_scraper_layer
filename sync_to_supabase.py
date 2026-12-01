import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()

POSTS_JSON = Path("output/classified_urdu_posts.json")
RENDERED_DIR = Path("output/rendered_posts")
INTERVAL_MINUTES = 45
FIXED_BRAND_TAG = "#KhabarPoint"


def ensure_brand_hashtag(hashtags: str) -> str:
    tags = [t.strip() for t in (hashtags or "").split() if t.strip()]
    if not any(t.lower() == FIXED_BRAND_TAG.lower() for t in tags):
        tags.append(FIXED_BRAND_TAG)
    return " ".join(tags)


def fetch_existing_statuses(supabase_url: str, service_key: str) -> dict[str, dict]:
    resp = requests.get(
        f"{supabase_url}/rest/v1/news_posts",
        params={"select": "id,status,scheduled_time,image_url,fb_post_id"},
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

        img_local = Path(post.get("rendered_post_image") or (RENDERED_DIR / f"{art_id}.png"))
        image_url = post.get("image_url") or existing_row.get("image_url") or ""

        if img_local.exists():
            remote_file = f"{art_id}.png"
            image_url = upload_image_to_supabase(supabase_url, service_key, bucket, img_local, remote_file)

        sched_str = (
            existing_row.get("scheduled_time")
            or post.get("scheduled_time")
            or next_slot.strftime("%Y-%m-%d %H:%M UTC")
        )
        next_slot += timedelta(minutes=INTERVAL_MINUTES)

        # Agar post pehle se DB mein approved/published hai to uska status reset na karein
        preserved_status = existing_row.get("status") or post.get("status") or "pending_review"
        final_tags = ensure_brand_hashtag(post.get("hashtags", ""))

        rows.append({
            "id": art_id,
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