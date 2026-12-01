import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
import requests

load_dotenv()

PKT = ZoneInfo("Asia/Karachi")
GRAPH_API_VERSION = "v21.0"
SCHEDULED_LOG = Path("output/scheduled_log.json")
REQUEST_TIMEOUT = 30

# Daily fixed PKT slots: 7am, 10am, 1pm, 4pm, 7pm
DAILY_SLOTS = [
    (7, 0),
    (10, 0),
    (13, 0),
    (16, 0),
    (19, 0),
]
MAX_SCHEDULE_PER_RUN = 5
MIN_LEAD_MINUTES = 20
LOOKAHEAD_DAYS = 14

FIXED_BRAND_TAG = "#KhabarPoint"
DISCLAIMER_LINE = (
    "Disclaimer: This post is only published for educational and informational purposes. "
    "All rights and credits belong to the respective original news sources."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fb_scheduler")


def parse_dt(value: str | None) -> datetime:
    if not value:
        return datetime.max.replace(tzinfo=PKT)
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=PKT)
        return dt.astimezone(PKT)
    except ValueError:
        return datetime.max.replace(tzinfo=PKT)


def get_supabase_config() -> tuple[str, dict]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("SUPABASE_URL ya SUPABASE_SERVICE_ROLE_KEY .env mein missing hai.")
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    return url, headers


def get_fb_config() -> tuple[str, str]:
    page_id = os.getenv("FB_PAGE_ID", "").strip()
    access_token = os.getenv("FB_PAGE_ACCESS_TOKEN", "").strip()
    if not page_id or not access_token:
        raise RuntimeError("FB_PAGE_ID ya FB_PAGE_ACCESS_TOKEN .env mein missing hai.")
    return page_id, access_token


def fetch_all_posts(base_url: str, headers: dict) -> list[dict]:
    resp = requests.get(
        f"{base_url}/rest/v1/news_posts",
        params={"select": "*", "order": "created_at.asc"},
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def update_post(base_url: str, headers: dict, post_id: str, payload: dict) -> None:
    resp = requests.patch(
        f"{base_url}/rest/v1/news_posts",
        params={"id": f"eq.{post_id}"},
        headers={**headers, "Prefer": "return=minimal"},
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()


def delete_post(base_url: str, headers: dict, post_id: str) -> None:
    resp = requests.delete(
        f"{base_url}/rest/v1/news_posts",
        params={"id": f"eq.{post_id}"},
        headers={**headers, "Prefer": "return=minimal"},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()


def build_fb_caption(post: dict) -> str:
    para = (post.get("caption_ur") or "").strip()
    raw_tags = (post.get("hashtags") or "").strip()
    tags = [t.strip() for t in raw_tags.split() if t.strip()]
    if not any(t.lower() == FIXED_BRAND_TAG.lower() for t in tags):
        tags.append(FIXED_BRAND_TAG)
    final_tags = " ".join(tags)
    parts = [p for p in (para, DISCLAIMER_LINE, final_tags) if p]
    return "\n\n".join(parts)


def get_available_slots(
    active_posts: list[dict],
    now_pkt: datetime,
    ignore_post_id: str | None = None,
) -> list[datetime]:
    taken_keys: set[str] = set()
    for p in active_posts:
        if ignore_post_id and str(p.get("id")) == str(ignore_post_id):
            continue
        st = (p.get("status") or "").strip().lower()
        sched_raw = (p.get("scheduled_time") or "").strip()
        if st in ("scheduled", "published") and sched_raw:
            dt = parse_dt(sched_raw)
            if dt != datetime.max.replace(tzinfo=PKT):
                taken_keys.add(dt.strftime("%Y-%m-%d %H:%M"))

    cutoff = now_pkt + timedelta(minutes=MIN_LEAD_MINUTES)
    base_day = now_pkt.replace(hour=0, minute=0, second=0, microsecond=0)
    available: list[datetime] = []

    for day_offset in range(LOOKAHEAD_DAYS + 1):
        day_dt = base_day + timedelta(days=day_offset)
        for hr, mn in DAILY_SLOTS:
            slot_dt = day_dt.replace(hour=hr, minute=mn, second=0, microsecond=0)
            key = slot_dt.strftime("%Y-%m-%d %H:%M")
            if slot_dt >= cutoff and key not in taken_keys:
                available.append(slot_dt)

    return available


def schedule_on_facebook(
    image_url: str,
    caption: str,
    slot_dt: datetime,
    page_id: str,
    access_token: str,
) -> str:
    url = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{page_id}/photos"
    unix_ts = int(slot_dt.timestamp())
    payload = {
        "url": image_url,
        "caption": caption,
        "published": "false",
        "scheduled_publish_time": str(unix_ts),
        "access_token": access_token,
    }
    resp = requests.post(url, data=payload, timeout=REQUEST_TIMEOUT)
    try:
        data = resp.json()
    except ValueError as exc:
        raise RuntimeError(f"FB invalid JSON response (HTTP {resp.status_code}): {resp.text[:200]}") from exc

    if resp.status_code != 200 or "error" in data:
        raise RuntimeError(f"FB Graph API error: {data}")

    fb_id = data.get("id") or data.get("post_id")
    if not fb_id:
        raise RuntimeError(f"FB response missing post ID: {data}")
    return str(fb_id)


def save_local_log(entry: dict) -> None:
    SCHEDULED_LOG.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if SCHEDULED_LOG.exists():
        try:
            existing = json.loads(SCHEDULED_LOG.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[str(entry["id"])] = entry
    SCHEDULED_LOG.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def schedule_single_post(post_id: str) -> dict:
    base_url, sb_headers = get_supabase_config()
    page_id, access_token = get_fb_config()
    now_pkt = datetime.now(PKT)

    posts = fetch_all_posts(base_url, sb_headers)
    post = next((p for p in posts if str(p.get("id")) == str(post_id)), None)
    if not post:
        raise RuntimeError(f"Post '{post_id}' DB mein nahi mili.")

    if post.get("fb_post_id") and (post.get("status") or "").strip().lower() == "scheduled":
        return {
            "ok": True,
            "id": post["id"],
            "fb_post_id": post["fb_post_id"],
            "scheduled_time": post.get("scheduled_time", ""),
        }

    img_url = (post.get("image_url") or "").strip()
    if not img_url:
        raise RuntimeError(f"Post '{post_id}' ka image_url khali hai.")

    available_slots = get_available_slots(posts, now_pkt, ignore_post_id=str(post_id))
    if not available_slots:
        raise RuntimeError(f"Aage ke {LOOKAHEAD_DAYS} dinon mein koi free slot nahi mila.")

    slot_dt = available_slots[0]
    slot_label = slot_dt.strftime("%Y-%m-%d %H:%M PKT")
    caption = build_fb_caption(post)

    if not post.get("approved_at"):
        update_post(
            base_url,
            sb_headers,
            post["id"],
            {
                "status": "approved",
                "approved_at": now_pkt.isoformat(),
            },
        )

    fb_id = schedule_on_facebook(img_url, caption, slot_dt, page_id, access_token)
    update_post(
        base_url,
        sb_headers,
        post["id"],
        {
            "status": "scheduled",
            "scheduled_time": slot_label,
            "fb_post_id": fb_id,
        },
    )
    save_local_log(
        {
            "id": post["id"],
            "fb_post_id": fb_id,
            "scheduled_time": slot_label,
            "source_mode": "instant_approve",
            "image_url": img_url,
        }
    )
    logger.info("[INSTANT-SCHEDULED] %s -> %s (FB ID: %s)", post["id"], slot_label, fb_id)
    return {
        "ok": True,
        "id": post["id"],
        "fb_post_id": fb_id,
        "scheduled_time": slot_label,
    }


def select_candidates(active_posts: list[dict]) -> list[tuple[dict, str]]:
    unassigned = [p for p in active_posts if not p.get("fb_post_id")]

    approved_posts = [
        p for p in unassigned
        if (p.get("status") or "").strip().lower() == "approved"
    ]
    approved_posts.sort(
        key=lambda p: (parse_dt(p.get("approved_at")), parse_dt(p.get("created_at")))
    )

    if approved_posts:
        return [(p, "approved") for p in approved_posts[:MAX_SCHEDULE_PER_RUN]]

    pending_posts = [
        p for p in unassigned
        if (p.get("status") or "pending_review").strip().lower() == "pending_review"
    ]
    pending_posts.sort(key=lambda p: parse_dt(p.get("created_at")))
    return [(p, "auto_approved") for p in pending_posts[:MAX_SCHEDULE_PER_RUN]]


def process_queue() -> None:
    base_url, sb_headers = get_supabase_config()
    page_id, access_token = get_fb_config()
    now_pkt = datetime.now(PKT)

    posts = fetch_all_posts(base_url, sb_headers)

    active_posts: list[dict] = []
    for p in posts:
        if (p.get("status") or "").strip().lower() == "rejected":
            delete_post(base_url, sb_headers, p["id"])
            logger.info("[REJECTED/DELETED] %s", p["id"])
        else:
            active_posts.append(p)

    candidates = select_candidates(active_posts)
    if not candidates:
        logger.info("[IDLE] Koi approved ya pending post schedule karne ke liye nahi mili.")
        return

    available_slots = get_available_slots(active_posts, now_pkt)
    if not available_slots:
        logger.warning("[NO_SLOTS] Aage ke %d dinon mein koi free slot nahi mila.", LOOKAHEAD_DAYS)
        return

    scheduled_count = 0
    for post, source_mode in candidates:
        if scheduled_count >= MAX_SCHEDULE_PER_RUN or not available_slots:
            break

        img_url = (post.get("image_url") or "").strip()
        if not img_url:
            logger.warning("[SKIP] %s: image_url khali hai.", post["id"])
            continue

        slot_dt = available_slots.pop(0)
        slot_label = slot_dt.strftime("%Y-%m-%d %H:%M PKT")
        caption = build_fb_caption(post)

        if source_mode == "auto_approved" and not post.get("approved_at"):
            update_post(
                base_url,
                sb_headers,
                post["id"],
                {
                    "status": "approved",
                    "approved_at": now_pkt.isoformat(),
                },
            )
            logger.info("[AUTO-APPROVED] %s", post["id"])

        try:
            fb_id = schedule_on_facebook(img_url, caption, slot_dt, page_id, access_token)
        except Exception as exc:
            logger.error("[ERROR] %s (%s) schedule failed for %s: %s", post["id"], source_mode, slot_label, exc)
            continue

        try:
            update_post(
                base_url,
                sb_headers,
                post["id"],
                {
                    "status": "scheduled",
                    "scheduled_time": slot_label,
                    "fb_post_id": fb_id,
                },
            )
        except Exception as exc:
            logger.error("[DB_SYNC_ERROR] %s scheduled on FB (%s), lekin DB update fail hua: %s", post["id"], fb_id, exc)
            continue

        save_local_log(
            {
                "id": post["id"],
                "fb_post_id": fb_id,
                "scheduled_time": slot_label,
                "source_mode": source_mode,
                "image_url": img_url,
            }
        )
        scheduled_count += 1
        logger.info("[SCHEDULED %d/%d] %s -> %s (FB ID: %s)", scheduled_count, MAX_SCHEDULE_PER_RUN, post["id"], slot_label, fb_id)

    logger.info("Done. Total %d post(s) scheduled (cap: %d).", scheduled_count, MAX_SCHEDULE_PER_RUN)


if __name__ == "__main__":
    process_queue()