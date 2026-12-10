import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urljoin

import requests
import feedparser
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
}

SEEN_FILE = Path("storage/seen_urls.json")
OUTPUT_FILE = Path("output/raw_articles.json")
PAGES_FILE = Path("config/pages.json")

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


def load_pages() -> list[dict]:
    if PAGES_FILE.exists():
        try:
            data = json.loads(PAGES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception as e:
            print(f"[!] Warning reading {PAGES_FILE}: {e}")
    return DEFAULT_PAGES


def load_seen_urls() -> set:
    if SEEN_FILE.exists():
        return set(json.loads(SEEN_FILE.read_text(encoding="utf-8")))
    return set()


def save_seen_urls(seen: set) -> None:
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEEN_FILE.write_text(json.dumps(list(seen), indent=2), encoding="utf-8")


def fetch_html_static(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.text


def fetch_html_dynamic(url: str) -> str:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent=HEADERS["User-Agent"])
        page.goto(url, wait_until="networkidle", timeout=30000)
        html = page.content()
        browser.close()
        return html


def extract_article_data(url: str, html: str, source_name: str, category: str) -> dict:
    soup = BeautifulSoup(html, "lxml")

    og_title = soup.find("meta", property="og:title")
    h1 = soup.find("h1")
    title = (
        og_title["content"].strip()
        if og_title and og_title.get("content")
        else (h1.get_text(strip=True) if h1 else (soup.title.string.strip() if soup.title else ""))
    )

    og_img = soup.find("meta", property="og:image")
    image_url = og_img["content"].strip() if og_img and og_img.get("content") else None

    pub_meta = (
        soup.find("meta", property="article:published_time")
        or soup.find("meta", attrs={"name": "pubdate"})
        or soup.find("time")
    )
    published_at = None
    if pub_meta:
        published_at = pub_meta.get("content") or pub_meta.get("datetime") or pub_meta.get_text(strip=True)

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    container = soup.find("article") or soup.body
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in (container.find_all("p") if container else [])
        if len(p.get_text(strip=True)) > 45
    ]
    clean_text = "\n\n".join(paragraphs)

    article_id = hashlib.md5(url.encode("utf-8")).hexdigest()[:12]

    return {
        "id": article_id,
        "source": source_name,
        "category": category,
        "url": url,
        "title": title,
        "published_at": published_at or datetime.now(timezone.utc).isoformat(),
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "reference_image": image_url,
        "content": clean_text,
        "word_count": len(clean_text.split()),
    }


def get_candidate_urls(source: dict, limit: int = 15) -> list[str]:
    if source["type"] == "rss":
        raw_feed = fetch_html_static(source["url"])
        feed = feedparser.parse(raw_feed)
        return [entry.link for entry in feed.entries[:limit] if getattr(entry, "link", None)]

    html = fetch_html_dynamic(source["url"]) if source.get("requires_js") else fetch_html_static(source["url"])
    soup = BeautifulSoup(html, "lxml")
    urls = []
    for a in soup.select(source.get("link_selector", "a")):
        href = a.get("href")
        if href:
            full_url = urljoin(source["url"], href)
            if full_url not in urls:
                urls.append(full_url)
        if len(urls) >= limit:
            break
    return urls


def assign_pages_round_robin(articles: list[dict], pages: list[dict]) -> list[dict]:
    total_pages = len(pages)
    for idx, article in enumerate(articles):
        page_cfg = pages[idx % total_pages]
        article["page_name"] = page_cfg.get("page_name", "Khabar Point")
        article["template_bg"] = page_cfg.get("template_bg", "templates/khabar_point_template.jpg")
        article["template_html"] = page_cfg.get("template_html", "templates/post_template_khabar_point.html")
        article["brand_tag"] = page_cfg.get("brand_tag", "#KhabarPoint")
        if page_cfg.get("logo_path"):
            article["logo_path"] = page_cfg.get("logo_path")
    return articles


def run_scraper() -> list[dict]:
    sources = json.loads(Path("config/sources.json").read_text(encoding="utf-8"))
    pages = load_pages()
    seen_urls = load_seen_urls()
    results = []

    for source in sources:
        print(f"[+] Checking source: {source['name']}")
        try:
            urls = get_candidate_urls(source, limit=15)
            print(f"  [i] Candidate URLs found: {len(urls)}")
        except Exception as e:
            print(f"  [!] Failed source {source['name']}: {e}")
            continue

        skipped_seen = 0
        skipped_filter = 0

        for url in urls:
            if url in seen_urls:
                skipped_seen += 1
                continue
            try:
                html = (
                    fetch_html_dynamic(url)
                    if source.get("requires_js")
                    else fetch_html_static(url)
                )
                article = extract_article_data(url, html, source["name"], source["category"])

                if article["word_count"] >= 60 and article["title"]:
                    results.append(article)
                    seen_urls.add(url)
                    print(f"  [✓] Extracted ({article['word_count']}w): {article['title'][:65]}...")
                else:
                    skipped_filter += 1
            except Exception as e:
                print(f"  [x] Error scraping {url}: {e}")

        print(f"  [i] Summary {source['name']}: seen_skipped={skipped_seen}, filtered={skipped_filter}")

    results = assign_pages_round_robin(results, pages)

    save_seen_urls(seen_urls)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    counts: dict[str, int] = {}
    for item in results:
        p_name = item.get("page_name", "Unknown")
        counts[p_name] = counts.get(p_name, 0) + 1
    print(f"\nDone. Total new clean articles saved: {len(results)} | Distribution: {counts}")
    return results


if __name__ == "__main__":
    run_scraper()