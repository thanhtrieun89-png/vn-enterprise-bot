import html
import json
import os
import re
import time
from difflib import SequenceMatcher
from typing import Any, Dict, List

import feedparser
import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID", "")

STATE_FILE = "news_state.json"
MIN_IMPORTANCE_SCORE = 6
MAX_ITEMS_PER_POST = 8
TITLE_SIMILARITY_THRESHOLD = 0.72
GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-2.5-flash-lite"

SECTOR_FEEDS: Dict[str, List[Dict[str, str]]] = {
    "Doanh nghiệp niêm yết & Chứng khoán": [
        {"name": "Vietstock Tin mới", "url": "https://vietstock.vn/rss/tin-moi-nhat.rss"},
        {"name": "Vietstock Cổ phiếu", "url": "https://vietstock.vn/rss/co-phieu.rss"},
        {"name": "Vietstock Doanh nghiệp", "url": "https://vietstock.vn/rss/doanh-nghiep.rss"},
        {"name": "CafeF Chứng khoán", "url": "https://cafef.vn/thi-truong-chung-khoan.rss"},
        {"name": "CafeF Doanh nghiệp", "url": "https://cafef.vn/doanh-nghiep.rss"},
        {"name": "VnEconomy Doanh nghiệp", "url": "https://vneconomy.vn/doanh-nghiep.rss"},
        {"name": "VnEconomy Chứng khoán", "url": "https://vneconomy.vn/chung-khoan.rss"},
    ],
    "Tài chính - Ngân hàng": [
        {"name": "Vietstock Tài chính", "url": "https://vietstock.vn/rss/tai-chinh.rss"},
        {"name": "CafeF Tài chính - Ngân hàng", "url": "https://cafef.vn/tai-chinh-ngan-hang.rss"},
        {"name": "VnEconomy Tài chính", "url": "https://vneconomy.vn/tai-chinh.rss"},
        {"name": "Báo Đầu tư Ngân hàng", "url": "https://baodautu.vn/ngan-hang.rss"},
        {"name": "Báo Đầu tư Tài chính - Chứng khoán", "url": "https://baodautu.vn/tai-chinh-chung-khoan.rss"},
    ],
    "Đầu tư - Dự án - Bất động sản - Kinh doanh": [
        {"name": "VnExpress Kinh doanh", "url": "https://vnexpress.net/rss/kinh-doanh.rss"},
        {"name": "Báo Đầu tư Doanh nghiệp", "url": "https://baodautu.vn/doanh-nghiep.rss"},
        {"name": "Báo Đầu tư Đầu tư", "url": "https://baodautu.vn/dau-tu.rss"},
        {"name": "CafeF Bất động sản", "url": "https://cafef.vn/bat-dong-san.rss"},
        {"name": "VnEconomy Địa ốc", "url": "https://vneconomy.vn/dia-oc.rss"},
        {"name": "Thanh Niên Kinh tế", "url": "https://thanhnien.vn/rss/kinh-te.rss"},
        {"name": "Tuổi Trẻ Kinh doanh", "url": "https://tuoitre.vn/rss/kinh-doanh.rss"},
    ],
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


class CuratedNewsItem(BaseModel):
    hashtag: str = Field(
        description=(
            "Gắn mã cổ phiếu / tên doanh nghiệp viết liền không dấu, nếu bài liên quan nhiều mã/tổ chức "
            "thì nối bằng dấu / (ví dụ: #GEL/VSC/PXL, #PGB/LPB, #TIN, #PLX/PCC, #TCB). Không có khoảng trắng."
        )
    )
    headline: str = Field(
        description="Tiêu đề tiếng Việt ngắn gọn, rõ sự kiện/con số chính, không kèm tên báo đầu câu."
    )
    summary: str = Field(
        description=(
            "Tóm tắt sạch sẽ 2-3 câu hoàn chỉnh, có dấu chấm câu đầy đủ, nêu rõ diễn biến, con số/mốc thời gian "
            "và ý nghĩa với doanh nghiệp/thị trường. Tuyệt đối không có mã HTML, tag, hay câu bị cắt lửng."
        )
    )
    importance_score: int = Field(
        description="Điểm mức độ quan trọng từ 1 đến 10 cho tin doanh nghiệp/chứng khoán/dự án/nhân sự/tài chính Việt Nam."
    )
    is_vietnam_business: bool = Field(
        description="True nếu là tin doanh nghiệp, cổ phiếu, dự án, nhân sự, tài chính hoặc kinh tế Việt Nam; False nếu là tin thuần quốc tế."
    )
    is_duplicate_event: bool = Field(
        description="True nếu trùng sự kiện với tin khác đã chọn trong cùng đợt."
    )
    url: str = Field(description="Giữ nguyên chính xác URL gốc của bài viết.")


class CuratedBatch(BaseModel):
    items: List[CuratedNewsItem]


def load_state(filepath: str = STATE_FILE) -> Dict[str, List[str]]:
    if not os.path.exists(filepath):
        return {"urls": [], "titles": []}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {
                "urls": data.get("urls", []),
                "titles": data.get("titles", []),
            }
    except Exception:
        return {"urls": [], "titles": []}


def save_state(state: Dict[str, List[str]], filepath: str = STATE_FILE) -> None:
    trimmed = {
        "urls": state["urls"][-4000:],
        "titles": state["titles"][-2000:],
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, ensure_ascii=False, indent=2)


def normalize_title(title: str) -> str:
    return re.sub(r"[^\w\s]", "", title.lower()).strip()


def is_similar_title(title: str, existing_titles: List[str], threshold: float = TITLE_SIMILARITY_THRESHOLD) -> bool:
    norm_new = normalize_title(title)
    for old in existing_titles[-500:]:
        if SequenceMatcher(None, norm_new, normalize_title(old)).ratio() >= threshold:
            return True
    return False


def clean_text(raw: str) -> str:
    text = BeautifulSoup(raw or "", "html.parser").get_text(" ", strip=True)
    text = re.sub(r"\b(span|data|path|node|svg|rect|circle)\b(?:\s+\w+){2,}", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_snippet(url: str, timeout: int = 8) -> str:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for bad in soup(["script", "style", "noscript", "svg"]):
            bad.decompose()
        paragraphs = [clean_text(p.get_text(" ", strip=True)) for p in soup.find_all("p")]
        clean_p = [p for p in paragraphs if len(p) > 45][:4]
        return " ".join(clean_p)[:900]
    except Exception:
        return ""


def parse_feed_with_headers(url: str, timeout: int = 10):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        return feedparser.parse(resp.content)
    except Exception:
        return feedparser.parse(url)


def collect_vn_articles(state: Dict[str, List[str]], limit_per_feed: int = 10) -> List[Dict[str, Any]]:
    seen_urls = set(state["urls"])
    seen_titles = list(state["titles"])
    collected: List[Dict[str, Any]] = []

    for sector, feeds in SECTOR_FEEDS.items():
        for feed in feeds:
            try:
                parsed = parse_feed_with_headers(feed["url"])
                if not parsed.entries:
                    print(f"[WARN] Không lấy được entry từ RSS: {feed['name']} ({feed['url']})")
                    continue

                for entry in parsed.entries[:limit_per_feed]:
                    url = (entry.get("link") or "").strip()
                    title = clean_text(entry.get("title") or "")
                    if not url or not title:
                        continue

                    if url in seen_urls or is_similar_title(title, seen_titles):
                        continue

                    summary_raw = clean_text(entry.get("summary") or entry.get("description") or "")
                    extra = fetch_snippet(url) if len(summary_raw) < 140 else ""
                    content = f"{summary_raw} {extra}".strip()[:1000]

                    collected.append({
                        "sector": sector,
                        "source_name": feed["name"],
                        "title": title,
                        "url": url,
                        "content": content,
                    })
                    seen_urls.add(url)
                    seen_titles.append(title)
            except Exception as e:
                print(f"[WARN] Lỗi đọc RSS {feed['name']}: {e}")

    return collected


def filter_score_and_summarize(articles: List[Dict[str, Any]]) -> List[CuratedNewsItem]:
    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""Bạn là biên tập viên bản tin doanh nghiệp niêm yết & thị trường vốn Việt Nam.
Hãy chọn lọc và biên tập các tin tức doanh nghiệp Việt Nam từ danh sách dưới đây.

Quy tắc biên tập:
1. Chỉ chọn tin liên quan trực tiếp đến doanh nghiệp Việt Nam, cổ phiếu niêm yết/UPCoM, dự án đầu tư, M&A, thoái vốn, giao dịch cổ phiếu/nhân sự lãnh đạo, ngân hàng/tài chính hoặc chính sách kinh tế trong nước. Loại bỏ tin thuần quốc tế.
2. Khử trùng lặp sự kiện: Nếu nhiều bài cùng nói về một sự kiện, chỉ giữ 1 tin rõ ràng, đầy đủ số liệu nhất.
3. Chấm điểm `importance_score` (1-10): ưu tiên cao cho dự án lớn, M&A/thoái vốn, kết quả kinh doanh/cổ tức, giao dịch nội bộ/nhân sự cấp cao, biến động doanh nghiệp/ngành.
4. Định dạng `hashtag`: viết liền không dấu, dùng mã CK hoặc tên doanh nghiệp/tổ chức; nếu liên quan nhiều mã/bên thì nối bằng dấu `/` (ví dụ: `#GEL/VSC/PXL`, `#PGB/LPB`, `#TIN`, `#PLX/PCC`).
5. `headline` và `summary`: viết tiếng Việt chuẩn xác, có dấu câu hoàn chỉnh, không cắt lửng câu, không có rác HTML/ký tự lạ.

Danh sách bài viết đầu vào:
{json.dumps(articles[:50], ensure_ascii=False, indent=2)}
"""

    models_to_try = [GEMINI_MODEL, FALLBACK_MODEL]
    response = None
    last_err = None

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=CuratedBatch,
                    ),
                )
                break
            except ServerError as e:
                last_err = e
                wait_sec = 4 * (attempt + 1)
                print(f"[WARN] Model {model_name} gặp lỗi 503 (lần {attempt + 1}/3), thử lại sau {wait_sec}s...")
                time.sleep(wait_sec)
        if response is not None:
            break

    if response is None:
        raise last_err

    batch = CuratedBatch.model_validate_json(response.text)

    qualified = [
        item for item in batch.items
        if item.is_vietnam_business
        and not item.is_duplicate_event
        and item.importance_score >= MIN_IMPORTANCE_SCORE
    ]
    qualified.sort(key=lambda x: x.importance_score, reverse=True)
    return qualified[:MAX_ITEMS_PER_POST]


def sanitize_hashtag(raw_tag: str) -> str:
    parts = [re.sub(r"[^\w]", "", p.strip(), flags=re.UNICODE) for p in raw_tag.replace("#", "").split("/")]
    parts = [p for p in parts if p]
    return "#" + "/".join(parts) if parts else "#DNNY"


def ensure_complete_summary(text: str) -> str:
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    if cleaned[-1] not in ".!?…":
        cleaned += "."
    return cleaned


def format_telegram_message(items: List[CuratedNewsItem]) -> str:
    blocks = [
        "<b>TP_DNNY _Tin nhanh 247:</b>\n<b>Doanh Nghiệp_Tin nhanh 247:</b>"
    ]

    for item in items:
        hashtag = html.escape(sanitize_hashtag(item.hashtag))
        headline = html.escape(clean_text(item.headline))
        summary = html.escape(ensure_complete_summary(item.summary))
        safe_url = html.escape(item.url.strip(), quote=True)

        block = (
            f"<b>{hashtag}: {headline}</b>\n"
            f"{summary}\n"
            f'<a href="{safe_url}">Xem thêm</a>'
        )
        blocks.append(block)

    return "\n\n".join(blocks)


def send_to_telegram(message_html: str) -> bool:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHANNEL_ID,
        "text": message_html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        data = resp.json()
        if not data.get("ok"):
            print(f"[ERROR] Telegram trả lỗi: {data}")
            return False
        return True
    except Exception as e:
        print(f"[ERROR] Lỗi gửi Telegram: {e}")
        return False


def run_pipeline() -> None:
    if not all([GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHANNEL_ID]):
        raise ValueError("Thiếu biến môi trường GEMINI_API_KEY, TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHANNEL_ID.")

    state = load_state()
    raw_articles = collect_vn_articles(state)
    if not raw_articles:
        print("[INFO] Không có bài mới chưa xử lý.")
        return

    curated_items = filter_score_and_summarize(raw_articles)

    for art in raw_articles:
        if art["url"] not in state["urls"]:
            state["urls"].append(art["url"])
        if art["title"] not in state["titles"]:
            state["titles"].append(art["title"])

    if not curated_items:
        print(f"[INFO] Không có tin doanh nghiệp VN nào đạt ngưỡng >= {MIN_IMPORTANCE_SCORE}/10.")
        save_state(state)
        return

    message = format_telegram_message(curated_items)
    if send_to_telegram(message):
        print(f"[SUCCESS] Đã gửi {len(curated_items)} tin doanh nghiệp VN lên Telegram!")
        save_state(state)


if __name__ == "__main__":
    run_pipeline()
