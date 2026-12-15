import html
import json
import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List

import feedparser
import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID", "")

STATE_FILE = "news_state.json"
MIN_IMPORTANCE_SCORE = 6
MAX_ITEMS_PER_POST = 7
TITLE_SIMILARITY_THRESHOLD = 0.72
GEMINI_MODEL = "gemini-3.5-flash-lite"

SECTOR_FEEDS: Dict[str, List[Dict[str, str]]] = {
    "Tài chính - Ngân hàng - Chứng khoán": [
        {"name": "CafeF Chứng khoán", "url": "https://cafef.vn/thi-truong-chung-khoan.rss"},
        {"name": "CafeF Tài chính - Ngân hàng", "url": "https://cafef.vn/tai-chinh-ngan-hang.rss"},
        {"name": "VnEconomy Tài chính", "url": "https://vneconomy.vn/tai-chinh.rss"},
        {"name": "Báo Đầu tư Tài chính - Chứng khoán", "url": "https://baodautu.vn/tai-chinh-chung-khoan.rss"},
        {"name": "Báo Đầu tư Ngân hàng", "url": "https://baodautu.vn/ngan-hang.rss"},
        {"name": "VietNamNet Kinh doanh", "url": "https://vietnamnet.vn/rss/kinh-doanh.rss"},
    ],
    "Doanh nghiệp & Sản xuất - Công nghiệp": [
        {"name": "CafeF Doanh nghiệp", "url": "https://cafef.vn/doanh-nghiep.rss"},
        {"name": "VnExpress Kinh doanh", "url": "https://vnexpress.net/rss/kinh-doanh.rss"},
        {"name": "VnEconomy Doanh nghiệp", "url": "https://vneconomy.vn/doanh-nghiep.rss"},
        {"name": "Báo Đầu tư Doanh nghiệp", "url": "https://baodautu.vn/doanh-nghiep.rss"},
        {"name": "Thanh Niên Kinh tế", "url": "https://thanhnien.vn/rss/kinh-te.rss"},
        {"name": "Tuổi Trẻ Kinh doanh", "url": "https://tuoitre.vn/rss/kinh-doanh.rss"},
    ],
    "Bất động sản - Xây dựng - Hạ tầng": [
        {"name": "CafeF Bất động sản", "url": "https://cafef.vn/bat-dong-san.rss"},
        {"name": "VnEconomy Địa ốc", "url": "https://vneconomy.vn/dia-oc.rss"},
        {"name": "Báo Đầu tư Bất động sản", "url": "https://baodautu.vn/bat-dong-san.rss"},
        {"name": "VnExpress Bất động sản", "url": "https://vnexpress.net/rss/bat-dong-san.rss"},
    ],
    "Công nghệ - Viễn thông - Chuyển đổi số": [
        {"name": "VnExpress Số hóa", "url": "https://vnexpress.net/rss/so-hoa.rss"},
        {"name": "VnEconomy Kinh tế số", "url": "https://vneconomy.vn/kinh-te-so.rss"},
        {"name": "VietNamNet Công nghệ", "url": "https://vietnamnet.vn/rss/cong-nghe.rss"},
        {"name": "Báo Đầu tư Công nghệ", "url": "https://baodautu.vn/cong-nghe.rss"},
    ],
    "Thị trường - Xuất nhập khẩu - Vĩ mô VN": [
        {"name": "CafeF Vĩ mô - Đầu tư", "url": "https://cafef.vn/vi-mo-dau-tu.rss"},
        {"name": "VnEconomy Thị trường", "url": "https://vneconomy.vn/thi-truong.rss"},
        {"name": "Báo Đầu tư Đầu tư", "url": "https://baodautu.vn/dau-tu.rss"},
        {"name": "Báo Đầu tư Chính sách", "url": "https://baodautu.vn/chinh-sach.rss"},
    ],
}


class CuratedNewsItem(BaseModel):
    hashtag: str = Field(
        description="Hashtag viết liền không dấu, ưu tiên mã CK nếu niêm yết (vd: #SSI, #MSR, #FPT) hoặc tên doanh nghiệp/tổ chức (vd: #VinFast, #NHNN)."
    )
    sector: str = Field(description="Nhóm ngành chính của tin tức.")
    headline: str = Field(description="Tiêu đề tiếng Việt ngắn gọn, súc tích, nêu rõ doanh nghiệp và sự kiện chính.")
    summary: str = Field(
        description="Tóm tắt đúng 2-3 câu súc tích: chuyện gì xảy ra, con số/mốc thời gian chính, và tác động tới doanh nghiệp/dòng vốn/chuỗi cung ứng/chính sách tại Việt Nam."
    )
    importance_score: int = Field(
        description="Điểm mức độ quan trọng từ 1 đến 10. Chấm >= 6 cho tin có tác động/thông tin đáng chú ý tới doanh nghiệp Việt Nam; tin vặt, tin PR hoặc tin thuần quốc tế chấm <= 4."
    )
    is_vietnam_business: bool = Field(
        description="True nếu bài viết liên quan trực tiếp đến doanh nghiệp, thị trường, dòng vốn hoặc chính sách kinh tế tại Việt Nam; False nếu là tin thuần quốc tế."
    )
    is_duplicate_event: bool = Field(
        description="True nếu bài này trùng sự kiện với một bài khác đã chọn trong danh sách."
    )
    source_name: str = Field(description="Tên báo/nguồn tin gốc.")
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
        "urls": state["urls"][-3500:],
        "titles": state["titles"][-1500:],
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, ensure_ascii=False, indent=2)


def normalize_title(title: str) -> str:
    return re.sub(r"[^\w\s]", "", title.lower()).strip()


def is_similar_title(title: str, existing_titles: List[str], threshold: float = TITLE_SIMILARITY_THRESHOLD) -> bool:
    norm_new = normalize_title(title)
    for old in existing_titles[-400:]:
        if SequenceMatcher(None, norm_new, normalize_title(old)).ratio() >= threshold:
            return True
    return False


def fetch_snippet(url: str, timeout: int = 8) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; VNBusinessBot/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        clean_p = [p for p in paragraphs if len(p) > 50][:4]
        return " ".join(clean_p)[:850]
    except Exception:
        return ""


def collect_vn_articles(state: Dict[str, List[str]], limit_per_feed: int = 8) -> List[Dict[str, Any]]:
    seen_urls = set(state["urls"])
    seen_titles = list(state["titles"])
    collected: List[Dict[str, Any]] = []

    for sector, feeds in SECTOR_FEEDS.items():
        for feed in feeds:
            try:
                parsed = feedparser.parse(feed["url"])
                if getattr(parsed, "bozo", False) and not parsed.entries:
                    print(f"[WARN] Feed RSS có thể không hợp lệ hoặc không có bài: {feed['name']} ({feed['url']})")
                    continue

                for entry in parsed.entries[:limit_per_feed]:
                    url = (entry.get("link") or "").strip()
                    title = (entry.get("title") or "").strip()
                    if not url or not title:
                        continue

                    if url in seen_urls or is_similar_title(title, seen_titles):
                        continue

                    summary_raw = BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(" ", strip=True)
                    extra = fetch_snippet(url) if len(summary_raw) < 120 else ""
                    content = f"{summary_raw} {extra}".strip()[:950]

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

    prompt = f"""Bạn là biên tập viên bản tin doanh nghiệp Việt Nam chuyên nghiệp.
Dưới đây là danh sách bài báo thu thập từ các báo kinh tế Việt Nam theo nhóm ngành.

Nhiệm vụ của bạn:
1. CHỈ LẤY TIN DOANH NGHIỆP VIỆT NAM: Đánh dấu `is_vietnam_business = true` chỉ khi bài viết liên quan trực tiếp đến doanh nghiệp Việt Nam, doanh nghiệp FDI hoạt động tại Việt Nam, thị trường vốn/chứng khoán Việt Nam hoặc chính sách ảnh hưởng trực tiếp tới ngành nghề trong nước. Loại bỏ hoàn toàn tin thuần quốc tế (`is_vietnam_business = false`).
2. KHỬ TRÙNG LẶP SỰ KIỆN: Nếu nhiều báo đưa cùng một sự kiện, chỉ giữ 1 bài đầy đủ số liệu nhất, các bài trùng đánh dấu `is_duplicate_event = true`.
3. CHẤM ĐIỂM QUAN TRỌNG (1-10):
   - 8-10: M&A, BCTC/lợi nhuận đột biến, tăng vốn/phát hành, dự án lớn, dịch chuyển chuỗi cung ứng, chính sách/thuế/lãi suất tác động mạnh tới doanh nghiệp.
   - 6-7: Hợp tác chiến lược, mở rộng sản phẩm/thị trường, kế hoạch kinh doanh, chuyển động đáng chú ý của doanh nghiệp/ngành.
   - 1-5: Tin PR quảng cáo sản phẩm nhỏ lẻ, tin đồn thiếu căn cứ.
4. TÓM TẮT CHUẨN HÓA: Viết 2-3 câu súc tích, rõ sự kiện, con số/mốc thời gian và ý nghĩa tác động. Giữ nguyên chính xác `url` và `source_name`.

Danh sách bài viết đầu vào:
{json.dumps(articles[:40], ensure_ascii=False, indent=2)}
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=CuratedBatch,
        ),
    )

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
    cleaned = re.sub(r"[^\w]", "", raw_tag.replace("#", ""), flags=re.UNICODE)
    return f"#{cleaned}" if cleaned else "#DOANHNGHIEP"


def format_telegram_message(items: List[CuratedNewsItem]) -> str:
    blocks = ["<b>Doanh Nghiệp_Tin nhanh 247:</b>"]

    for item in items:
        hashtag = html.escape(sanitize_hashtag(item.hashtag))
        headline = html.escape(item.headline.strip())
        summary = html.escape(item.summary.strip())
        source_name = html.escape(item.source_name.strip())
        safe_url = html.escape(item.url.strip(), quote=True)

        block = (
            f"<b>{hashtag}: {headline}</b>\n"
            f"{summary}\n"
            f'<a href="{safe_url}">Xem thêm ({source_name})</a>'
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
    run_pipeline()import html
import json
import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List

import feedparser
import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID", "")

STATE_FILE = "news_state.json"
MIN_IMPORTANCE_SCORE = 7
MAX_ITEMS_PER_POST = 5
TITLE_SIMILARITY_THRESHOLD = 0.72

SECTOR_FEEDS: Dict[str, List[Dict[str, str]]] = {
    "Tài chính - Ngân hàng - Chứng khoán": [
        {"name": "CafeF Chứng khoán", "url": "https://cafef.vn/thi-truong-chung-khoan.rss"},
        {"name": "CafeF Tài chính - Ngân hàng", "url": "https://cafef.vn/tai-chinh-ngan-hang.rss"},
        {"name": "VnEconomy Tài chính", "url": "https://vneconomy.vn/tai-chinh.rss"},
    ],
    "Doanh nghiệp & Sản xuất - Công nghiệp": [
        {"name": "CafeF Doanh nghiệp", "url": "https://cafef.vn/doanh-nghiep.rss"},
        {"name": "VnExpress Kinh doanh", "url": "https://vnexpress.net/rss/kinh-doanh.rss"},
        {"name": "VnEconomy Doanh nghiệp", "url": "https://vneconomy.vn/doanh-nghiep.rss"},
    ],
    "Bất động sản - Xây dựng - Hạ tầng": [
        {"name": "CafeF Bất động sản", "url": "https://cafef.vn/bat-dong-san.rss"},
        {"name": "VnEconomy Địa ốc", "url": "https://vneconomy.vn/dia-oc.rss"},
    ],
    "Công nghệ - Viễn thông - Chuyển đổi số": [
        {"name": "VnExpress Số hóa", "url": "https://vnexpress.net/rss/so-hoa.rss"},
        {"name": "VnEconomy Kinh tế số", "url": "https://vneconomy.vn/kinh-te-so.rss"},
    ],
    "Thị trường - Xuất nhập khẩu - Vĩ mô VN": [
        {"name": "CafeF Vĩ mô - Đầu tư", "url": "https://cafef.vn/vi-mo-dau-tu.rss"},
        {"name": "VnEconomy Thị trường", "url": "https://vneconomy.vn/thi-truong.rss"},
    ],
}


class CuratedNewsItem(BaseModel):
    hashtag: str = Field(
        description="Hashtag viết liền không dấu, ưu tiên mã CK nếu niêm yết (vd: #SSI, #MSR, #FPT) hoặc tên doanh nghiệp/tổ chức (vd: #VinFast, #NHNN)."
    )
    sector: str = Field(description="Nhóm ngành chính của tin tức.")
    headline: str = Field(description="Tiêu đề tiếng Việt ngắn gọn, súc tích, nêu rõ doanh nghiệp và sự kiện chính.")
    summary: str = Field(
        description="Tóm tắt đúng 2-3 câu súc tích: chuyện gì xảy ra, con số/mốc thời gian chính, và tác động tới doanh nghiệp/dòng vốn/chuỗi cung ứng/chính sách tại Việt Nam."
    )
    importance_score: int = Field(
        description="Điểm mức độ quan trọng từ 1 đến 10. Chấm >= 7 cho tin tác động thực chất tới doanh nghiệp Việt Nam; tin vặt, tin PR hoặc tin thuần quốc tế chấm <= 4."
    )
    is_vietnam_business: bool = Field(
        description="True nếu bài viết liên quan trực tiếp đến doanh nghiệp, thị trường, dòng vốn hoặc chính sách kinh tế tại Việt Nam; False nếu là tin thuần quốc tế."
    )
    is_duplicate_event: bool = Field(
        description="True nếu bài này trùng sự kiện với một bài khác đã chọn trong danh sách."
    )
    source_name: str = Field(description="Tên báo/nguồn tin gốc.")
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
        "urls": state["urls"][-2500:],
        "titles": state["titles"][-1000:],
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, ensure_ascii=False, indent=2)


def normalize_title(title: str) -> str:
    return re.sub(r"[^\w\s]", "", title.lower()).strip()


def is_similar_title(title: str, existing_titles: List[str], threshold: float = TITLE_SIMILARITY_THRESHOLD) -> bool:
    norm_new = normalize_title(title)
    for old in existing_titles[-300:]:
        if SequenceMatcher(None, norm_new, normalize_title(old)).ratio() >= threshold:
            return True
    return False


def fetch_snippet(url: str, timeout: int = 8) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; VNBusinessBot/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        clean_p = [p for p in paragraphs if len(p) > 50][:4]
        return " ".join(clean_p)[:850]
    except Exception:
        return ""


def collect_vn_articles(state: Dict[str, List[str]], limit_per_feed: int = 6) -> List[Dict[str, Any]]:
    seen_urls = set(state["urls"])
    seen_titles = list(state["titles"])
    collected: List[Dict[str, Any]] = []

    for sector, feeds in SECTOR_FEEDS.items():
        for feed in feeds:
            try:
                parsed = feedparser.parse(feed["url"])
                for entry in parsed.entries[:limit_per_feed]:
                    url = (entry.get("link") or "").strip()
                    title = (entry.get("title") or "").strip()
                    if not url or not title:
                        continue

                    if url in seen_urls or is_similar_title(title, seen_titles):
                        continue

                    summary_raw = BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(" ", strip=True)
                    extra = fetch_snippet(url) if len(summary_raw) < 120 else ""
                    content = f"{summary_raw} {extra}".strip()[:950]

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

    prompt = f"""Bạn là biên tập viên bản tin doanh nghiệp Việt Nam chuyên nghiệp.
Dưới đây là danh sách bài báo thu thập từ các báo kinh tế Việt Nam theo nhóm ngành.

Nhiệm vụ của bạn:
1. CHỈ LẤY TIN DOANH NGHIỆP VIỆT NAM: Đánh dấu `is_vietnam_business = true` chỉ khi bài viết liên quan trực tiếp đến doanh nghiệp Việt Nam, doanh nghiệp FDI hoạt động tại Việt Nam, thị trường vốn/chứng khoán Việt Nam hoặc chính sách ảnh hưởng trực tiếp tới ngành nghề trong nước. Loại bỏ hoàn toàn tin thuần quốc tế (`is_vietnam_business = false`).
2. KHỬ TRÙNG LẶP SỰ KIỆN: Nếu nhiều báo đưa cùng một sự kiện, chỉ giữ 1 bài đầy đủ số liệu nhất, các bài trùng đánh dấu `is_duplicate_event = true`.
3. CHẤM ĐIỂM QUAN TRỌNG (1-10):
   - 8-10: M&A, BCTC/lợi nhuận đột biến, tăng vốn/phát hành, dự án lớn, dịch chuyển chuỗi cung ứng, chính sách/thuế/lãi suất tác động mạnh tới doanh nghiệp.
   - 6-7: Hợp tác chiến lược, mở rộng sản phẩm/thị trường, giải thưởng uy tín cấp ngành/quốc gia.
   - 1-5: Tin PR quảng cáo sản phẩm nhỏ lẻ, tin đồn thiếu căn cứ.
4. TÓM TẮT CHUẨN HÓA: Viết 2-3 câu súc tích, rõ sự kiện, con số/mốc thời gian và ý nghĩa tác động. Giữ nguyên chính xác `url` và `source_name`.

Danh sách bài viết đầu vào:
{json.dumps(articles[:25], ensure_ascii=False, indent=2)}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=CuratedBatch,
        ),
    )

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
    cleaned = re.sub(r"[^\w]", "", raw_tag.replace("#", ""), flags=re.UNICODE)
    return f"#{cleaned}" if cleaned else "#DOANHNGHIEP"


def format_telegram_message(items: List[CuratedNewsItem]) -> str:
    blocks = ["<b>Doanh Nghiệp_Tin nhanh 247:</b>"]

    for item in items:
        hashtag = html.escape(sanitize_hashtag(item.hashtag))
        headline = html.escape(item.headline.strip())
        summary = html.escape(item.summary.strip())
        source_name = html.escape(item.source_name.strip())
        safe_url = html.escape(item.url.strip(), quote=True)

        block = (
            f"<b>{hashtag}: {headline}</b>\n"
            f"{summary}\n"
            f'<a href="{safe_url}">Xem thêm ({source_name})</a>'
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
