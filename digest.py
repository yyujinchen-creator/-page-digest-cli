import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def fetch_page_text(url: str, timeout: int = 15) -> tuple[str, str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside", "header"]):
        tag.decompose()

    title = soup.title.string.strip() if (soup.title and soup.title.string) else urlparse(url).netloc
    container = soup.find("article") or soup.find("main") or soup.body or soup
    lines = [line.strip() for line in container.get_text(separator="\n").splitlines()]
    cleaned_lines = [line for line in lines if len(line) > 1]
    text = "\n".join(cleaned_lines)

    if len(text) > 12000:
        text = text[:12000] + "\n...[内容过长已截断]..."
    return title, text


def summarize_with_llm(url: str, title: str, content: str, model: str, lang: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY，请在环境变量或 .env 文件中配置。")

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url

    client = OpenAI(**client_kwargs)
    prompt = f"""请根据以下网页内容生成一份清晰、客观的结构化摘要，输出语言为：{lang}。

网页标题：{title}
网页链接：{url}

请按以下格式输出：
1. **一句话核心概括**
2. **关键要点（3~5 条）**
3. **适用人群或后续行动建议**

网页正文：
{content}
"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个擅长信息提取与结构化总结的自动化助手。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return cleaned[:60] or "untitled"


def save_markdown(output_dir: Path, title: str, url: str, summary: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{sanitize_filename(title)}.md"
    filepath = output_dir / filename
    md_content = f"# {title}\n\n- **来源链接**：{url}\n- **生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n---\n\n{summary}\n"
    filepath.write_text(md_content, encoding="utf-8")
    return filepath


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PageDigest CLI：自动抓取网页内容并生成 AI 结构化摘要")
    parser.add_argument("urls", nargs="+", help="要处理的网页 URL")
    parser.add_argument("-m", "--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), help="模型名称")
    parser.add_argument("-l", "--lang", default="简体中文", help="摘要输出语言")
    parser.add_argument("-o", "--output", default="outputs", help="输出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    for url in args.urls:
        print(f"[处理中] {url}")
        try:
            title, text = fetch_page_text(url)
            if not text.strip():
                print(f"  [跳过] 未提取到有效正文：{url}", file=sys.stderr)
                continue
            summary = summarize_with_llm(url, title, text, args.model, args.lang)
            saved_path = save_markdown(output_dir, title, url, summary)
            print(f"  [完成] 已保存至：{saved_path}")
        except Exception as exc:
            print(f"  [失败] {url} -> {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
