import argparse
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import requests
from openai import OpenAI


DEFAULT_TASK_API = os.getenv("TASK_API", "http://127.0.0.1:18080/tasks")
DEFAULT_INPUT_DIR = "/mnt/data/sdbc/pmid_pdf"
DEFAULT_OUTPUT_JSONL = "mineru_pipeline_output.jsonl"
DEFAULT_DB_PATH = "mineru_pipeline_status.db"
DEFAULT_CONCURRENCY = 3
DEFAULT_TIMEOUT = 1800
DEFAULT_LANG = "en"
DEFAULT_POLL_INTERVAL = 2.0

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

TITLE_CLIENT: Optional[OpenAI] = None
if DEEPSEEK_API_KEY:
    TITLE_CLIENT = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


@dataclass
class ParseConfig:
    task_api: str
    input_dir: Path
    output_jsonl: Path
    db_path: Path
    concurrency: int
    timeout: int
    lang: str
    keep_tables: bool
    keep_images: bool
    force_reparse: bool
    max_files: Optional[int]
    formula_enable: bool
    table_enable: bool
    poll_interval: float
    parse_method: str = "auto"
    backend: str = "pipeline"
    jsonl_chunk_size: int = 2000


def get_conn(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT UNIQUE,
            file_path TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            title TEXT,
            error_msg TEXT,
            retries INTEGER NOT NULL DEFAULT 0,
            total_seconds REAL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.commit()


def upsert_files(conn: sqlite3.Connection, pdf_paths: list[Path], force_reparse: bool = False) -> None:
    now = time.time()
    for pdf in pdf_paths:
        doc_id = pdf.stem
        row = conn.execute(
            "SELECT doc_id FROM tasks WHERE doc_id=?",
            (doc_id,),
        ).fetchone()

        if row is None:
            conn.execute(
                """
                INSERT INTO tasks (doc_id, file_path, status, updated_at)
                VALUES (?, ?, 'pending', ?)
                """,
                (doc_id, str(pdf), now),
            )
        elif force_reparse:
            conn.execute(
                """
                UPDATE tasks
                SET file_path=?, status='pending', title=NULL, error_msg=NULL,
                    total_seconds=NULL, updated_at=?
                WHERE doc_id=?
                """,
                (str(pdf), now, doc_id),
            )
    conn.commit()


def fetch_pending_tasks(conn: sqlite3.Connection, limit: Optional[int] = None) -> list[sqlite3.Row]:
    sql = "SELECT * FROM tasks WHERE status IN ('pending', 'failed') ORDER BY id"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return list(conn.execute(sql).fetchall())


def mark_running(conn: sqlite3.Connection, doc_id: str) -> None:
    conn.execute(
        """
        UPDATE tasks
        SET status='running', updated_at=?, retries=retries+1
        WHERE doc_id=?
        """,
        (time.time(), doc_id),
    )
    conn.commit()


def mark_success(conn: sqlite3.Connection, doc_id: str, title: str, total_seconds: float) -> None:
    conn.execute(
        """
        UPDATE tasks
        SET status='success', title=?, error_msg=NULL, total_seconds=?, updated_at=?
        WHERE doc_id=?
        """,
        (title, total_seconds, time.time(), doc_id),
    )
    conn.commit()


def mark_failed(conn: sqlite3.Connection, doc_id: str, error_msg: str, total_seconds: Optional[float] = None) -> None:
    conn.execute(
        """
        UPDATE tasks
        SET status='failed', error_msg=?, total_seconds=?, updated_at=?
        WHERE doc_id=?
        """,
        (error_msg[:5000], total_seconds, time.time(), doc_id),
    )
    conn.commit()


def get_progress(conn: sqlite3.Connection) -> dict:
    rows = conn.execute("SELECT status, COUNT(*) cnt FROM tasks GROUP BY status").fetchall()
    stats = {row["status"]: row["cnt"] for row in rows}
    total = sum(stats.values())
    return {
        "total": total,
        "pending": stats.get("pending", 0),
        "running": stats.get("running", 0),
        "success": stats.get("success", 0),
        "failed": stats.get("failed", 0),
    }


def _build_chunk_path(base_path: Path, chunk_index: int) -> Path:
    stem = base_path.stem
    suffix = base_path.suffix or ".jsonl"
    filename = f"{stem}_part_{chunk_index:04d}{suffix}"
    return base_path.parent / filename


def append_jsonl(base_path: Path, record: dict, success_index: int, chunk_size: int) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_index = ((success_index - 1) // chunk_size) + 1
    chunk_path = _build_chunk_path(base_path, chunk_index)
    with chunk_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def clean_mineru_md(
    md_text: str,
    remove_tables: bool = True,
    remove_images: bool = True,
    remove_references: bool = True,
) -> str:
    if remove_tables:
        md_text = re.sub(r"<table.*?>.*?</table>", "", md_text, flags=re.DOTALL | re.IGNORECASE)

    if remove_images:
        md_text = re.sub(r"!\[.*?\]\(.*?\.(jpg|jpeg|png)\)", "", md_text, flags=re.IGNORECASE)

    def normalize_header(match: re.Match) -> str:
        header = match.group(1)
        header = re.sub(r"^\d+(\.\d+)*\s*", "", header)
        return f"\n[{header.strip()}]\n"

    md_text = re.sub(r"^\s*#{1,6}\s*(.+)$", normalize_header, md_text, flags=re.MULTILINE)
    md_text = re.sub(r"\n{3,}", "\n\n", md_text)

    if remove_references:
        ref_patterns = [
            r"(?im)^\s*(?:#{1,6}\s*)?references\b\s*$",
            r"(?im)^\s*(?:#{1,6}\s*)?reference\b\s*$",
            r"(?im)^\s*(?:#{1,6}\s*)?bibliography\b\s*$",
            r"(?im)^\s*(?:#{1,6}\s*)?literature cited\b\s*$",
            r"(?im)^\s*(?:#{1,6}\s*)?works cited\b\s*$",
            r"(?im)^\s*\[references\]\s*$",
            r"(?im)^\s*\[reference\]\s*$",
            r"(?im)^\s*\[bibliography\]\s*$",
            r"(?im)^\s*\[literature cited\]\s*$",
            r"(?im)^\s*\[works cited\]\s*$",
        ]
        cut_positions = [m.start() for p in ref_patterns for m in [re.search(p, md_text)] if m]
        if cut_positions:
            md_text = md_text[: min(cut_positions)].rstrip()

    return md_text.strip()


def _normalize_title(s: str, max_len: int = 300) -> str:
    s = (s or "").strip().strip('"').strip("'")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[。\.]+$", "", s).strip()
    return s[:max_len].rstrip() if len(s) > max_len else s


def extract_title_by_rules(md_text: str, scan_lines: int = 120) -> Optional[str]:
    if not md_text:
        return None

    raw_lines = md_text.splitlines()[:scan_lines]
    lines = [ln.strip() for ln in raw_lines if ln.strip()]
    if len(lines) < 2:
        return None

    for ln in lines[:50]:
        m = re.match(r"(?i)^title\s*[:：]\s*(.+)$", ln)
        if m:
            t = _normalize_title(m.group(1))
            return t if t else None

    for i in range(min(len(lines) - 1, 80)):
        if lines[i].startswith("#"):
            cand = re.sub(r"^\s*#{1,6}\s*", "", lines[i]).strip()
            if 15 <= len(cand) <= 220:
                return _normalize_title(cand)

    return None


def make_title_snippet(md_text: str, max_chars: int = 4000) -> str:
    abstract_re = re.compile(r"(?im)^\s*(?:#{1,6}\s*)?abstract\b\s*[:：]?\s*$|^\s*abstract\b\s*[:：]")
    s = (md_text or "").strip()
    m = abstract_re.search(s)
    if m:
        s = s[: m.start()].strip()
    return s[:max_chars].strip() if len(s) > max_chars else s


def get_title_from_deepseek(md_text: str, model: str = DEEPSEEK_MODEL, max_chars: int = 4000, retries: int = 2) -> str:
    if TITLE_CLIENT is None:
        raise RuntimeError("DEEPSEEK_API_KEY 未设置，无法调用大模型提取标题")

    snippet = make_title_snippet(md_text, max_chars=max_chars)
    last_err = None

    for attempt in range(retries + 1):
        try:
            resp = TITLE_CLIENT.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You extract the paper/article title from provided text. Return ONLY one-line plain text title.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Extract the article title from the following content. "
                            "If multiple candidates exist, pick the most likely main title.\n\n"
                            f"{snippet}"
                        ),
                    },
                ],
                temperature=0.0,
            )
            title = _normalize_title(resp.choices[0].message.content)
            if not title:
                raise ValueError("Empty title from DeepSeek response")
            return title
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            break

    raise RuntimeError(f"DeepSeek title extraction failed: {last_err}")


def get_title(md_text: str, fallback_title: str) -> str:
    t = extract_title_by_rules(md_text)
    if t:
        return t
    if TITLE_CLIENT is not None:
        try:
            return get_title_from_deepseek(md_text)
        except Exception:
            pass
    return _normalize_title(fallback_title)


def submit_parse_task(cfg: ParseConfig, pdf_path: Path) -> str:
    with pdf_path.open("rb") as f:
        resp = requests.post(
            cfg.task_api,
            files={"files": (pdf_path.name, f, "application/pdf")},
            data={
                "return_md": "true",
                "return_middle_json": "false",
                "return_model_output": "false",
                "return_images": "false",
                "return_content_list": "false",
                "parse_method": cfg.parse_method,
                "backend": cfg.backend,
                "formula_enable": str(cfg.formula_enable).lower(),
                "table_enable": str(cfg.table_enable).lower(),
                "lang_list": cfg.lang,
            },
            timeout=cfg.timeout,
        )

    if resp.status_code >= 400:
        raise RuntimeError(f"submit task HTTP {resp.status_code}: {resp.text[:1000]}")

    data = resp.json()
    task_id = data.get("task_id") or data.get("id")
    if not task_id:
        raise RuntimeError(f"提交任务成功，但响应中未找到 task_id: {data}")
    return task_id


def get_task_status(task_api: str, task_id: str, timeout: int) -> dict:
    resp = requests.get(f"{task_api.rstrip('/')}/{task_id}", timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"get status HTTP {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def get_task_result(task_api: str, task_id: str, timeout: int) -> dict:
    resp = requests.get(f"{task_api.rstrip('/')}/{task_id}/result", timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"get result HTTP {resp.status_code}: {resp.text[:1000]}")
    return resp.json()


def extract_status_value(status_resp: dict) -> str:
    for key in ("status", "state", "task_status"):
        if key in status_resp and isinstance(status_resp[key], str):
            return status_resp[key].lower()
    return ""


def wait_for_task_done(cfg: ParseConfig, task_id: str, max_wait_seconds: int) -> None:
    deadline = time.time() + max_wait_seconds
    last_status_resp = None
    while time.time() < deadline:
        status_resp = get_task_status(cfg.task_api, task_id, cfg.timeout)
        last_status_resp = status_resp
        status_val = extract_status_value(status_resp)
        if status_val in {"success", "succeeded", "done", "completed", "finished"}:
            return
        if status_val in {"failed", "error", "cancelled", "canceled"}:
            raise RuntimeError(f"任务失败, task_id={task_id}, status={status_resp}")
        time.sleep(cfg.poll_interval)
    raise TimeoutError(f"等待任务超时, task_id={task_id}, last_status={last_status_resp}")


def extract_md_from_result(result: dict, pdf_path: Path) -> str:
    doc_id = pdf_path.stem
    if "results" in result and isinstance(result["results"], dict):
        raw = result["results"][doc_id]["md_content"]
    else:
        raw = result.get("result", {}).get("results", {}).get(doc_id, {}).get("md_content")

    if raw is None:
        raise RuntimeError(f"未从 result 中提取到 md_content: keys={list(result.keys())}")
    if isinstance(raw, str):
        return raw
    return "\n\n".join(block.get("text", "") for block in raw if block.get("text"))


def handle_one_task(
    cfg: ParseConfig,
    db_path: Path,
    output_lock: Lock,
    output_counter: dict,
    task_row: sqlite3.Row,
) -> tuple[str, bool, str, float]:
    doc_id = task_row["doc_id"]
    pdf_path = Path(task_row["file_path"])
    total_start = time.perf_counter()

    conn = get_conn(db_path)
    try:
        mark_running(conn, doc_id)
        task_id = submit_parse_task(cfg, pdf_path)
        wait_for_task_done(cfg, task_id, cfg.timeout)
        result = get_task_result(cfg.task_api, task_id, cfg.timeout)
        raw_md_text = extract_md_from_result(result, pdf_path)

        title = get_title(raw_md_text, fallback_title=doc_id)
        cleaned_md_text = clean_mineru_md(
            raw_md_text,
            remove_tables=not cfg.keep_tables,
            remove_images=not cfg.keep_images,
            remove_references=True,
        )
        total_seconds = time.perf_counter() - total_start

        record = {
            "id": doc_id,
            "title": title,
            "text": f"[TITLE] {title}\n\n{cleaned_md_text}",
            "metadata": {
                "doc_id": doc_id,
                "title": title,
                "source_file": pdf_path.name,
            },
        }

        with output_lock:
            output_counter["success_count"] += 1
            append_jsonl(
                cfg.output_jsonl,
                record,
                success_index=output_counter["success_count"],
                chunk_size=cfg.jsonl_chunk_size,
            )

        mark_success(conn, doc_id, title, total_seconds)
        return doc_id, True, "", total_seconds

    except Exception as e:
        total_seconds = time.perf_counter() - total_start
        mark_failed(conn, doc_id, str(e), total_seconds)
        return doc_id, False, str(e), total_seconds
    finally:
        conn.close()


def print_progress(conn: sqlite3.Connection) -> None:
    p = get_progress(conn)
    total = max(p["total"], 1)
    done = p["success"] + p["failed"]
    percent = done / total * 100
    avg_row = conn.execute("SELECT AVG(total_seconds) AS avg_total FROM tasks WHERE status='success' AND total_seconds IS NOT NULL").fetchone()
    avg_total = avg_row["avg_total"] if avg_row and avg_row["avg_total"] is not None else None
    avg_text = f"{avg_total:.2f}s" if avg_total is not None else "-"
    print(
        f"[PROGRESS] total={p['total']} pending={p['pending']} running={p['running']} "
        f"success={p['success']} failed={p['failed']} done={done}/{p['total']} ({percent:.2f}%) avg_total={avg_text}"
    )


def run(cfg: ParseConfig) -> None:
    if cfg.jsonl_chunk_size <= 0:
        raise ValueError("--jsonl-chunk-size 必须是正整数")

    pdfs = sorted(cfg.input_dir.glob("*.pdf"))
    if cfg.max_files is not None:
        pdfs = pdfs[: cfg.max_files]
    if not pdfs:
        raise RuntimeError(f"输入目录中未找到 PDF 文件: {cfg.input_dir}")

    conn = get_conn(cfg.db_path)
    init_db(conn)
    upsert_files(conn, pdfs, force_reparse=cfg.force_reparse)
    pending_tasks = fetch_pending_tasks(conn)
    print_progress(conn)
    conn.close()

    if not pending_tasks:
        print("没有待处理任务，全部已完成。")
        return

    output_lock = Lock()
    output_counter = {"success_count": 0}
    all_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=cfg.concurrency) as executor:
        futures = [
            executor.submit(handle_one_task, cfg, cfg.db_path, output_lock, output_counter, row)
            for row in pending_tasks
        ]
        for fut in as_completed(futures):
            doc_id, ok, msg, total_seconds = fut.result()
            conn = get_conn(cfg.db_path)
            if ok:
                print(f"[OK] {doc_id} total={total_seconds:.2f}s")
            else:
                print(f"[FAIL] {doc_id}: {msg} total={total_seconds:.2f}s")
            print_progress(conn)
            conn.close()

    print(f"[DONE] 本轮全部任务完成，总耗时: {time.perf_counter() - all_start:.2f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MinerU pipeline 基于 /tasks 的批量并发解析")
    parser.add_argument("--input", default=DEFAULT_INPUT_DIR, help="PDF 文件夹路径")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_JSONL, help="输出 JSONL 路径")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="状态数据库 sqlite 路径")
    parser.add_argument("--api", default=DEFAULT_TASK_API, help="MinerU /tasks API 地址")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="并发线程数")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单任务最长等待秒数")
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL, help="轮询间隔秒数")
    parser.add_argument("--lang", default=DEFAULT_LANG, help="语言，如 en / ch")
    parser.add_argument("--keep-tables", action="store_true", help="保留表格")
    parser.add_argument("--keep-images", action="store_true", help="保留图片占位符")
    parser.add_argument("--force-reparse", action="store_true", help="强制重跑已处理文件")
    parser.add_argument("--max-files", type=int, default=None, help="仅处理前 N 个文件")
    parser.add_argument("--formula-enable", action="store_true", help="启用公式解析")
    parser.add_argument("--table-enable", action="store_true", help="启用表格解析")
    parser.add_argument("--jsonl-chunk-size", type=int, default=2000, help="每个 JSONL 文件最多包含的文献数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ParseConfig(
        task_api=args.api,
        input_dir=Path(args.input),
        output_jsonl=Path(args.output),
        db_path=Path(args.db),
        concurrency=args.concurrency,
        timeout=args.timeout,
        lang=args.lang,
        keep_tables=args.keep_tables,
        keep_images=args.keep_images,
        force_reparse=args.force_reparse,
        max_files=args.max_files,
        formula_enable=args.formula_enable,
        table_enable=args.table_enable,
        poll_interval=args.poll_interval,
        jsonl_chunk_size=args.jsonl_chunk_size,
    )
    run(cfg)


if __name__ == "__main__":
    main()
