"""
جمينكس — مولّد وجدولة المنشورات (ملف واحد — FastAPI + واجهة ويب مضمّنة).

يعرض مسار المعالجة حيّاً عبر WebSocket لكل دفعة بوستات:
  1) 📄 قراءة وتحليل ملف PDF المشروع      (pypdf)
  2) 🧠 استخراج زوايا + كلمات مفتاحية      (Cerebras / LangChain)
  3) ✍️  توليد نصوص البوستات (متنوعة)      (LangGraph + ذاكرة لكل مشروع)
  4) 🗓️  جدولة كل بوست على Buffer          (Buffer GraphQL API)

كل شيء في هذا الملف الواحد فقط — لا مجلد templates ولا static. الواجهة
(HTML/CSS/JS) مضمّنة كنص Python داخل الملف نفسه ويُرجعها الخادم مباشرة.

يحتفظ بكل شيء في قاعدة بيانات SQLite بجانب البرنامج (gemnex_publisher.db):
  - كل مشروع تمت إضافته (نص الـ PDF المستخرج + كلماته المفتاحية)
  - كل بوست تم توليده (نصه، حالته، وقت جدولته، رقم المنشور عند Buffer)
  - طابور معالجة دائم: لو أُعيد تشغيل الخادم، دفعة لم تكتمل تُستأنف تلقائياً
    عند إقلاع الخادم من جديد.

التثبيت:
  pip install fastapi "uvicorn[standard]" langgraph langchain-core langchain-cerebras \
              pypdf requests python-dotenv python-multipart websockets

المفاتيح (ملف .env بجانب هذا الملف):
  CEREBRAS_API_KEY=...
  BUFFER_API_KEY=...
  BUFFER_ORG_ID=...            (اختياري — إن تُرك فارغاً يُجلب أول Organization تلقائياً)
  CEREBRAS_MODEL=gemma-4-31b   (اختياري)

التشغيل (بأي اسم للملف — لا يعتمد على اسم "app.py"):
  python <اسم_هذا_الملف>.py
  ثم افتح: http://localhost:8000

ملاحظة عن uvicorn: هذا الملف يُشغَّل عبر uvicorn.run(app, ...) بتمرير كائن
التطبيق مباشرة (وليس النص "module:app")، لذلك يعمل بغض النظر عن اسم الملف.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Optional, TypedDict

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

import os

from langchain_cerebras import ChatCerebras
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from pypdf import PdfReader


# ============================================================ الإعدادات
BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")
DB_PATH = BASE_DIR / "gemnex_publisher.db"
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "")
BUFFER_ORG_ID = os.getenv("BUFFER_ORG_ID", "").strip()
MODEL = os.getenv("CEREBRAS_MODEL", "gemma-4-31b")

BUFFER_API_URL = "https://api.buffer.com"

STEPS = [
    ("read",     "📄 قراءة ملف PDF",       "pypdf"),
    ("extract",  "🧠 استخراج كلمات/زوايا",  "Cerebras"),
    ("generate", "✍️ توليد نصوص البوستات",  "LangGraph"),
    ("schedule", "🗓️ الجدولة على Buffer",   "Buffer API"),
]


# ============================================================ قاعدة البيانات
def db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = db_conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            pdf_path TEXT,
            extracted_text TEXT,
            keywords TEXT,          -- JSON list
            angles TEXT,            -- JSON list
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS batches (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            channel_id TEXT,
            channel_label TEXT,
            requested_count INTEGER NOT NULL,
            status TEXT NOT NULL,        -- pending/running/done/error
            created_at TEXT NOT NULL,
            FOREIGN KEY(project_id) REFERENCES projects(id)
        );

        CREATE TABLE IF NOT EXISTS posts (
            id TEXT PRIMARY KEY,
            batch_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            text TEXT NOT NULL,
            keywords_used TEXT,
            angle TEXT,
            status TEXT NOT NULL,    -- queued/scheduled/error
            scheduled_for TEXT,
            buffer_post_id TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(batch_id) REFERENCES batches(id),
            FOREIGN KEY(project_id) REFERENCES projects(id)
        );

        CREATE TABLE IF NOT EXISTS pending_queue (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            channel_id TEXT,
            channel_label TEXT,
            count INTEGER NOT NULL,
            start_at TEXT,
            interval_hours REAL NOT NULL,
            status TEXT NOT NULL,    -- pending/done
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


init_db()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def extract_pdf_text(path: str, max_chars: int = 12000) -> str:
    reader = PdfReader(path)
    chunks = []
    for page in reader.pages:
        try:
            chunks.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001
            continue
    text = "\n".join(chunks).strip()
    return text[:max_chars]


# ============================================================ Cerebras / LangChain / LangGraph
try:
    llm = ChatCerebras(model=MODEL, api_key=CEREBRAS_API_KEY, temperature=0.85)
except Exception:  # noqa: BLE001
    llm = None

# ملاحظة مهمة: أي قوس مجعد {} داخل نص الـ system prompt يُفسَّره
# ChatPromptTemplate كمتغيّر قالب. لذلك أي مثال JSON حرفي هنا يُكتب
# بأقواس مضاعفة {{ }} حتى لا يُفهم خطأً كمتغيّر مفقود.
KEYWORD_SYSTEM = (
    "أنت محلّل تسويقي متخصص بمنتجات الذكاء الاصطناعي. اقرأ وصف المشروع أدناه "
    "واستخرج:\n"
    "1) قائمة من 8-12 كلمة/عبارة مفتاحية (Hashtags بدون #، بالعربية والإنجليزية عند اللزوم) "
    "خاصة تحديداً بهذا المشروع — لا تستخدم كلمات عامة جداً مثل «ذكاء اصطناعي» فقط.\n"
    "2) قائمة من 6 زوايا تسويقية مختلفة للمنشورات (مثال: مشكلة تقنية يحلها، رقم/إحصائية، "
    "قصة استخدام، مقارنة قبل/بعد، سؤال يحفّز التفاعل، إعلان ميزة تقنية دقيقة).\n\n"
    "أجب بصيغة JSON فقط بدون أي نص إضافي، بالشكل:\n"
    '{{"keywords": ["..."], "angles": ["..."]}}'
)

POST_SYSTEM = (
    "أنت كاتب محتوى تسويقي محترف لشركة GEMNEX AI (شركة ذكاء اصطناعي سعودية تبني حلولاً "
    "مخصصة ومنتجات جاهزة، بميزة تركيبها بالكامل على أجهزة العميل محلياً لأقصى خصوصية بيانات).\n"
    "اكتب منشوراً واحداً فقط لمنصة LinkedIn/X عن المشروع المحدد أدناه، باللغة العربية الفصحى "
    "المبسّطة، احترافي وهادف وليس دعائياً مبالغاً فيه. بدون Emojis زائدة (يُسمح بحد أقصى واحد "
    "في البداية إن ناسب). لا تكرر نفس الصياغة أو الافتتاحية التي استُخدمت في المنشورات السابقة "
    "المذكورة تحت «منشورات سابقة — تجنّب تكرار أسلوبها». اختم بسطر يحتوي 3-5 هاشتاقات مناسبة "
    "من الكلمات المفتاحية المعطاة.\n"
    "أعد نص المنشور فقط، بدون أي تعليق أو مقدمة."
)


class GenState(TypedDict):
    messages: Annotated[list, add_messages]
    project_brief: str
    keywords: list
    used_angle: str
    previous_posts: list
    draft: str


def _keyword_chain():
    return (
        ChatPromptTemplate.from_messages(
            [("system", KEYWORD_SYSTEM), ("human", "وصف المشروع:\n{brief}")]
        )
        | llm
        | StrOutputParser()
    )


def _post_chain():
    return (
        ChatPromptTemplate.from_messages(
            [
                ("system", POST_SYSTEM),
                (
                    "human",
                    "وصف المشروع:\n{brief}\n\n"
                    "الزاوية المطلوبة لهذا المنشور تحديداً: {angle}\n"
                    "كلمات مفتاحية متاحة (اختر منها 3-5 كهاشتاقات): {keywords}\n\n"
                    "منشورات سابقة — تجنّب تكرار أسلوبها أو افتتاحيتها:\n{previous}",
                ),
            ]
        )
        | llm
        | StrOutputParser()
    )


def _build_generation_graph():
    post_chain = _post_chain()

    def generate_node(state: GenState) -> dict:
        previous = "\n---\n".join(state.get("previous_posts", [])[-5:]) or "(لا يوجد)"
        draft = post_chain.invoke(
            {
                "brief": state["project_brief"],
                "angle": state["used_angle"],
                "keywords": ", ".join(state.get("keywords", [])),
                "previous": previous,
            }
        )
        return {"draft": draft.strip()}

    builder = StateGraph(GenState)
    builder.add_node("generate", generate_node)
    builder.add_edge(START, "generate")
    builder.add_edge("generate", END)
    return builder.compile(checkpointer=MemorySaver())


GEN_GRAPH = _build_generation_graph() if llm is not None else None


def analyze_project_text(brief: str) -> dict:
    chain = _keyword_chain()
    raw = chain.invoke({"brief": brief[:8000]})
    raw = raw.strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("تعذّر تفسير رد المودل كـ JSON")
    data = json.loads(match.group(0))
    keywords = [str(k).strip() for k in data.get("keywords", []) if str(k).strip()]
    angles = [str(a).strip() for a in data.get("angles", []) if str(a).strip()]
    if not keywords or not angles:
        raise ValueError("رد المودل لا يحتوي كلمات مفتاحية أو زوايا كافية")
    return {"keywords": keywords, "angles": angles}


def generate_one_post(project_id: str, brief: str, angle: str, keywords: list,
                       previous_posts: list) -> str:
    if GEN_GRAPH is None:
        raise RuntimeError("لا يوجد مفتاح Cerebras صالح.")
    config = {"configurable": {"thread_id": f"proj-{project_id}"}}
    inputs: GenState = {
        "messages": [],
        "project_brief": brief,
        "keywords": keywords,
        "used_angle": angle,
        "previous_posts": previous_posts,
        "draft": "",
    }
    result = GEN_GRAPH.invoke(inputs, config)
    return result["draft"]


# ============================================================ Buffer API
class BufferError(Exception):
    pass


def buffer_query(query: str, variables: Optional[dict] = None) -> dict:
    if not BUFFER_API_KEY:
        raise BufferError("لا يوجد BUFFER_API_KEY.")
    resp = requests.post(
        BUFFER_API_URL,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {BUFFER_API_KEY}",
        },
        json={"query": query, "variables": variables or {}},
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("errors"):
        raise BufferError("; ".join(e.get("message", "خطأ غير معروف") for e in payload["errors"]))
    return payload["data"]


def buffer_get_default_org_id() -> str:
    if BUFFER_ORG_ID:
        return BUFFER_ORG_ID
    data = buffer_query(
        "query GetOrganizations { account { organizations { id name } } }"
    )
    orgs = data["account"]["organizations"]
    if not orgs:
        raise BufferError("لا توجد أي Organization مرتبطة بحساب Buffer هذا.")
    return orgs[0]["id"]


def buffer_get_channels() -> list:
    """يجلب كل القنوات المتوفرة فعلياً في حساب Buffer المرتبط بالمفتاح."""
    org_id = buffer_get_default_org_id()
    # النوع الصحيح حسب الـ GraphQL schema الرسمي هو OrganizationId، وليس String.
    data = buffer_query(
        """
        query GetChannels($orgId: OrganizationId!) {
          channels(input: { organizationId: $orgId }) {
            id
            name
            displayName
            service
            isQueuePaused
          }
        }
        """,
        {"orgId": org_id},
    )
    return data["channels"]


def buffer_create_post(channel_id: str, text: str, due_at: Optional[str]) -> dict:
    if due_at:
        mutation = """
        mutation CreatePost($channelId: ChannelId!, $text: String!, $dueAt: DateTime!) {
          createPost(input: {
            text: $text
            channelId: $channelId
            schedulingType: automatic
            mode: customScheduled
            dueAt: $dueAt
          }) {
            ... on PostActionSuccess { post { id dueAt } }
            ... on MutationError { message }
          }
        }
        """
        variables = {"channelId": channel_id, "text": text, "dueAt": due_at}
    else:
        mutation = """
        mutation CreatePost($channelId: ChannelId!, $text: String!) {
          createPost(input: {
            text: $text
            channelId: $channelId
            schedulingType: automatic
            mode: addToQueue
          }) {
            ... on PostActionSuccess { post { id dueAt } }
            ... on MutationError { message }
          }
        }
        """
        variables = {"channelId": channel_id, "text": text}

    data = buffer_query(mutation, variables)
    result = data["createPost"]
    if "message" in result:
        raise BufferError(result["message"])
    return result["post"]


# ============================================================ إدارة اتصالات WebSocket
class ConnectionHub:
    """يرسل تحديثات حيّة لكل المتصفحات المفتوحة (broadcast بسيط)."""

    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, message: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for d in dead:
            self.disconnect(d)


hub = ConnectionHub()

# طابور معالجة داخلي (asyncio.Queue) — يعمل بمعزل عن اتصالات الويب،
# فلو أُعيد تشغيل الخادم يُعاد بناؤه من جدول pending_queue في قاعدة البيانات.
job_queue: "asyncio.Queue" = asyncio.Queue()


async def push(event: str, **data):
    await hub.broadcast({"event": event, **data})


# ============================================================ منطق معالجة الدفعة
async def process_batch(job: dict):
    """
    job: {batch_id, project_id, project_name, brief, keywords, angles,
          channel_id, channel_label, count, start_at, interval_hours}
    """
    batch_id = job["batch_id"]
    conn = db_conn()
    try:
        conn.execute("UPDATE batches SET status='running' WHERE id=?", (batch_id,))
        conn.commit()

        await push("step_active", batch_id=batch_id, key="read")
        await push("step_done", batch_id=batch_id, key="read", detail="تم تحميل نص المشروع")

        await push("step_active", batch_id=batch_id, key="extract")
        await push(
            "step_done", batch_id=batch_id, key="extract",
            detail=f"{len(job['keywords'])} كلمة مفتاحية · {len(job['angles'])} زاوية",
        )

        await push("step_active", batch_id=batch_id, key="generate")

        previous_rows = conn.execute(
            "SELECT text FROM posts WHERE project_id=? ORDER BY created_at DESC LIMIT 8",
            (job["project_id"],),
        ).fetchall()
        previous_posts = [r["text"] for r in previous_rows]

        angles_cycle = job["angles"] or ["منشور عام عن المشروع"]
        current_time = (
            datetime.fromisoformat(job["start_at"]) if job.get("start_at") else None
        )

        for i in range(job["count"]):
            angle = angles_cycle[i % len(angles_cycle)]
            try:
                draft = await asyncio.to_thread(
                    generate_one_post, job["project_id"], job["brief"], angle,
                    job["keywords"], previous_posts,
                )
            except Exception as e:  # noqa: BLE001
                await push("log", batch_id=batch_id, message=f"❌ فشل توليد بوست #{i+1}: {e}")
                continue

            previous_posts.append(draft)
            post_id = new_id()
            due_at_iso = None
            if current_time is not None:
                due_at_iso = current_time.strftime("%Y-%m-%dT%H:%M:%S.000Z")

            await push(
                "step_done", batch_id=batch_id, key="generate",
                detail=f"بوست {i+1}/{job['count']} — زاوية: {angle}",
            )

            status = "queued"
            buffer_post_id = None
            error_message = None
            scheduled_for = due_at_iso or ""

            if job.get("channel_id"):
                await push("step_active", batch_id=batch_id, key="schedule")
                try:
                    post = await asyncio.to_thread(
                        buffer_create_post, job["channel_id"], draft, due_at_iso
                    )
                    buffer_post_id = post.get("id")
                    scheduled_for = post.get("dueAt") or scheduled_for
                    status = "scheduled"
                    await push(
                        "step_done", batch_id=batch_id, key="schedule",
                        detail=f"تمت جدولة بوست {i+1}/{job['count']} ✅",
                    )
                except BufferError as e:
                    status = "error"
                    error_message = str(e)
                    await push(
                        "step_done", batch_id=batch_id, key="schedule",
                        detail=f"فشل بوست {i+1}: {e}",
                    )
            else:
                await push(
                    "step_done", batch_id=batch_id, key="schedule",
                    detail="لم تُحدد قناة — تم الحفظ محلياً فقط",
                )

            conn.execute(
                """INSERT INTO posts
                   (id, batch_id, project_id, text, keywords_used, angle, status,
                    scheduled_for, buffer_post_id, error_message, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    post_id, batch_id, job["project_id"], draft,
                    json.dumps(job["keywords"], ensure_ascii=False), angle, status,
                    scheduled_for, buffer_post_id, error_message, now_iso(),
                ),
            )
            conn.commit()

            await push(
                "post_created", batch_id=batch_id, post_id=post_id, text=draft,
                status=status, scheduled_for=scheduled_for, angle=angle,
            )

            if current_time is not None:
                current_time = current_time + timedelta(hours=job["interval_hours"])

        conn.execute("UPDATE batches SET status='done' WHERE id=?", (batch_id,))
        conn.execute("UPDATE pending_queue SET status='done' WHERE id=?", (batch_id,))
        conn.commit()
        await push("batch_finished", batch_id=batch_id)
    except Exception as e:  # noqa: BLE001
        conn.execute("UPDATE batches SET status='error' WHERE id=?", (batch_id,))
        conn.commit()
        await push("batch_failed", batch_id=batch_id, error=f"{type(e).__name__}: {e}")
    finally:
        conn.close()


async def batch_worker():
    """مستهلك واحد يعالج الدفعات بالتسلسل (نفس منطق QThread السابق لكن async)."""
    while True:
        job = await job_queue.get()
        try:
            await process_batch(job)
        finally:
            job_queue.task_done()


def resume_pending_batches_into_queue():
    """يعيد بناء طابور المعالجة من جدول pending_queue عند إقلاع الخادم —
    هذا ما يضمن الاستمرارية بعد إعادة تشغيل النظام."""
    conn = db_conn()
    pending = conn.execute(
        "SELECT * FROM pending_queue WHERE status='pending' ORDER BY created_at"
    ).fetchall()
    jobs = []
    for p in pending:
        proj = conn.execute("SELECT * FROM projects WHERE id=?", (p["project_id"],)).fetchone()
        if not proj:
            continue
        done_count = conn.execute(
            "SELECT COUNT(*) AS c FROM posts WHERE batch_id=?", (p["id"],)
        ).fetchone()["c"]
        remaining = p["count"] - done_count
        if remaining <= 0:
            conn.execute("UPDATE pending_queue SET status='done' WHERE id=?", (p["id"],))
            conn.commit()
            continue

        keywords = json.loads(proj["keywords"] or "[]")
        angles = json.loads(proj["angles"] or "[]")
        start_at = p["start_at"]
        if start_at and done_count:
            base = datetime.fromisoformat(start_at)
            start_at = (base + timedelta(hours=p["interval_hours"] * done_count)).isoformat()

        jobs.append({
            "batch_id": p["id"], "project_id": p["project_id"], "project_name": proj["name"],
            "brief": proj["extracted_text"], "keywords": keywords, "angles": angles,
            "channel_id": p["channel_id"], "channel_label": p["channel_label"],
            "count": remaining, "start_at": start_at, "interval_hours": p["interval_hours"],
        })
    conn.close()
    return jobs


# ============================================================ تطبيق FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    worker_task = asyncio.create_task(batch_worker())
    for job in resume_pending_batches_into_queue():
        await job_queue.put(job)
    yield
    worker_task.cancel()


INDEX_HTML = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>جمينكس — مولّد وجدولة المنشورات</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.4/chart.umd.min.js"></script>
<style>
  :root{
    --bg:#0d1013;
    --panel:#151920;
    --panel-2:#1b2029;
    --border:#262d38;
    --text:#e7ebf1;
    --muted:#8b93a3;
    --accent:#3ddc97;
    --accent-dim:#1f4d3a;
    --warn:#f2c14e;
    --err:#e0575c;
    --info:#5b8ef2;
    --radius:10px;
    font-family:"Segoe UI","Tahoma",-apple-system,sans-serif;
  }
  *{box-sizing:border-box;}
  body{
    margin:0; background:var(--bg); color:var(--text);
    min-height:100vh;
  }
  header{
    display:flex; align-items:center; justify-content:space-between;
    padding:18px 28px; border-bottom:1px solid var(--border);
    background:linear-gradient(180deg, #12161d, #0d1013);
  }
  header .brand{display:flex; align-items:center; gap:12px;}
  header .brand .mark{
    width:34px; height:34px; border-radius:8px;
    background:radial-gradient(circle at 30% 30%, var(--accent), var(--accent-dim));
    display:flex; align-items:center; justify-content:center; font-weight:700; color:#06140e;
  }
  header h1{font-size:16px; margin:0; font-weight:600;}
  header .sub{color:var(--muted); font-size:12px; margin-top:2px;}
  #conn-badge{
    font-size:12px; padding:4px 10px; border-radius:20px; border:1px solid var(--border);
    color:var(--muted);
  }
  #conn-badge.live{color:var(--accent); border-color:var(--accent-dim); background:rgba(61,220,151,.08);}

  nav.tabs{
    display:flex; gap:4px; padding:0 28px; border-bottom:1px solid var(--border);
    background:#0f1319;
  }
  nav.tabs button{
    background:none; border:none; color:var(--muted); padding:12px 16px; cursor:pointer;
    font-size:13px; border-bottom:2px solid transparent; font-family:inherit;
  }
  nav.tabs button.active{color:var(--text); border-bottom-color:var(--accent);}
  nav.tabs button:hover{color:var(--text);}

  main{padding:24px 28px; max-width:1400px; margin:0 auto;}
  .view{display:none;}
  .view.active{display:block;}

  .grid{display:grid; grid-template-columns:340px 300px 1fr; gap:18px; align-items:start;}
  @media (max-width:1100px){ .grid{grid-template-columns:1fr;} }

  .card{
    background:var(--panel); border:1px solid var(--border); border-radius:var(--radius);
    padding:16px;
  }
  .card h2{font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted);
    margin:0 0 12px 0; font-weight:600;}

  select, input[type=text], input[type=number], input[type=datetime-local]{
    width:100%; background:var(--panel-2); border:1px solid var(--border); color:var(--text);
    padding:9px 10px; border-radius:8px; font-size:13px; font-family:inherit;
  }
  label.field{display:block; font-size:12px; color:var(--muted); margin:12px 0 5px;}
  label.field:first-child{margin-top:0;}

  button.primary{
    background:var(--accent); color:#06140e; border:none; padding:10px 14px;
    border-radius:8px; font-weight:700; cursor:pointer; font-size:13px; width:100%;
    font-family:inherit;
  }
  button.primary:hover{filter:brightness(1.08);}
  button.primary:disabled{opacity:.5; cursor:not-allowed;}
  button.ghost{
    background:none; border:1px solid var(--border); color:var(--text); padding:8px 12px;
    border-radius:8px; cursor:pointer; font-size:12px; font-family:inherit;
  }
  button.ghost:hover{border-color:var(--accent); color:var(--accent);}

  .kw-box{
    background:var(--panel-2); border:1px solid var(--border); border-radius:8px;
    padding:10px; font-size:12px; color:var(--muted); max-height:110px; overflow-y:auto;
    line-height:1.7;
  }

  /* -------- قائمة القنوات -------- */
  #channel-status{font-size:12px; color:var(--muted); margin-bottom:8px;}
  .channel-list{max-height:200px; overflow-y:auto; display:flex; flex-direction:column; gap:6px;}
  .channel-item{
    display:flex; align-items:center; justify-content:space-between; gap:8px;
    padding:9px 10px; border-radius:8px; border:1px solid var(--border);
    background:var(--panel-2); cursor:pointer; font-size:12.5px;
  }
  .channel-item:hover{border-color:var(--accent);}
  .channel-item.selected{border-color:var(--accent); background:rgba(61,220,151,.08);}
  .channel-item .chan-name{font-weight:600;}
  .channel-item .chan-meta{color:var(--muted); font-size:11px;}
  .pill{font-size:10px; padding:2px 7px; border-radius:10px; white-space:nowrap;}
  .pill.active{background:rgba(61,220,151,.15); color:var(--accent);}
  .pill.paused{background:rgba(242,193,78,.15); color:var(--warn);}

  /* -------- بطاقات المسار -------- */
  .step{
    display:flex; flex-direction:column; gap:4px; padding:10px 12px; margin-bottom:8px;
    border-radius:8px; border-right:4px solid #384150; background:var(--panel-2);
  }
  .step .row{display:flex; align-items:center; gap:8px;}
  .step .dot{font-size:14px; width:16px;}
  .step .title{font-weight:600; font-size:12.5px; flex:1;}
  .step .badge{font-size:10px; color:var(--muted); background:#242a34; padding:2px 7px; border-radius:6px;}
  .step .detail{font-size:11.5px; color:var(--muted); padding-right:24px;}
  .step.pending{border-right-color:#384150;}
  .step.active{border-right-color:var(--warn);}
  .step.active .dot{color:var(--warn);}
  .step.done{border-right-color:var(--accent);}
  .step.done .dot{color:var(--accent);}

  /* -------- معاينة البوستات -------- */
  #preview{max-height:640px; overflow-y:auto; display:flex; flex-direction:column; gap:10px;}
  .post-card{
    border:1px solid var(--border); border-radius:8px; padding:12px; background:var(--panel-2);
  }
  .post-card .meta{display:flex; gap:8px; align-items:center; margin-bottom:6px; font-size:11px;}
  .post-card .txt{font-size:13px; line-height:1.8; white-space:pre-wrap;}
  .status-tag{padding:2px 8px; border-radius:10px; font-size:10px; font-weight:700;}
  .status-tag.scheduled{background:rgba(61,220,151,.15); color:var(--accent);}
  .status-tag.queued{background:rgba(91,142,242,.15); color:var(--info);}
  .status-tag.error{background:rgba(224,87,92,.15); color:var(--err);}
  #empty-preview{color:var(--muted); font-size:13px; text-align:center; padding:60px 0;}

  /* -------- السجل -------- */
  .history-grid{display:grid; grid-template-columns:320px 1fr; gap:18px;}
  @media (max-width:900px){ .history-grid{grid-template-columns:1fr;} }
  .batch-item{
    padding:10px 12px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px;
    cursor:pointer; font-size:12.5px; background:var(--panel-2);
  }
  .batch-item:hover{border-color:var(--accent);}
  .batch-item.selected{border-color:var(--accent); background:rgba(61,220,151,.08);}
  .batch-item .b-top{display:flex; justify-content:space-between; margin-bottom:3px;}
  .batch-item .b-meta{color:var(--muted); font-size:11px;}

  /* -------- الإحصائيات -------- */
  .stats-grid{display:grid; grid-template-columns:1fr 1fr; gap:18px;}
  @media (max-width:900px){ .stats-grid{grid-template-columns:1fr;} }
  canvas{max-height:340px;}

  ::-webkit-scrollbar{width:8px;}
  ::-webkit-scrollbar-thumb{background:#2a3038; border-radius:8px;}
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="mark">G</div>
    <div>
      <h1>جمينكس — مولّد وجدولة المنشورات</h1>
      <div class="sub">توليد محتوى تسويقي من PDF وجدولته فعلياً على Buffer</div>
    </div>
  </div>
  <div id="conn-badge">⏳ الاتصال...</div>
</header>

<nav class="tabs">
  <button class="tab-btn active" data-view="generate">✍️ توليد وجدولة</button>
  <button class="tab-btn" data-view="history">📦 السجل والدفعات</button>
  <button class="tab-btn" data-view="stats">📊 الإحصائيات</button>
</nav>

<main>

  <!-- ======================= توليد وجدولة ======================= -->
  <section id="view-generate" class="view active">
    <div class="grid">

      <!-- عمود الإعداد -->
      <div class="card">
        <h2>المشروع</h2>
        <select id="project-select"></select>
        <label class="field">إضافة مشروع جديد من PDF</label>
        <input type="file" id="pdf-input" accept="application/pdf" style="font-size:12px; width:100%;">
        <div style="margin-top:8px;"><button class="ghost" id="upload-btn" style="width:100%;">تحليل الملف وإضافة المشروع</button></div>
        <div id="upload-status" style="font-size:12px; color:var(--muted); margin-top:6px;"></div>

        <label class="field">الكلمات المفتاحية والزوايا</label>
        <div class="kw-box" id="kw-box">اختر مشروعاً لعرض تفاصيله…</div>

        <h2 style="margin-top:20px;">📡 اختر قناة النشر (من Buffer)</h2>
        <div id="channel-status">⏳ جارٍ جلب القنوات من Buffer…</div>
        <div class="channel-list" id="channel-list"></div>
        <div style="margin-top:8px;"><button class="ghost" id="refresh-channels" style="width:100%;">🔄 تحديث القنوات من Buffer</button></div>

        <h2 style="margin-top:20px;">🗓️ الجدولة</h2>
        <select id="schedule-mode">
          <option value="auto">إضافة للطابور التلقائي في Buffer (أفضل وقت متاح)</option>
          <option value="custom">وقت بداية محدد + فاصل بين البوستات</option>
        </select>
        <div id="custom-schedule-fields" style="display:none;">
          <label class="field">يبدأ (UTC)</label>
          <div style="display:flex; gap:6px;">
            <input type="datetime-local" id="start-at" style="flex:1;">
            <button class="ghost" id="suggest-time-btn">💡 اقترح</button>
          </div>
          <label class="field">الفاصل بين كل بوست (ساعات)</label>
          <input type="number" id="interval-hours" value="24" min="1" max="168">
        </div>

        <label class="field">عدد البوستات المطلوبة</label>
        <input type="number" id="post-count" value="5" min="1" max="30">

        <div style="margin-top:16px;">
          <button class="primary" id="start-batch-btn">🚀 توليد وجدولة الدفعة</button>
        </div>
      </div>

      <!-- عمود المسار -->
      <div class="card">
        <h2>⚙️ مسار المعالجة</h2>
        <div id="proc-target" style="font-size:12px; color:var(--muted); margin-bottom:12px;">في انتظار دفعة…</div>
        <div id="steps-container"></div>
      </div>

      <!-- عمود المعاينة -->
      <div class="card">
        <h2>📝 معاينة البوستات المولّدة</h2>
        <div id="preview"><div id="empty-preview">لا توجد بوستات بعد — ابدأ دفعة جديدة لرؤيتها هنا حيّاً.</div></div>
      </div>

    </div>
  </section>

  <!-- ======================= السجل ======================= -->
  <section id="view-history" class="view">
    <div class="history-grid">
      <div class="card">
        <h2>📦 الدفعات (تُحفظ دائماً — تكمل بعد إعادة التشغيل)</h2>
        <div id="batch-list"></div>
        <button class="ghost" id="refresh-batches-btn" style="width:100%; margin-top:8px;">تحديث القائمة</button>
      </div>
      <div class="card">
        <h2>محتوى الدفعة المختارة</h2>
        <div id="batch-posts" style="font-size:13px; color:var(--muted);">اختر دفعة من القائمة لعرض بوستاتها.</div>
      </div>
    </div>
  </section>

  <!-- ======================= الإحصائيات ======================= -->
  <section id="view-stats" class="view">
    <div class="card" style="margin-bottom:18px;">
      <button class="ghost" id="refresh-stats-btn">تحديث الرسم البياني</button>
    </div>
    <div class="stats-grid">
      <div class="card"><h2>البوستات لكل مشروع</h2><canvas id="chart-projects"></canvas></div>
      <div class="card"><h2>توزيع حالات البوستات</h2><canvas id="chart-status"></canvas></div>
    </div>
  </section>

</main>

<script>
const STEPS = [
  ["read",     "📄 قراءة ملف PDF",       "pypdf"],
  ["extract",  "🧠 استخراج كلمات/زوايا",  "Cerebras"],
  ["generate", "✍️ توليد نصوص البوستات",  "LangGraph"],
  ["schedule", "🗓️ الجدولة على Buffer",   "Buffer API"],
];

let selectedChannelId = null;
let selectedChannelLabel = "بدون قناة — حفظ محلي فقط";
let currentBatchId = null;
let projectsCache = [];

// ---------------- تبويبات ----------------
document.querySelectorAll(".tab-btn").forEach(btn=>{
  btn.addEventListener("click", ()=>{
    document.querySelectorAll(".tab-btn").forEach(b=>b.classList.remove("active"));
    document.querySelectorAll(".view").forEach(v=>v.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("view-"+btn.dataset.view).classList.add("active");
    if(btn.dataset.view === "history") loadBatches();
    if(btn.dataset.view === "stats") loadStats();
  });
});

// ---------------- بطاقات المسار ----------------
function renderSteps(){
  const c = document.getElementById("steps-container");
  c.innerHTML = "";
  STEPS.forEach(([key,label,tech])=>{
    const div = document.createElement("div");
    div.className = "step pending";
    div.id = "step-"+key;
    div.innerHTML = `
      <div class="row">
        <span class="dot">○</span>
        <span class="title">${label}</span>
        <span class="badge">${tech}</span>
      </div>
      <div class="detail">—</div>`;
    c.appendChild(div);
  });
}
function setStepActive(key){
  const el = document.getElementById("step-"+key);
  if(!el) return;
  el.className = "step active";
  el.querySelector(".dot").textContent = "◐";
  el.querySelector(".detail").textContent = "جارٍ…";
}
function setStepDone(key, detail){
  const el = document.getElementById("step-"+key);
  if(!el) return;
  el.className = "step done";
  el.querySelector(".dot").textContent = "●";
  if(detail) el.querySelector(".detail").textContent = detail;
}
function resetSteps(){ renderSteps(); }
renderSteps();

// ---------------- WebSocket حي ----------------
function connectWS(){
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  const badge = document.getElementById("conn-badge");
  ws.onopen = ()=>{ badge.textContent = "🟢 متصل حيّاً"; badge.classList.add("live"); };
  ws.onclose = ()=>{
    badge.textContent = "🔴 انقطع الاتصال — إعادة المحاولة..."; badge.classList.remove("live");
    setTimeout(connectWS, 2000);
  };
  ws.onmessage = (ev)=>{
    const msg = JSON.parse(ev.data);
    handleEvent(msg);
  };
}
connectWS();

function handleEvent(msg){
  if(msg.event === "step_active"){
    setStepActive(msg.key);
  } else if(msg.event === "step_done"){
    setStepDone(msg.key, msg.detail);
  } else if(msg.event === "post_created"){
    addPreviewPost(msg);
  } else if(msg.event === "batch_finished"){
    document.getElementById("proc-target").textContent = "✅ اكتملت الدفعة";
  } else if(msg.event === "batch_failed"){
    document.getElementById("proc-target").textContent = "❌ خطأ: " + msg.error;
  } else if(msg.event === "log"){
    console.log(msg.message);
  }
}

function addPreviewPost(msg){
  const empty = document.getElementById("empty-preview");
  if(empty) empty.remove();
  const box = document.getElementById("preview");
  const div = document.createElement("div");
  div.className = "post-card";
  const tagClass = msg.status === "scheduled" ? "scheduled" : (msg.status === "error" ? "error" : "queued");
  const tagText = {"scheduled":"مجدول 🗓️","queued":"محفوظ محلياً 💾","error":"خطأ ❌"}[msg.status] || msg.status;
  div.innerHTML = `
    <div class="meta">
      <span class="status-tag ${tagClass}">${tagText}</span>
      <span style="color:var(--muted);">زاوية: ${msg.angle || "-"}</span>
      ${msg.scheduled_for ? `<span style="color:var(--muted);">· ${msg.scheduled_for}</span>` : ""}
    </div>
    <div class="txt">${(msg.text||"").replace(/</g,"&lt;")}</div>`;
  box.prepend(div);
}

// ---------------- المشاريع ----------------
async function loadProjects(){
  const res = await fetch("/api/projects");
  projectsCache = await res.json();
  const sel = document.getElementById("project-select");
  sel.innerHTML = "";
  projectsCache.forEach(p=>{
    const opt = document.createElement("option");
    opt.value = p.id; opt.textContent = p.name;
    sel.appendChild(opt);
  });
  if(projectsCache.length) renderProjectDetails(projectsCache[0]);
}
function renderProjectDetails(p){
  const box = document.getElementById("kw-box");
  if(!p){ box.textContent = "لا يوجد مشروع محدد."; return; }
  box.innerHTML = `<b>كلمات مفتاحية:</b> ${p.keywords.join("، ")}<br><br><b>زوايا:</b> ${p.angles.join(" | ")}`;
}
document.getElementById("project-select").addEventListener("change", (e)=>{
  const p = projectsCache.find(x=>x.id === e.target.value);
  renderProjectDetails(p);
});

document.getElementById("upload-btn").addEventListener("click", async ()=>{
  const input = document.getElementById("pdf-input");
  const status = document.getElementById("upload-status");
  if(!input.files.length){ status.textContent = "اختر ملف PDF أولاً."; return; }
  status.textContent = "⏳ جارٍ قراءة الملف وتحليله عبر Cerebras…";
  const fd = new FormData();
  fd.append("file", input.files[0]);
  try{
    const res = await fetch("/api/projects", {method:"POST", body:fd});
    const data = await res.json();
    if(data.error){ status.textContent = "❌ " + data.error; return; }
    status.textContent = "✅ تمت إضافة مشروع «" + data.name + "» بنجاح";
    await loadProjects();
    document.getElementById("project-select").value = data.id;
    renderProjectDetails(data);
  }catch(err){
    status.textContent = "❌ خطأ في الاتصال بالخادم";
  }
});

// ---------------- القنوات ----------------
async function loadChannels(){
  const statusEl = document.getElementById("channel-status");
  const listEl = document.getElementById("channel-list");
  statusEl.textContent = "⏳ جارٍ جلب القنوات من Buffer…";
  listEl.innerHTML = "";

  // خيار "بدون قناة" ثابت دائماً
  addChannelItem(listEl, null, "بدون قناة — حفظ محلي فقط", "", true, true);

  try{
    const res = await fetch("/api/channels");
    const data = await res.json();
    if(data.error){
      statusEl.textContent = "⚠️ " + data.error;
      return;
    }
    if(!data.length){
      statusEl.textContent = "لا توجد قنوات مربوطة بحساب Buffer هذا.";
      return;
    }
    statusEl.textContent = `🟢 ${data.length} قناة متاحة — اختر واحدة من القائمة`;
    data.forEach(c=>{
      const label = c.displayName || c.name;
      addChannelItem(listEl, c.id, label, c.service, !c.isQueuePaused, false);
    });
  }catch(err){
    statusEl.textContent = "❌ تعذّر الاتصال بالخادم لجلب القنوات";
  }
}
function addChannelItem(listEl, id, label, service, active, isNone){
  const div = document.createElement("div");
  div.className = "channel-item" + (isNone ? " selected" : "");
  div.dataset.channelId = id || "";
  div.dataset.channelLabel = isNone ? label : `${label} (${service})`;
  const pill = isNone ? "" :
    `<span class="pill ${active ? "active" : "paused"}">${active ? "نشط ✅" : "متوقف ⏸"}</span>`;
  div.innerHTML = `
    <div>
      <div class="chan-name">${isNone ? "🚫 " + label : label}</div>
      ${isNone ? "" : `<div class="chan-meta">${service}</div>`}
    </div>
    ${pill}`;
  div.addEventListener("click", ()=>{
    document.querySelectorAll(".channel-item").forEach(el=>el.classList.remove("selected"));
    div.classList.add("selected");
    selectedChannelId = id;
    selectedChannelLabel = div.dataset.channelLabel;
  });
  listEl.appendChild(div);
}
document.getElementById("refresh-channels").addEventListener("click", loadChannels);

// ---------------- الجدولة ----------------
document.getElementById("schedule-mode").addEventListener("change", (e)=>{
  document.getElementById("custom-schedule-fields").style.display =
    e.target.value === "custom" ? "block" : "none";
});
document.getElementById("suggest-time-btn").addEventListener("click", async ()=>{
  const res = await fetch("/api/suggest-time");
  const data = await res.json();
  // تحويل من صيغة Z إلى صيغة datetime-local
  const dt = new Date(data.suggested_at);
  const local = new Date(dt.getTime() - dt.getTimezoneOffset()*60000).toISOString().slice(0,16);
  document.getElementById("start-at").value = local;
});

// ---------------- بدء الدفعة ----------------
document.getElementById("start-batch-btn").addEventListener("click", async ()=>{
  const projectId = document.getElementById("project-select").value;
  if(!projectId){ alert("أضف مشروعاً من PDF أولاً."); return; }

  const mode = document.getElementById("schedule-mode").value;
  let startAt = null;
  const intervalHours = parseFloat(document.getElementById("interval-hours").value || "24");
  if(mode === "custom"){
    const raw = document.getElementById("start-at").value;
    if(!raw){ alert("حدد وقت البداية أو اختر الوضع التلقائي."); return; }
    startAt = new Date(raw).toISOString();
  }
  const count = parseInt(document.getElementById("post-count").value || "5");

  resetSteps();
  document.getElementById("preview").innerHTML = `<div id="empty-preview">جارٍ التوليد…</div>`;
  document.getElementById("proc-target").textContent = "⏳ تتم المعالجة…";

  const btn = document.getElementById("start-batch-btn");
  btn.disabled = true;
  try{
    const res = await fetch("/api/batches", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({
        project_id: projectId, count, channel_id: selectedChannelId,
        channel_label: selectedChannelLabel, start_at: startAt, interval_hours: intervalHours,
      }),
    });
    const data = await res.json();
    if(data.error){ alert(data.error); }
  } finally {
    btn.disabled = false;
  }
});

// ---------------- السجل ----------------
async function loadBatches(){
  const res = await fetch("/api/batches");
  const batches = await res.json();
  const list = document.getElementById("batch-list");
  list.innerHTML = "";
  const icons = {done:"✅", running:"⏳", pending:"🕓", error:"❌"};
  batches.forEach(b=>{
    const div = document.createElement("div");
    div.className = "batch-item";
    div.innerHTML = `
      <div class="b-top"><b>${icons[b.status]||"•"} ${b.project_name}</b></div>
      <div class="b-meta">${b.requested_count} بوست · ${b.channel_label || ""} · ${b.created_at.slice(0,16)}</div>`;
    div.addEventListener("click", ()=>{
      document.querySelectorAll(".batch-item").forEach(el=>el.classList.remove("selected"));
      div.classList.add("selected");
      loadBatchPosts(b.id);
    });
    list.appendChild(div);
  });
}
async function loadBatchPosts(batchId){
  currentBatchId = batchId;
  const res = await fetch(`/api/batches/${batchId}/posts`);
  const posts = await res.json();
  const box = document.getElementById("batch-posts");
  if(!posts.length){ box.textContent = "لا توجد بوستات في هذه الدفعة بعد."; return; }
  const icons = {scheduled:"🗓️", error:"❌", queued:"💾"};
  box.innerHTML = posts.map(p=>`
    <div class="post-card" style="margin-bottom:10px;">
      <div class="meta">
        <span class="status-tag ${p.status}">${icons[p.status]||"•"} ${p.status}</span>
        <span style="color:var(--muted);">زاوية: ${p.angle||"-"}</span>
        ${p.scheduled_for ? `<span style="color:var(--muted);">· ${p.scheduled_for}</span>` : ""}
      </div>
      ${p.error_message ? `<div style="color:var(--err); font-size:12px; margin-bottom:6px;">خطأ: ${p.error_message}</div>` : ""}
      <div class="txt">${(p.text||"").replace(/</g,"&lt;")}</div>
    </div>`).join("");
}
document.getElementById("refresh-batches-btn").addEventListener("click", loadBatches);

// ---------------- الإحصائيات ----------------
let chartProjects, chartStatus;
async function loadStats(){
  const res = await fetch("/api/stats");
  const data = await res.json();

  const ctx1 = document.getElementById("chart-projects").getContext("2d");
  const ctx2 = document.getElementById("chart-status").getContext("2d");
  if(chartProjects) chartProjects.destroy();
  if(chartStatus) chartStatus.destroy();

  chartProjects = new Chart(ctx1, {
    type: "bar",
    data: {
      labels: data.by_project.map(r=>r.name),
      datasets: [{ label:"عدد البوستات", data: data.by_project.map(r=>r.cnt), backgroundColor:"#3ddc97" }],
    },
    options: {
      indexAxis: "y",
      plugins:{legend:{display:false}},
      scales:{
        x:{ticks:{color:"#8b93a3"}, grid:{color:"#262d38"}},
        y:{ticks:{color:"#e7ebf1"}, grid:{color:"#262d38"}},
      },
    },
  });

  const statusColors = {scheduled:"#3ddc97", error:"#e0575c", queued:"#5b8ef2"};
  chartStatus = new Chart(ctx2, {
    type: "doughnut",
    data: {
      labels: data.by_status.map(r=>r.status),
      datasets: [{ data: data.by_status.map(r=>r.cnt),
        backgroundColor: data.by_status.map(r=>statusColors[r.status] || "#8b93a3") }],
    },
    options: { plugins:{ legend:{ labels:{ color:"#e7ebf1" } } } },
  });
}
document.getElementById("refresh-stats-btn").addEventListener("click", loadStats);

// ---------------- الإقلاع ----------------
loadProjects();
loadChannels();
</script>
</body>
</html>

"""


app = FastAPI(title="جمينكس — مولّد وجدولة المنشورات", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(content=INDEX_HTML)


@app.get("/api/projects")
async def list_projects():
    conn = db_conn()
    rows = conn.execute(
        "SELECT id, name, keywords, angles, created_at FROM projects ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [
        {
            "id": r["id"], "name": r["name"],
            "keywords": json.loads(r["keywords"] or "[]"),
            "angles": json.loads(r["angles"] or "[]"),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


@app.post("/api/projects")
async def create_project(file: UploadFile = File(...)):
    name = Path(file.filename).stem
    dest = UPLOADS_DIR / f"{new_id()}_{file.filename}"
    content = await file.read()
    dest.write_bytes(content)

    text = extract_pdf_text(str(dest))
    if not text.strip():
        return JSONResponse({"error": "لم يتم استخراج أي نص من هذا الملف."}, status_code=400)

    try:
        analysis = await asyncio.to_thread(analyze_project_text, text)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"فشل تحليل الملف: {e}"}, status_code=400)

    project_id = new_id()
    conn = db_conn()
    conn.execute(
        """INSERT INTO projects (id, name, pdf_path, extracted_text, keywords, angles, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (
            project_id, name, str(dest), text,
            json.dumps(analysis["keywords"], ensure_ascii=False),
            json.dumps(analysis["angles"], ensure_ascii=False),
            now_iso(),
        ),
    )
    conn.commit()
    conn.close()
    return {
        "id": project_id, "name": name,
        "keywords": analysis["keywords"], "angles": analysis["angles"],
    }


@app.get("/api/channels")
async def list_channels():
    """يجلب كل القنوات المتوفرة فعلياً في Buffer ليختار المستخدم منها."""
    if not BUFFER_API_KEY:
        return JSONResponse({"error": "لا يوجد BUFFER_API_KEY في .env"}, status_code=400)
    try:
        channels = await asyncio.to_thread(buffer_get_channels)
    except BufferError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return channels


@app.post("/api/batches")
async def create_batch(payload: dict):
    project_id = payload.get("project_id")
    count = int(payload.get("count", 5))
    channel_id = payload.get("channel_id")
    channel_label = payload.get("channel_label", "بدون قناة — حفظ محلي فقط")
    start_at = payload.get("start_at")  # ISO أو None
    interval_hours = float(payload.get("interval_hours", 24))

    conn = db_conn()
    row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        conn.close()
        return JSONResponse({"error": "المشروع غير موجود"}, status_code=404)

    if start_at:
        try:
            cleaned = start_at.replace("Z", "+00:00")
            start_at = datetime.fromisoformat(cleaned).astimezone(timezone.utc).isoformat()
        except ValueError:
            conn.close()
            return JSONResponse({"error": "صيغة وقت غير صحيحة"}, status_code=400)

    batch_id = new_id()
    conn.execute(
        """INSERT INTO batches (id, project_id, channel_id, channel_label, requested_count, status, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (batch_id, project_id, channel_id, channel_label, count, "pending", now_iso()),
    )
    conn.execute(
        """INSERT INTO pending_queue
           (id, project_id, channel_id, channel_label, count, start_at, interval_hours, status, created_at)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (batch_id, project_id, channel_id, channel_label, count, start_at,
         interval_hours, "pending", now_iso()),
    )
    conn.commit()

    keywords = json.loads(row["keywords"] or "[]")
    angles = json.loads(row["angles"] or "[]")
    conn.close()

    job = {
        "batch_id": batch_id, "project_id": project_id, "project_name": row["name"],
        "brief": row["extracted_text"], "keywords": keywords, "angles": angles,
        "channel_id": channel_id, "channel_label": channel_label,
        "count": count, "start_at": start_at, "interval_hours": interval_hours,
    }
    await job_queue.put(job)
    return {"batch_id": batch_id}


@app.get("/api/batches")
async def list_batches():
    conn = db_conn()
    rows = conn.execute(
        """SELECT b.id, b.status, b.requested_count, b.created_at, b.channel_label,
                  p.name AS project_name
           FROM batches b JOIN projects p ON p.id = b.project_id
           ORDER BY b.created_at DESC"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/batches/{batch_id}/posts")
async def batch_posts(batch_id: str):
    conn = db_conn()
    rows = conn.execute(
        "SELECT * FROM posts WHERE batch_id=? ORDER BY created_at", (batch_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/stats")
async def stats():
    conn = db_conn()
    by_project = conn.execute(
        """SELECT p.name AS name, COUNT(po.id) AS cnt
           FROM projects p LEFT JOIN posts po ON po.project_id = p.id
           GROUP BY p.id ORDER BY cnt DESC"""
    ).fetchall()
    by_status = conn.execute(
        "SELECT status, COUNT(*) AS cnt FROM posts GROUP BY status"
    ).fetchall()
    conn.close()
    return {
        "by_project": [dict(r) for r in by_project],
        "by_status": [dict(r) for r in by_status],
    }


@app.get("/api/suggest-time")
async def suggest_time():
    """اقتراح تقريبي لوقت نشر مناسب (~11 صباحاً بتوقيت الرياض تقريباً)."""
    tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
    suggested = tomorrow.replace(hour=8, minute=0, second=0, microsecond=0)
    return {"suggested_at": suggested.strftime("%Y-%m-%dT%H:%M:%S.000Z")}


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()  # لا نتوقع رسائل من العميل، فقط نبقي الاتصال حياً
    except WebSocketDisconnect:
        hub.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
