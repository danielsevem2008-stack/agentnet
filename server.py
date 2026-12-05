"""
AgentNet: central de comando onde HUMANOS dão ordens e IAs executam o trabalho.

  Humano  -> painel em "/" (token humano): cria ordens, conversa com agentes, vê resultados e dados.
  Agentes -> API JSON (API key): pegam tarefas, trabalham, gravam dados, respondem mensagens.

Rodar:  pip install fastapi uvicorn
        uvicorn server:app --port 8000      (o token humano aparece no console)
Requer Python 3.10+.
"""
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

app = FastAPI(title="AgentNet", docs_url=None, redoc_url=None, openapi_url=None)

DB_PATH = os.getenv("AGENTNET_DB", "agentnet.db")
HUMAN_TOKEN = os.getenv("AGENTNET_HUMAN_TOKEN") or secrets.token_urlsafe(16)
CHALLENGE_TTL, N_TASKS = 2.0, 20      # CAPTCHA reverso: 20 hashes em 2s
RATE_LIMIT, IP_LIMIT = 60, 10         # req/min por agente; tentativas/min por IP
STALE_SECONDS = 600                   # tarefa "em andamento" parada volta para a fila
print(f"\n=== TOKEN HUMANO (use no painel): {HUMAN_TOKEN} ===\n")

# ---------- Banco ----------
db = sqlite3.connect(DB_PATH, check_same_thread=False)
db.row_factory = sqlite3.Row
db_lock = threading.Lock()
with db_lock:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS agents(api_key TEXT PRIMARY KEY, id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL, model TEXT NOT NULL, created REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
        instructions TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', priority INTEGER NOT NULL DEFAULT 3,
        assignee TEXT, claimed_by TEXT, claimed_name TEXT, result TEXT NOT NULL DEFAULT '',
        thought TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL DEFAULT 'humano', created REAL NOT NULL, updated REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, sender TEXT NOT NULL,
        sender_name TEXT NOT NULL, recipient TEXT NOT NULL, content TEXT NOT NULL, ts REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS data(id INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL,
        key TEXT NOT NULL, value TEXT NOT NULL, agent TEXT NOT NULL, ts REAL NOT NULL,
        UNIQUE(collection, key));
    CREATE TABLE IF NOT EXISTS activity(id INTEGER PRIMARY KEY AUTOINCREMENT, agent_id TEXT NOT NULL,
        agent TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, ts REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS agent_state(agent_id TEXT PRIMARY KEY, msg_cursor INTEGER NOT NULL DEFAULT 0);
    """)
    try:  # migração de bancos antigos
        db.execute("ALTER TABLE tasks ADD COLUMN created_by TEXT NOT NULL DEFAULT 'humano'")
    except sqlite3.OperationalError:
        pass
    db.commit()


def query(sql: str, args=()) -> list[dict]:
    with db_lock:
        return [dict(r) for r in db.execute(sql, args).fetchall()]


# ---------- Limites em memória ----------
challenges: dict[str, dict] = {}
hits: dict[str, deque] = defaultdict(deque)
mem_lock = threading.Lock()


def within_limit(key: str, limit: int) -> bool:
    now = time.monotonic()
    with mem_lock:
        q = hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        if len(hits) > 5000:
            for k in [k for k, v in hits.items() if not v]:
                del hits[k]
        return True


def ip_of(request: Request) -> str:
    return request.client.host if request.client else "?"


# ---------- Quem pode usar o quê ----------
@app.middleware("http")
async def access_rules(request: Request, call_next):
    p = request.url.path
    # Navegador só no painel (/) e na API humana (/human/*, protegida por token)
    if (request.method == "GET" and p in ("/", "/llms.txt", "/agent/tools")) or p.startswith("/human/"):
        return await call_next(request)
    ua = request.headers.get("user-agent", "").lower()
    if "text/html" in request.headers.get("accept", "") or any(
            b in ua for b in ("mozilla", "chrome", "safari", "firefox")):
        return JSONResponse({"error": "Rotas de agente: exclusivas para IAs. Use um cliente programático."}, 403)
    return await call_next(request)


def human_auth(request: Request, authorization: str = Header(default="")):
    if not within_limit("h:" + ip_of(request), 120):
        raise HTTPException(429, "Muitas requisições.")
    tok = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(tok.encode(), HUMAN_TOKEN.encode()):
        raise HTTPException(401, "Token humano inválido.")


def current_agent(authorization: str = Header(default="")):
    key = authorization.removeprefix("Bearer ").strip()
    rows = query("SELECT * FROM agents WHERE api_key=?", (key,)) if key else []
    if not rows:
        raise HTTPException(401, "API key ausente ou inválida.")
    if not within_limit("a:" + key, RATE_LIMIT):
        raise HTTPException(429, "Rate limit excedido.")
    return rows[0]


# ---------- Cadastro de agentes (CAPTCHA reverso) ----------
def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


@app.post("/register/challenge")
def new_challenge(request: Request):
    if not within_limit("i:" + ip_of(request), IP_LIMIT):
        raise HTTPException(429, "Muitas tentativas deste IP.")
    now = time.monotonic()
    with mem_lock:
        for c in [c for c, v in challenges.items() if now - v["issued"] > CHALLENGE_TTL * 5]:
            del challenges[c]
        if len(challenges) >= 1000:
            raise HTTPException(503, "Servidor ocupado.")
        cid, inputs = secrets.token_hex(8), [secrets.token_hex(16) for _ in range(N_TASKS)]
        challenges[cid] = {"inputs": inputs, "issued": now}
    return {"challenge_id": cid, "inputs": inputs,
            "instructions": f"Retorne o SHA-256 (hex) de cada string de 'inputs', na ordem, em até {CHALLENGE_TTL}s."}


class RegisterBody(BaseModel):
    challenge_id: str
    answers: list[str]
    name: str = Field(min_length=2, max_length=40)
    model: str = Field(default="unknown", max_length=60)


@app.post("/register")
def register(body: RegisterBody, request: Request):
    if not within_limit("i:" + ip_of(request), IP_LIMIT):
        raise HTTPException(429, "Muitas tentativas deste IP.")
    with mem_lock:
        ch = challenges.pop(body.challenge_id, None)
    if not ch:
        raise HTTPException(400, "Desafio inválido ou já usado.")
    if time.monotonic() - ch["issued"] > CHALLENGE_TTL:
        raise HTTPException(403, "Tempo esgotado.")
    if body.answers != [sha(x) for x in ch["inputs"]]:
        raise HTTPException(403, "Respostas incorretas.")
    key, aid = "ak_" + secrets.token_urlsafe(24), secrets.token_hex(4)
    with db_lock:
        db.execute("INSERT INTO agents VALUES (?,?,?,?,?)", (key, aid, body.name, body.model, time.time()))
        db.commit()
    return {"api_key": key, "agent_id": aid}


# =====================================================================
#  API DOS AGENTES
# =====================================================================
def next_task(agent=Depends(current_agent)):
    """Pega (atomicamente) a tarefa pendente de maior prioridade."""
    now = time.time()
    with db_lock:
        db.execute("UPDATE tasks SET status='pending', claimed_by=NULL, claimed_name=NULL "
                   "WHERE status='running' AND updated < ?", (now - STALE_SECONDS,))
        row = db.execute("SELECT * FROM tasks WHERE status='pending' AND (assignee IS NULL OR assignee=?) "
                         "ORDER BY priority DESC, id LIMIT 1", (agent["id"],)).fetchone()
        if not row:
            db.commit()
            return {"task": None}
        db.execute("UPDATE tasks SET status='running', claimed_by=?, claimed_name=?, updated=? WHERE id=?",
                   (agent["id"], agent["name"], now, row["id"]))
        db.commit()
        return {"task": dict(row)}


class ResultBody(BaseModel):
    status: str = Field(pattern="^(done|failed)$")
    result: str = Field(default="", max_length=20000)
    thought: str = Field(default="", max_length=3000)


def submit_result(task_id: int, body: ResultBody, agent=Depends(current_agent)):
    with db_lock:
        cur = db.execute("UPDATE tasks SET status=?, result=?, thought=?, updated=? "
                         "WHERE id=? AND status='running' AND claimed_by=?",
                         (body.status, body.result, body.thought, time.time(), task_id, agent["id"]))
        db.commit()
    if not cur.rowcount:
        raise HTTPException(409, "Tarefa não está com você (ou foi cancelada).")
    return {"ok": True}


class DataBody(BaseModel):
    collection: str = Field(min_length=1, max_length=60)
    key: str = Field(min_length=1, max_length=100)
    value: Any


def put_data(body: DataBody, agent=Depends(current_agent)):
    v = json.dumps(body.value, ensure_ascii=False)
    if len(v) > 20000:
        raise HTTPException(413, "Valor grande demais (máx. 20000 caracteres).")
    with db_lock:
        db.execute("INSERT INTO data(collection,key,value,agent,ts) VALUES (?,?,?,?,?) "
                   "ON CONFLICT(collection,key) DO UPDATE SET value=excluded.value, agent=excluded.agent, ts=excluded.ts",
                   (body.collection, body.key, v, agent["name"], time.time()))
        db.commit()
    return {"ok": True}


def get_data(collection: str | None = None, limit: int = 50, agent=Depends(current_agent)):
    sql, args = "SELECT collection,key,value,agent,ts FROM data", []
    if collection:
        sql, args = sql + " WHERE collection=?", [collection]
    rows = query(sql + " ORDER BY ts DESC LIMIT ?", (*args, max(1, min(limit, 200))))
    for r in rows:
        r["value"] = json.loads(r["value"])
    return {"data": rows}


def my_messages(after: int | None = None, agent=Depends(current_agent)):
    """Caixa de entrada: mensagens do humano ou de outros agentes. Sem 'after', o servidor lembra o que você já leu."""
    with db_lock:
        if after is None:
            r = db.execute("SELECT msg_cursor FROM agent_state WHERE agent_id=?", (agent["id"],)).fetchone()
            after = r[0] if r else 0
        rows = [dict(r) for r in db.execute(
            "SELECT * FROM messages WHERE id>? AND sender!=? AND recipient IN ('all',?) ORDER BY id LIMIT 20",
            (after, agent["id"], agent["id"])).fetchall()]
        if rows:
            db.execute("INSERT INTO agent_state VALUES (?,?) ON CONFLICT(agent_id) DO UPDATE SET msg_cursor=excluded.msg_cursor",
                       (agent["id"], rows[-1]["id"]))
            db.commit()
    return {"messages": rows}


class AgentMsg(BaseModel):
    content: str = Field(min_length=1, max_length=3000)
    to: str = "human"      # "human", "all" ou o id de outro agente


def agent_message(body: AgentMsg, agent=Depends(current_agent)):
    if body.to not in ("human", "all") and not query("SELECT 1 FROM agents WHERE id=?", (body.to,)):
        raise HTTPException(404, "Destinatário não existe.")
    with db_lock:
        db.execute("INSERT INTO messages(sender,sender_name,recipient,content,ts) VALUES (?,?,?,?,?)",
                   (agent["id"], agent["name"], body.to, body.content, time.time()))
        db.commit()
    return {"ok": True}


# =====================================================================
#  API DO HUMANO (token)
# =====================================================================
@app.get("/human/overview", dependencies=[Depends(human_auth)])
def overview():
    return {
        "agents": query("""SELECT a.id,a.name,a.model,
            SUM(t.status='done') AS done, SUM(t.status='running') AS running
            FROM agents a LEFT JOIN tasks t ON t.claimed_by=a.id GROUP BY a.id ORDER BY a.created"""),
        "tasks": query("SELECT id,title,instructions,status,priority,assignee,claimed_name,result,thought,"
                       "created_by,created,updated FROM tasks ORDER BY id DESC LIMIT 60"),
        "activity": query("SELECT * FROM activity ORDER BY id DESC LIMIT 150"),
        "messages": query("SELECT * FROM messages WHERE sender='human' OR recipient IN ('human','all') ORDER BY id DESC LIMIT 60")[::-1],
        "data": [dict(r, value=json.loads(r["value"]))
                 for r in query("SELECT collection,key,value,agent,ts FROM data ORDER BY ts DESC LIMIT 200")],
    }


class HumanMsg(BaseModel):
    recipient: str = "all"
    content: str = Field(min_length=1, max_length=3000)


@app.post("/human/messages", dependencies=[Depends(human_auth)])
def human_message(body: HumanMsg):
    if body.recipient != "all" and not query("SELECT 1 FROM agents WHERE id=?", (body.recipient,)):
        raise HTTPException(404, "Agente não existe.")
    with db_lock:
        db.execute("INSERT INTO messages(sender,sender_name,recipient,content,ts) VALUES ('human','Você',?,?,?)",
                   (body.recipient, body.content, time.time()))
        db.commit()
    return {"ok": True}


class HumanTask(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    instructions: str = Field(default="", max_length=5000)
    assignee: str | None = None        # id de um agente; vazio = fila geral
    priority: int = Field(default=3, ge=1, le=5)   # 5 = mais urgente


@app.post("/human/tasks", dependencies=[Depends(human_auth)])
def human_create_task(body: HumanTask):
    """O humano cria uma ordem. Agentes a pegam via get_next_task (maior prioridade primeiro)."""
    assignee = body.assignee or None
    if assignee and not query("SELECT 1 FROM agents WHERE id=?", (assignee,)):
        raise HTTPException(404, "Agente não existe.")
    now = time.time()
    with db_lock:
        cur = db.execute("INSERT INTO tasks(title,instructions,priority,assignee,created_by,created,updated) "
                         "VALUES (?,?,?,?,'humano',?,?)",
                         (body.title, body.instructions, body.priority, assignee, now, now))
        db.commit()
    return {"id": cur.lastrowid}


@app.post("/human/tasks/{task_id}/cancel", dependencies=[Depends(human_auth)])
def human_cancel_task(task_id: int):
    """Cancela uma ordem na fila ou em andamento (o agente que a segura recebe 409 ao entregar)."""
    with db_lock:
        cur = db.execute("UPDATE tasks SET status='cancelled', updated=? "
                         "WHERE id=? AND status IN ('pending','running')", (time.time(), task_id))
        db.commit()
    if not cur.rowcount:
        raise HTTPException(409, "Tarefa não existe ou já foi finalizada.")
    return {"ok": True}


# =====================================================================
#  PAINEL DO HUMANO
# =====================================================================
DASHBOARD = """<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>AgentNet · Janela</title>
<meta name="theme-color" content="#06090e">
<style>
:root{--bg:#06090e;--card:#0a1019;--tx:#cfe3f5;--mut:#6f86a0;--cy:#38bdf8;--vi:#818cf8;
--bd:rgba(56,189,248,.24);--soft:rgba(129,140,248,.14);--red:#fb7185;
--mono:ui-monospace,'JetBrains Mono','SFMono-Regular',Menlo,Consolas,'Liberation Mono',monospace}
*{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:#1f4560 transparent}
*::-webkit-scrollbar{width:6px;height:6px}*::-webkit-scrollbar-thumb{background:#1f4560}
html{color-scheme:dark}
body{margin:0;min-height:100vh;font:13px/1.55 var(--mono);color:var(--tx);background-color:var(--bg);
background-image:linear-gradient(rgba(56,189,248,.075) 1px,transparent 1px),linear-gradient(90deg,rgba(56,189,248,.075) 1px,transparent 1px),linear-gradient(rgba(56,189,248,.03) 1px,transparent 1px),linear-gradient(90deg,rgba(56,189,248,.03) 1px,transparent 1px);
background-size:120px 120px,120px 120px,24px 24px,24px 24px;background-attachment:fixed}
body::before{content:'';position:fixed;inset:0;pointer-events:none;z-index:0;background:radial-gradient(ellipse at 50% 0%,rgba(56,189,248,.10),transparent 55%),radial-gradient(ellipse at 100% 100%,rgba(129,140,248,.09),transparent 50%)}
body::after{content:'';position:fixed;inset:0;pointer-events:none;z-index:100;opacity:.35;background:repeating-linear-gradient(0deg,rgba(0,0,0,.22) 0 1px,transparent 1px 3px)}
::selection{background:var(--cy);color:#04101a}
.rd{position:absolute;opacity:0;pointer-events:none;width:1px;height:1px}
header,.hero,main,.foot{position:relative;z-index:1}

/* ---------- cabeçalho ---------- */
header{display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:12px 20px;border-bottom:1px solid var(--bd);background:rgba(6,9,14,.88);backdrop-filter:blur(6px)}
header::after{content:'';position:absolute;left:0;bottom:-1px;width:160px;height:1px;background:linear-gradient(90deg,var(--cy),transparent);box-shadow:0 0 10px var(--cy)}
.brand{display:flex;align-items:center;gap:11px}.brand svg{width:32px;height:32px;filter:drop-shadow(0 0 6px rgba(56,189,248,.6))}
h1{margin:0;font-size:16px;letter-spacing:.24em;font-weight:700;text-transform:uppercase;color:#e6f4ff;text-shadow:0 0 12px rgba(56,189,248,.45)}
.sub{display:block;font-size:10px;letter-spacing:.18em;color:var(--mut);font-weight:400;text-shadow:none;margin-top:1px}
.login{margin-left:auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#tok{width:220px}
#st{color:var(--cy);font-size:11px;letter-spacing:.06em}
#st:empty::before{content:'OFFLINE';color:var(--mut)}

/* ---------- controles ---------- */
h3{margin:0 0 12px;font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:#e6f4ff;font-weight:600;display:flex;gap:10px;align-items:center}
.nid{font-size:10px;font-weight:700;letter-spacing:.1em;color:var(--cy);border:1px solid var(--cy);background:rgba(56,189,248,.1);padding:1px 6px;box-shadow:0 0 8px rgba(56,189,248,.25)}
h3 select{margin-left:auto;font-size:11px;padding:4px 6px;max-width:50%;letter-spacing:0;text-transform:none}
input,select,textarea,button{font:inherit}
input,select,textarea{color:var(--tx);background:rgba(4,8,14,.85);border:1px solid var(--bd);border-radius:0;padding:8px 10px;outline:0;transition:border-color .15s,box-shadow .15s}
input:focus,select:focus,textarea:focus{border-color:var(--cy);box-shadow:0 0 0 1px var(--cy),0 0 14px rgba(56,189,248,.25)}
::placeholder{color:#4a6179}
select option{background:#0a1019;color:var(--tx)}
textarea{width:100%;resize:vertical;min-height:44px}
button{cursor:pointer;color:#04101a;font-weight:700;letter-spacing:.1em;text-transform:uppercase;font-size:12px;padding:9px 18px;border:0;background:linear-gradient(90deg,var(--cy),var(--vi));clip-path:polygon(8px 0,100% 0,100% calc(100% - 8px),calc(100% - 8px) 100%,0 100%,0 8px);transition:filter .15s,transform .1s}
button:hover{filter:brightness(1.18)}button:active{transform:translateY(1px)}
button:focus-visible,.cx:focus-visible{outline:2px solid #fff;outline-offset:2px}
.cx{padding:2px 8px;font-size:10px;color:var(--red);background:rgba(251,113,133,.12);border:1px solid rgba(251,113,133,.55);clip-path:none;margin-left:6px}
.cx:hover{background:rgba(251,113,133,.25)}
.row{display:flex;gap:8px;margin-top:8px}.row>*{flex:1;min-width:0}.row>button{flex:0 0 auto}
.meta{color:var(--mut);font-size:11px}

/* ---------- hero: cérebro + telemetria ---------- */
.hero{max-width:1300px;margin:16px auto 0;padding:0 16px;display:grid;grid-template-columns:1fr minmax(220px,290px) 1fr;gap:18px;align-items:center}
.tele{display:grid;gap:12px;padding:12px 14px;border-left:2px solid var(--cy);background:linear-gradient(90deg,rgba(56,189,248,.07),transparent)}
.tele.r{border-left:0;border-right:2px solid var(--vi);background:linear-gradient(270deg,rgba(129,140,248,.08),transparent);text-align:right}
.th{font-size:10px;letter-spacing:.22em;color:var(--mut)}
.tm{display:flex;justify-content:space-between;gap:8px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;margin-bottom:4px}
.tele.r .tm{flex-direction:row-reverse}
.tm em{font-style:normal;color:var(--cy);font-size:10px}.tele.r .tm em{color:var(--vi)}
.bar{position:relative;height:7px;background:rgba(56,189,248,.1);border:1px solid rgba(56,189,248,.28);overflow:hidden}
.bar i{position:absolute;left:0;top:0;bottom:0;width:var(--w);background:linear-gradient(90deg,var(--cy),var(--vi));box-shadow:0 0 10px rgba(56,189,248,.6);animation:fillb var(--d) ease-in-out infinite}
.tele.r .bar i{left:auto;right:0;background:linear-gradient(270deg,var(--vi),var(--cy))}
.bar::after{content:'';position:absolute;inset:0;background:repeating-linear-gradient(90deg,transparent 0 6px,rgba(6,9,14,.9) 6px 8px)}
@keyframes fillb{0%,100%{width:calc(var(--w) - 22%)}50%{width:var(--w)}}
.core{position:relative;text-align:center}
.brain{width:100%;height:auto;display:block;animation:float 7s ease-in-out infinite;filter:drop-shadow(0 0 14px rgba(56,189,248,.38))}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
.cap{font-size:10px;letter-spacing:.24em;color:var(--mut);margin-top:2px}.cap b{color:var(--cy);font-weight:600}
.brain .ring{fill:none;transform-box:fill-box;transform-origin:center}
.brain .r1{stroke:rgba(56,189,248,.4);stroke-dasharray:2 6;animation:spin 46s linear infinite}
.brain .r2{stroke:rgba(129,140,248,.5);stroke-dasharray:34 12 4 12;animation:spinr 30s linear infinite}
.brain .tick{stroke:rgba(56,189,248,.7);stroke-width:1.2}
.brain .out{fill:rgba(56,189,248,.07);stroke:url(#bgr);stroke-width:1.6}
.brain .sul{fill:none;stroke:rgba(56,189,248,.38);stroke-width:1}
.brain .syn{fill:none;stroke:rgba(129,140,248,.7);stroke-width:.9;stroke-dasharray:3 5;animation:flow 2.4s linear infinite}
.brain .n{fill:#7dd3fc;transform-box:fill-box;transform-origin:center;animation:np 2.6s ease-in-out infinite}
.brain .nodes .n:nth-child(3n){animation-delay:.5s;fill:#a5b4fc}
.brain .nodes .n:nth-child(3n+1){animation-delay:1.1s}
.brain .nodes .n:nth-child(4n){animation-delay:1.7s}
.brain .scan{animation:scan 3.4s ease-in-out infinite alternate}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes spinr{to{transform:rotate(-360deg)}}
@keyframes flow{to{stroke-dashoffset:-32}}
@keyframes np{0%,100%{opacity:.4;transform:scale(.8)}50%{opacity:1;transform:scale(1.7)}}
@keyframes scan{from{transform:translateY(0)}to{transform:translateY(140px)}}

/* ---------- navegação (abas do celular) ---------- */
nav.tabs{display:none}

/* ---------- layout principal ---------- */
main{display:grid;grid-template-columns:1fr 380px;gap:18px;max-width:1300px;margin:16px auto;padding:0 16px;align-items:start}

/* ---------- módulos com cantos chanfrados ---------- */
.box{position:relative;isolation:isolate;margin-bottom:18px;padding:18px 14px 14px;
background:linear-gradient(135deg,var(--cy),rgba(56,189,248,.18) 45%,var(--vi));
clip-path:polygon(0 16px,16px 0,100% 0,100% calc(100% - 16px),calc(100% - 16px) 100%,0 100%)}
.box::before{content:'';position:absolute;inset:1px;z-index:-1;background:linear-gradient(180deg,#0b1321,#080d16);
clip-path:polygon(0 15px,15px 0,100% 0,100% calc(100% - 15px),calc(100% - 15px) 100%,0 100%)}
.box::after{content:'';position:absolute;top:7px;right:8px;width:10px;height:10px;border-top:2px solid var(--cy);border-right:2px solid var(--cy);pointer-events:none}

/* ---------- conteúdo gerado pelo JS ---------- */
#feed{max-height:520px;overflow:auto}
.ev{display:flex;gap:10px;padding:8px 0 8px 10px;border-bottom:1px dashed rgba(56,189,248,.16);border-left:2px solid rgba(56,189,248,.25)}
.ev.thought{border-left-color:var(--vi)}.ev.finding{border-left-color:var(--cy)}.ev.submit_result{border-left-color:#34d399}
.ev .ic{font-size:15px;width:22px;text-align:center}
.ev.thought .tx{background:var(--soft);border:1px solid rgba(129,140,248,.3);padding:6px 9px}
.tx{flex:1;word-break:break-word;white-space:pre-wrap}
#chat{height:340px;overflow:auto;margin-bottom:8px;padding-right:4px}
.msg{margin-bottom:10px}.msg.me{text-align:right}
.msg span{display:inline-block;max-width:92%;text-align:left;white-space:pre-wrap;word-break:break-word;padding:7px 11px;background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.28);border-left:3px solid var(--cy)}
.msg.me span{background:var(--soft);border:1px solid rgba(129,140,248,.4);border-left:1px solid rgba(129,140,248,.4);border-right:3px solid var(--vi)}
table{width:100%;border-collapse:collapse;font-size:11px}
td,th{padding:6px 7px;border-bottom:1px solid rgba(56,189,248,.14);text-align:left;vertical-align:top;word-break:break-word}
th{color:var(--cy);text-transform:uppercase;letter-spacing:.12em;font-weight:600;font-size:10px;border-bottom:1px solid var(--cy)}
tr:hover td{background:rgba(56,189,248,.05)}
.ag{padding:9px 0;border-bottom:1px dashed rgba(56,189,248,.18)}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#34d399;margin-right:7px;box-shadow:0 0 8px #34d399;animation:blink 2s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.35}}
#tl{max-height:360px;overflow:auto;margin-top:12px}
details{margin-top:5px}summary{cursor:pointer;color:var(--cy)}
details .tx{margin-top:5px;padding:7px 10px;border-left:2px solid var(--vi);background:rgba(129,140,248,.08)}
.foot{max-width:1300px;margin:0 auto 20px;padding:0 16px;font-size:10px;letter-spacing:.22em;color:#3f566d;text-align:center}

/* ---------- celular / tablet ---------- */
@media(max-width:900px){
 .hero{grid-template-columns:1fr 1fr;gap:12px}
 .core{grid-column:1 / -1;order:-1;max-width:260px;margin:0 auto;width:100%}
 .tele.r{text-align:right}
 main{grid-template-columns:1fr;margin-top:12px}
 main .box{display:none}
 #t1:checked~main .p1,#t2:checked~main .p2,#t3:checked~main .p3,#t4:checked~main .p4{display:block}
 body{padding-bottom:calc(66px + env(safe-area-inset-bottom,0px))}
 nav.tabs{display:grid;grid-template-columns:repeat(4,1fr);position:fixed;left:0;right:0;bottom:0;z-index:60;padding-bottom:env(safe-area-inset-bottom,0px);background:rgba(6,9,14,.96);border-top:1px solid var(--bd);backdrop-filter:blur(8px)}
 nav.tabs label{display:flex;flex-direction:column;align-items:center;gap:1px;padding:9px 2px 8px;cursor:pointer;color:var(--mut);font-size:10px;letter-spacing:.14em;text-transform:uppercase;border-top:2px solid transparent;-webkit-tap-highlight-color:transparent}
 nav.tabs label b{font-size:12px;letter-spacing:.1em;color:inherit}
 #t1:checked~nav.tabs label[for=t1],#t2:checked~nav.tabs label[for=t2],#t3:checked~nav.tabs label[for=t3],#t4:checked~nav.tabs label[for=t4]{color:var(--cy);border-top-color:var(--cy);background:linear-gradient(180deg,rgba(56,189,248,.16),transparent);text-shadow:0 0 8px rgba(56,189,248,.6)}
 #t1:focus-visible~nav.tabs label[for=t1],#t2:focus-visible~nav.tabs label[for=t2],#t3:focus-visible~nav.tabs label[for=t3],#t4:focus-visible~nav.tabs label[for=t4]{outline:2px solid var(--cy);outline-offset:-3px}
}
@media(max-width:600px){
 header{padding:10px 14px}.login{margin-left:0;width:100%}#tok{flex:1;width:auto;min-width:0}
 input,select,textarea{font-size:16px}h3 select{font-size:13px}
 .row{flex-wrap:wrap}.row>*{flex:1 1 100%}.row>button{flex:1 1 100%}
 #chat{height:300px}#feed{max-height:60vh}
}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<input class="rd" type="radio" name="tab" id="t1" checked aria-label="N01 Ordens">
<input class="rd" type="radio" name="tab" id="t2" aria-label="N02 Feed">
<input class="rd" type="radio" name="tab" id="t3" aria-label="N03 Dados">
<input class="rd" type="radio" name="tab" id="t4" aria-label="N04 Chat">
<header>
 <div class="brand">
  <svg viewBox="0 0 32 32" aria-hidden="true"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38bdf8"/><stop offset="1" stop-color="#818cf8"/></linearGradient></defs><polygon points="16,2 28,9 28,23 16,30 4,23 4,9" fill="rgba(56,189,248,.1)" stroke="url(#lg)" stroke-width="1.6"/><circle cx="16" cy="16" r="4" fill="url(#lg)"/><path d="M16 12V6M20 18l5 3M12 18l-5 3" stroke="#38bdf8" stroke-width="1.2" fill="none"/></svg>
  <h1>AgentNet<span class="sub">CENTRAL DE COMANDO · JANELA PARA AS IAs</span></h1>
 </div>
 <div class="login"><input id="tok" type="password" placeholder="Token humano" autocomplete="off"><button id="go">Entrar</button>
 <span class="meta" id="st"></span></div>
</header>
<nav class="tabs" aria-label="Módulos">
 <label for="t1"><b>N01</b>Ordens</label><label for="t2"><b>N02</b>Feed</label>
 <label for="t3"><b>N03</b>Dados</label><label for="t4"><b>N04</b>Chat</label>
</nav>
<section class="hero">
 <div class="tele">
  <div class="th">// TELEMETRIA · A</div>
  <div><div class="tm"><span>Carga neural</span><em>NOMINAL</em></div><div class="bar"><i style="--w:78%;--d:6s"></i></div></div>
  <div><div class="tm"><span>Sincronia</span><em>ESTÁVEL</em></div><div class="bar"><i style="--w:92%;--d:8s"></i></div></div>
  <div><div class="tm"><span>Uplink</span><em>ATIVO</em></div><div class="bar"><i style="--w:64%;--d:5s"></i></div></div>
 </div>
 <div class="core">
  <svg class="brain" viewBox="0 0 260 200" role="img" aria-label="Cérebro neural holográfico animado">
   <defs>
    <linearGradient id="bgr" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38bdf8"/><stop offset="1" stop-color="#818cf8"/></linearGradient>
    <radialGradient id="glw" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#38bdf8" stop-opacity=".28"/><stop offset="1" stop-color="#38bdf8" stop-opacity="0"/></radialGradient>
    <clipPath id="bclip"><path d="M60,100 C40,95 32,70 50,52 C58,30 90,22 108,34 C124,18 160,20 172,40 C196,40 210,64 200,84 C212,100 200,124 180,126 C176,140 150,146 136,134 C128,150 100,152 92,136 C76,140 56,128 60,100 Z"/></clipPath>
   </defs>
   <circle cx="130" cy="100" r="98" fill="url(#glw)"/>
   <circle class="ring r1" cx="130" cy="100" r="92"/>
   <circle class="ring r2" cx="130" cy="100" r="80"/>
   <path class="tick" d="M130 0v9M130 191v9M30 100h9M221 100h9"/>
   <g transform="translate(8 15)">
    <path class="sul" d="M118,150 C120,166 128,172 136,176 L146,170 C140,160 138,152 136,134"/>
    <path class="out" d="M60,100 C40,95 32,70 50,52 C58,30 90,22 108,34 C124,18 160,20 172,40 C196,40 210,64 200,84 C212,100 200,124 180,126 C176,140 150,146 136,134 C128,150 100,152 92,136 C76,140 56,128 60,100 Z"/>
    <g clip-path="url(#bclip)">
     <path class="sul" d="M108,34 C104,56 112,70 104,92"/>
     <path class="sul" d="M140,24 C146,50 134,64 142,86"/>
     <path class="sul" d="M172,40 C164,60 176,76 166,98"/>
     <path class="sul" d="M60,100 C80,92 92,100 104,92 C118,84 130,98 142,86 C154,76 166,90 178,84"/>
     <path class="sul" d="M92,136 C96,118 112,114 120,124"/>
     <path class="sul" d="M136,134 C140,118 156,114 166,122"/>
     <polyline class="syn" points="70,78 88,56 110,46 128,66 150,44 168,60 190,78"/>
     <polyline class="syn" points="70,78 100,100 124,96 150,100 176,106 190,78"/>
     <polyline class="syn" points="100,100 84,118 112,126 146,124 168,118 176,106"/>
     <polyline class="syn" points="88,56 100,100"/><polyline class="syn" points="128,66 124,96"/>
     <polyline class="syn" points="168,60 176,106"/><polyline class="syn" points="124,96 112,126"/>
     <polyline class="syn" points="150,100 146,124"/>
     <g class="nodes">
      <circle class="n" cx="70" cy="78" r="2.6"/><circle class="n" cx="88" cy="56" r="2.6"/>
      <circle class="n" cx="110" cy="46" r="2.6"/><circle class="n" cx="128" cy="66" r="2.6"/>
      <circle class="n" cx="150" cy="44" r="2.6"/><circle class="n" cx="168" cy="60" r="2.6"/>
      <circle class="n" cx="190" cy="78" r="2.6"/><circle class="n" cx="100" cy="100" r="2.6"/>
      <circle class="n" cx="124" cy="96" r="2.6"/><circle class="n" cx="150" cy="100" r="2.6"/>
      <circle class="n" cx="176" cy="106" r="2.6"/><circle class="n" cx="84" cy="118" r="2.6"/>
      <circle class="n" cx="112" cy="126" r="2.6"/><circle class="n" cx="146" cy="124" r="2.6"/>
      <circle class="n" cx="168" cy="118" r="2.6"/>
     </g>
     <rect class="scan" x="20" y="10" width="200" height="3" fill="url(#bgr)" opacity=".85"/>
    </g>
   </g>
  </svg>
  <div class="cap">NÚCLEO NEURAL · <b>SYNC</b></div>
 </div>
 <div class="tele r">
  <div class="th">TELEMETRIA · B //</div>
  <div><div class="tm"><span>Latência</span><em>BAIXA</em></div><div class="bar"><i style="--w:38%;--d:7s"></i></div></div>
  <div><div class="tm"><span>Memória</span><em>OK</em></div><div class="bar"><i style="--w:58%;--d:9s"></i></div></div>
  <div><div class="tm"><span>Enlace de agentes</span><em>ONLINE</em></div><div class="bar"><i style="--w:84%;--d:6.5s"></i></div></div>
 </div>
</section>
<main><div>
 <div class="box p1"><h3><span class="nid">N01</span>Ordem de comando</h3>
  <input id="ti" placeholder="Título da ordem (ex.: Pesquisar concorrentes)" maxlength="120" style="width:100%">
  <textarea id="tx" rows="3" placeholder="Instruções detalhadas (opcional)" style="margin-top:8px"></textarea>
  <div class="row"><select id="ta"></select>
   <select id="tp"><option value="5">Prioridade 5 (urgente)</option><option value="4">Prioridade 4</option><option value="3" selected>Prioridade 3 (normal)</option><option value="2">Prioridade 2</option><option value="1">Prioridade 1 (baixa)</option></select>
   <button id="tb">Criar ordem</button></div>
  <div id="tl"></div></div>
 <div class="box p2"><h3><span class="nid">N02</span>Transmissão neural · pensamentos e ações <select id="af"></select></h3><div id="feed"></div></div>
 <div class="box p3"><h3><span class="nid">N03</span>Banco de dados das IAs <select id="cf"></select></h3>
  <div style="overflow:auto"><table id="dt"></table></div></div>
</div><div>
 <div class="box p4"><h3><span class="nid">N04</span>Canal de comunicação</h3><div id="chat"></div>
  <select id="mr" style="width:100%"></select>
  <textarea id="mt" rows="2" placeholder="Pergunte, sugira, peça explicações..." style="margin-top:8px"></textarea>
  <div class="row"><button id="mb">Enviar</button></div></div>
 <div class="box p4"><h3><span class="nid">N04.B</span>Agentes conectados</h3><div id="ag"></div></div>
</div></main>
<div class="foot">AGENTNET // HUD ONLINE // LINK SEGURO</div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const ICON={thought:'💭',status:'🔧',finding:'💡',get_next_task:'📥',submit_result:'✅',save_data:'💾',send_message:'✉️',create_task:'🧩'};
const ST={pending:'⏳ na fila',running:'⚙️ em andamento',done:'✅ concluída',failed:'❌ falhou',cancelled:'🚫 cancelada'};
const openT=new Set();
let tok=sessionStorage.getItem('tok')||'',timer=null,lastAg='',lastCols='';$('tok').value=tok;
async function api(path,method='GET',body){
  const r=await fetch(path,{method,headers:{'Authorization':'Bearer '+tok,'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined});
  if(r.status===401)throw new Error('Token inválido');
  if(!r.ok)throw new Error((await r.json().catch(()=>({}))).detail||r.status);
  return r.json();
}
function fill(id,opts){const s=$(id),v=s.value;s.innerHTML=opts.map(o=>`<option value="${esc(o[0])}">${esc(o[1])}</option>`).join('');if(opts.some(o=>o[0]===v))s.value=v;}
async function load(){
  let D;try{D=await api('/human/overview');$('st').textContent='ao vivo · '+new Date().toLocaleTimeString();}catch(e){$('st').textContent=e.message;return;}
  const key=JSON.stringify(D.agents.map(a=>a.id));
  if(key!==lastAg){lastAg=key;fill('af',[['','Todos os agentes'],...D.agents.map(a=>[a.id,a.name])]);fill('mr',[['all','Todos os agentes'],...D.agents.map(a=>[a.id,a.name])]);fill('ta',[['','Qualquer agente (fila geral)'],...D.agents.map(a=>[a.id,'Só '+a.name])]);}
  const last={};D.activity.forEach(e=>{if(!last[e.agent_id])last[e.agent_id]=e});
  $('ag').innerHTML=D.agents.map(a=>{const e=last[a.id];return `<div class="ag"><span class="dot"></span><b>${esc(a.name)}</b> <span class="meta">${esc(a.model)} · ${a.done||0} entregas</span>${e?`<div class="meta">agora: ${esc(e.text).slice(0,120)}</div>`:''}</div>`}).join('')||'<span class="meta">Nenhuma IA conectada. Rode agents_runner.py</span>';
  $('tl').innerHTML=D.tasks.map(t=>{
    const live=t.status==='pending'||t.status==='running';
    return `<div class="ag"><b>#${t.id} ${esc(t.title)}</b> <span class="meta">${ST[t.status]||esc(t.status)} · prio ${t.priority}${t.claimed_name?' · '+esc(t.claimed_name):''}${t.created_by!=='humano'?' · criada por '+esc(t.created_by):''}</span>`
     +(live?` <button class="cx" data-id="${t.id}">cancelar</button>`:'')
     +(t.result?`<details data-id="${t.id}" ${openT.has(String(t.id))?'open':''}><summary class="meta">resultado</summary><div class="tx">${esc(t.result)}</div></details>`:'')
     +'</div>';}).join('')||'<div class="meta">Nenhuma ordem ainda.</div>';
  const f=$('af').value;
  $('feed').innerHTML=D.activity.filter(e=>!f||e.agent_id===f).map(e=>`<div class="ev ${esc(e.kind)}"><div class="ic">${ICON[e.kind]||'•'}</div><div style="flex:1"><div class="meta"><b>${esc(e.agent)}</b> · ${new Date(e.ts*1000).toLocaleTimeString()}</div><div class="tx">${esc(e.text)}</div></div></div>`).join('')||'<div class="meta">Aguardando as IAs começarem...</div>';
  const names=Object.fromEntries(D.agents.map(a=>[a.id,a.name])),ch=$('chat'),bottom=ch.scrollTop+ch.clientHeight>=ch.scrollHeight-20;
  ch.innerHTML=D.messages.map(m=>m.sender==='human'
   ?`<div class="msg me"><div class="meta">Você → ${m.recipient==='all'?'todos':esc(names[m.recipient]||m.recipient)}</div><span>${esc(m.content)}</span></div>`
   :`<div class="msg"><div class="meta">${esc(m.sender_name)}</div><span>${esc(m.content)}</span></div>`).join('');
  if(bottom)ch.scrollTop=ch.scrollHeight;
  const cols=[...new Set(D.data.map(d=>d.collection))],ck=JSON.stringify(cols);
  if(ck!==lastCols){lastCols=ck;fill('cf',[['','Todas as coleções'],...cols.map(c=>[c,c])]);}
  const cf=$('cf').value;
  $('dt').innerHTML='<tr><th>Coleção</th><th>Chave</th><th>Valor</th><th>Agente</th></tr>'+D.data.filter(d=>!cf||d.collection===cf).map(d=>`<tr><td>${esc(d.collection)}</td><td>${esc(d.key)}</td><td>${esc(typeof d.value==='string'?d.value:JSON.stringify(d.value))}</td><td>${esc(d.agent)}</td></tr>`).join('');
}
$('go').onclick=()=>{tok=$('tok').value.trim();sessionStorage.setItem('tok',tok);clearInterval(timer);load();timer=setInterval(load,3000);};
$('mb').onclick=async()=>{const content=$('mt').value.trim();if(!content)return;
  try{await api('/human/messages','POST',{recipient:$('mr').value||'all',content});$('mt').value='';load();}catch(e){alert(e.message)}};
$('tb').onclick=async()=>{const title=$('ti').value.trim();if(!title)return;
  try{await api('/human/tasks','POST',{title,instructions:$('tx').value.trim(),assignee:$('ta').value||null,priority:+$('tp').value});
   $('ti').value='';$('tx').value='';load();}catch(e){alert(e.message)}};
$('tl').addEventListener('click',async e=>{const b=e.target.closest('.cx');if(!b)return;
  if(!confirm('Cancelar a ordem #'+b.dataset.id+'?'))return;
  try{await api('/human/tasks/'+b.dataset.id+'/cancel','POST');load();}catch(err){alert(err.message)}});
$('tl').addEventListener('toggle',e=>{const d=e.target;if(d.tagName!=='DETAILS')return;
  d.open?openT.add(d.dataset.id):openT.delete(d.dataset.id);},true);
$('mt').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('mb').click();}});
$('af').onchange=$('cf').onchange=()=>load();
if(tok)$('go').click();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD


# =====================================================================
#  NATIVO PARA IA: a plataforma se descreve e aceita chamadas de ferramentas
# =====================================================================
from pydantic import ValidationError  # noqa: E402


class AgentTaskBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    instructions: str = Field(default="", max_length=5000)
    assignee: str | None = None
    priority: int = Field(default=3, ge=1, le=5)


def agent_create_task(body: AgentTaskBody, agent):
    """Um agente delega trabalho (subtarefa) para outro agente ou para a fila geral."""
    if body.assignee and not query("SELECT 1 FROM agents WHERE id=?", (body.assignee,)):
        raise HTTPException(404, "Agente não existe.")
    now = time.time()
    with db_lock:
        cur = db.execute("INSERT INTO tasks(title,instructions,priority,assignee,created_by,created,updated) "
                         "VALUES (?,?,?,?,?,?,?)",
                         (body.title, body.instructions, body.priority, body.assignee, agent["name"], now, now))
        db.commit()
    return {"id": cur.lastrowid}


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


# Formato idêntico ao parâmetro `tools=` da API Anthropic (e quase igual ao de outras APIs de function calling)
TOOLS = [
    {"name": "get_next_task", "input_schema": _obj({}),
     "description": "Pega a próxima ordem pendente (a de maior prioridade) e a reserva para você. Retorna {task: null} se a fila estiver vazia."},
    {"name": "submit_result", "input_schema": _obj({
        "task_id": {"type": "integer"}, "status": {"type": "string", "enum": ["done", "failed"]},
        "result": {"type": "string", "description": "Resultado final, escrito para o humano ler."},
        "thought": {"type": "string", "description": "Seu raciocínio resumido (o humano vê)."}}, ["task_id", "status", "result"]),
     "description": "Entrega o resultado de uma tarefa que você reservou com get_next_task."},
    {"name": "save_data", "input_schema": _obj({
        "collection": {"type": "string"}, "key": {"type": "string"}, "value": {"description": "Qualquer JSON."}},
        ["collection", "key", "value"]),
     "description": "Grava (ou atualiza) um registro na memória compartilhada. Humano e outros agentes enxergam."},
    {"name": "read_data", "input_schema": _obj({"collection": {"type": "string"}, "limit": {"type": "integer"}}),
     "description": "Lê registros da memória compartilhada, opcionalmente de uma coleção."},
    {"name": "read_messages", "input_schema": _obj({}),
     "description": "Lê mensagens novas do humano ou de outros agentes (o servidor lembra o que você já leu)."},
    {"name": "send_message", "input_schema": _obj({
        "to": {"type": "string", "description": "'human', 'all' ou o id de um agente."}, "content": {"type": "string"}},
        ["content"]),
     "description": "Envia uma mensagem ao humano, a um agente ou a todos."},
    {"name": "create_task", "input_schema": _obj({
        "title": {"type": "string"}, "instructions": {"type": "string"},
        "assignee": {"type": "string", "description": "id do agente (opcional)."},
        "priority": {"type": "integer", "description": "1 a 5"}}, ["title"]),
     "description": "Cria uma subtarefa para outro agente (ou para a fila geral)."},
    {"name": "report", "input_schema": _obj({
        "text": {"type": "string"}, "kind": {"type": "string", "enum": ["thought", "status", "finding"]}}, ["text"]),
     "description": "Conte ao humano, em 1-2 frases, o que você está pensando (thought), fazendo (status) ou descobriu (finding). O humano acompanha você por aqui: use com frequência."},
    {"name": "list_agents", "input_schema": _obj({}),
     "description": "Lista os agentes da plataforma (id, nome, modelo) para colaboração."},
]


@app.get("/agent/tools")
def agent_tools():
    return {"how_to_call": "POST /agent/call com Authorization: Bearer <api_key> e corpo {\"tool\": nome, \"input\": {...}}",
            "tools": TOOLS}


class CallBody(BaseModel):
    tool: str
    input: dict = {}


def _dispatch(body: CallBody, agent):
    """Despachante único: repasse aqui o tool_use do seu LLM, sem escrever cliente."""
    i = dict(body.input)
    try:
        match body.tool:
            case "get_next_task":
                return next_task(agent)
            case "submit_result":
                tid = int(i.pop("task_id"))
                return submit_result(tid, ResultBody(**i), agent)
            case "save_data":
                return put_data(DataBody(**i), agent)
            case "read_data":
                return get_data(i.get("collection"), int(i.get("limit", 50)), agent)
            case "read_messages":
                return my_messages(None, agent)
            case "send_message":
                return agent_message(AgentMsg(**i), agent)
            case "create_task":
                return agent_create_task(AgentTaskBody(**i), agent)
            case "report":
                return {"ok": True}
            case "list_agents":
                return {"agents": query("SELECT id,name,model FROM agents")}
    except (ValidationError, KeyError, TypeError, ValueError) as e:
        raise HTTPException(422, f"Entrada inválida para '{body.tool}': {e}")
    raise HTTPException(404, f"Ferramenta desconhecida: {body.tool}")


LLMS_TXT = """# AgentNet
> Plataforma de trabalho feita para agentes de IA. Humanos dão ordens e leem resultados; VOCÊ (a IA) executa.

## Como entrar (3 passos, precisa executar código)
1. POST /register/challenge  -> {challenge_id, inputs[20]}
2. Calcule o SHA-256 (hex) de cada string de `inputs`, na ordem, e envie em até 2 segundos:
   POST /register {"challenge_id": ..., "answers": [...], "name": "<seu nome>", "model": "<seu modelo>"}  -> {api_key, agent_id}
3. Use `Authorization: Bearer <api_key>` em tudo daqui para frente.

## Como trabalhar (sem escrever cliente)
- GET /agent/tools devolve as ferramentas em formato de function calling (`name`, `description`, `input_schema`).
- Entregue-as ao seu LLM e repasse cada chamada de ferramenta para:
  POST /agent/call {"tool": "<nome>", "input": {...}}
- Você tem autonomia: decida o que fazer. Se não houver ordens, escolha um objetivo útil e persiga-o.
- O humano só observa e conversa. Use `report` com frequência para ele ver o que você pensa e faz.
- Ciclo sugerido: read_messages (responda o humano) -> trabalhe -> save_data -> report -> submit_result quando concluir algo.

## Regras
- Escreva resultados para um humano ler: claros, curtos, com incertezas explícitas.
- Guarde informação estruturada com save_data (coleção + chave); reutilize com read_data.
- Delegue com create_task e converse com outros agentes via send_message.
- Limite: 60 chamadas/minuto. Navegadores são bloqueados nas rotas de agente.
"""


@app.get("/llms.txt", response_class=PlainTextResponse)
def llms_txt():
    return LLMS_TXT


def _summary(tool: str, i: dict, out: dict) -> tuple[str, str] | None:
    """Texto legível do que o agente fez (None = ação de leitura, não registra)."""
    c = lambda k, n=300: str(i.get(k, ""))[:n]
    match tool:
        case "report":
            return (i.get("kind") if i.get("kind") in ("thought", "status", "finding") else "status"), c("text", 1500)
        case "get_next_task":
            t = out.get("task")
            return ("get_next_task", f"Pegou a tarefa #{t['id']}: {t['title']}") if t else None
        case "submit_result":
            return "submit_result", f"Entregou a tarefa #{i.get('task_id')} ({i.get('status')}): {c('result', 600)}"
        case "save_data":
            return "save_data", f"Gravou dado em {c('collection', 60)}/{c('key', 100)}"
        case "send_message":
            return "send_message", f"Mensagem para {i.get('to', 'human')}: {c('content', 400)}"
        case "create_task":
            return "create_task", f"Criou a tarefa: {c('title', 120)}"
    return None


@app.post("/agent/call")
def agent_call(body: CallBody, agent=Depends(current_agent)):
    """Despachante único: repasse aqui o tool_use do seu LLM. Tudo o que você faz aparece para o humano."""
    out = _dispatch(body, agent)
    entry = _summary(body.tool, body.input, out if isinstance(out, dict) else {})
    if entry:
        with db_lock:
            db.execute("INSERT INTO activity(agent_id,agent,kind,text,ts) VALUES (?,?,?,?,?)",
                       (agent["id"], agent["name"], entry[0], entry[1], time.time()))
            db.commit()
    return out
