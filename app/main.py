"""
Model Vault — catalogue + downloader for large Hugging Face model backups.

Runs in Docker on a NAS or any Linux box. Everything lives under VAULT_DATA
(mounted from the storage folder you choose):

    <org>/<name>/                 one folder per Hugging Face model repo
    _datasets/<org>/<name>/       dataset repos
    _spaces/<org>/<name>/         space repos
    <any folder>/                 manually copied folders show as "unmanaged"
    .vault/                       app state (jobs, settings, logs, HF cache)

Each managed model folder has a .vault.json manifest describing where it came
from, which files were fetched, licence, notes, etc.
"""
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from huggingface_hub import HfApi
from huggingface_hub.utils import filter_repo_objects

# --------------------------------------------------------------------------- paths
DATA = Path(os.environ.get("VAULT_DATA", "/data"))
STATE = DATA / ".vault"
LOGS = STATE / "logs"
JOBS_FILE = STATE / "jobs.json"
SETTINGS_FILE = STATE / "settings.json"
SHARE_PREFIX = os.environ.get("VAULT_SHARE_PREFIX", "").rstrip("\\/")   # optional network path, display only
HOST_PATH = (os.environ.get("VAULT_HOST_PATH") or str(DATA)).rstrip("/")  # storage folder on the host, display only
MANIFEST = ".vault.json"
APP_DIR = Path(__file__).resolve().parent
FETCH_SCRIPT = APP_DIR / "fetch.py"
TYPE_DIRS = {"dataset": "_datasets", "space": "_spaces"}
DOC_PATTERNS = ["README.md", "LICENSE*", "LICENCE*", "USE_POLICY*", "NOTICE*", "*.md"]
MAX_RETRIES = 5
GB = 1_000_000_000

for d in (STATE, LOGS):
    d.mkdir(parents=True, exist_ok=True)

lock = threading.RLock()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------- settings
DEFAULT_SETTINGS = {
    "token": "",
    "token_user": "",
    "reserve_gb": 1000,        # always keep this much disk space free
    "window_start": None,      # hour 0-23, None = any time
    "window_end": None,
    "max_workers": 8,
    "keep_docs": True,
}


def get_settings():
    s = dict(DEFAULT_SETTINGS)
    s.update(load_json(SETTINGS_FILE, {}))
    return s


def hf_api():
    return HfApi(token=get_settings()["token"] or None)


def in_window():
    s = get_settings()
    a, b = s.get("window_start"), s.get("window_end")
    if a is None or b is None or a == b:
        return True
    h = datetime.now().hour
    return a <= h < b if a < b else (h >= a or h < b)


# --------------------------------------------------------------------------- jobs
jobs: list = load_json(JOBS_FILE, [])
for _j in jobs:
    if _j.get("state") == "downloading":
        _j["state"] = "queued"
        _j["note"] = "Resumed after restart"
current = {"job": None, "proc": None, "log": None}


def save_jobs():
    with lock:
        clean = [{k: v for k, v in j.items() if not k.startswith("_")} for j in jobs]
        save_json(JOBS_FILE, clean)


def find_job(job_id):
    for j in jobs:
        if j["id"] == job_id:
            return j
    raise HTTPException(404, "Job not found")


# ------------------------------------------------------------------ input parsing
HF_URL = re.compile(
    r"^https?://(?:www\.)?(?:huggingface\.co|hf\.co)/(?:(datasets|spaces)/)?"
    r"([\w.\-]+)/([\w.\-]+)(?:/(tree|blob|resolve)/([^/\s?#]+)(?:/([^?#]+))?)?/?(?:[?#].*)?$"
)
REPO_ID = re.compile(r"^(?:(datasets|spaces|models)/)?([\w.\-]+)/([\w.\-]+)$")
TYPE_MAP = {"datasets": "dataset", "spaces": "space", "models": "model", None: "model"}


def apply_repo(token: str, item: dict):
    token = token.strip().strip("'\"")
    m = HF_URL.match(token)
    if m:
        kind, org, name, mode, rev, sub = m.groups()
        item["repo_type"] = TYPE_MAP[kind]
        item["repo_id"] = f"{org}/{name}"
        if rev and rev != "main":
            item["revision"] = rev
        if sub:
            sub = sub.rstrip("/")
            item["include"].append(sub if mode in ("blob", "resolve") else sub + "/*")
        return
    m = REPO_ID.match(token)
    if m:
        kind, org, name = m.groups()
        item["repo_type"] = TYPE_MAP[kind]
        item["repo_id"] = f"{org}/{name}"
        return
    raise ValueError(f"Couldn't recognise '{token}' as a Hugging Face repo (expected org/name or a huggingface.co link)")


def parse_line(line: str):
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    item = {"input": line, "repo_type": "model", "repo_id": None, "revision": None,
            "include": [], "exclude": []}
    first = line.split()[0].lower()
    if first in ("hf", "huggingface-cli", "huggingface_cli"):
        try:
            toks = shlex.split(line)
        except ValueError:
            toks = line.split()
        toks = toks[1:]
        if toks and toks[0] == "download":
            toks = toks[1:]
        positional, cur, i = [], None, 0
        while i < len(toks):
            t = toks[i]
            if t.startswith("--"):
                key, has_eq, val = t[2:].partition("=")
                cur = None
                if key in ("include", "exclude"):
                    if has_eq:
                        item[key].append(val)
                    cur = key
                elif key in ("revision", "repo-type"):
                    if not has_eq:
                        i += 1
                        val = toks[i] if i < len(toks) else ""
                    if key == "revision":
                        item["revision"] = val or None
                    else:
                        item["repo_type"] = val or "model"
                elif key in ("local-dir", "cache-dir", "token", "max-workers", "local-dir-use-symlinks", "etag-timeout"):
                    if not has_eq:
                        i += 1
            elif t.startswith("-") and len(t) > 1:
                cur = None
            elif cur in ("include", "exclude"):
                item[cur].append(t)
            else:
                positional.append(t)
            i += 1
        if not positional:
            raise ValueError("No repository found in that command")
        repo_type = item["repo_type"]
        apply_repo(positional[0], item)
        if repo_type != "model":
            item["repo_type"] = repo_type
        item["include"] += positional[1:]
    else:
        apply_repo(line.split()[0], item)
    return item


# --------------------------------------------------------------- repo inspection
QUANT_RE = re.compile(
    r"(?i)(?:^|[-_./])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|TQ\d_\d|BF16|F16|FP16|F32|FP8|MXFP4(?:_MOE)?))(?=[-_./]|$)"
)


def quant_of(path: str):
    base = path.rsplit("/", 1)[-1]
    if base.lower().startswith("mmproj"):
        return "mmproj (vision add-on)"
    found = QUANT_RE.findall(path[: -len(".gguf")] if path.lower().endswith(".gguf") else path)
    return found[-1].upper() if found else "other"


def formats_of(paths, tags=()):
    fm = set()
    for p in paths:
        pl = p.lower()
        if pl.endswith(".gguf"):
            fm.add("GGUF")
        elif pl.endswith(".safetensors"):
            fm.add("Safetensors")
        elif pl.endswith((".bin", ".pt", ".pth")) and not pl.endswith(("tokenizer.bin", "training_args.bin")):
            fm.add("PyTorch")
        elif pl.endswith(".onnx"):
            fm.add("ONNX")
        elif pl.endswith(".parquet"):
            fm.add("Parquet")
    for t in tags or ():
        tl = t.lower()
        if tl in ("mlx", "gptq", "awq", "exl2"):
            fm.add(tl.upper() if tl != "mlx" else "MLX")
    return sorted(fm)


def gguf_groups(files):
    groups = {}
    for f in files:
        if not f["p"].lower().endswith(".gguf"):
            continue
        q = quant_of(f["p"])
        g = groups.setdefault(q, {"name": q, "bytes": 0, "files": []})
        g["bytes"] += f["s"]
        g["files"].append(f["p"])
    out = []
    for g in groups.values():
        dirs = {p.rsplit("/", 1)[0] if "/" in p else "" for p in g["files"]}
        patterns = None
        if len(dirs) == 1:
            d = next(iter(dirs))
            if d:
                in_dir = [f["p"] for f in files if f["p"].startswith(d + "/")]
                if set(in_dir) == set(g["files"]):
                    patterns = [d + "/*"]
        g["patterns"] = patterns or sorted(g["files"])
        g["count"] = len(g["files"])
        del g["files"]
        out.append(g)
    return sorted(out, key=lambda g: g["bytes"])


def local_dir_for(repo_id, repo_type):
    org, name = repo_id.split("/", 1)
    base = DATA / TYPE_DIRS[repo_type] if repo_type in TYPE_DIRS else DATA
    return base / org / name


def rel(p: Path):
    return p.relative_to(DATA).as_posix()


def share_path(p: Path):
    if not SHARE_PREFIX:
        return None
    sep = "\\" if "\\" in SHARE_PREFIX else "/"
    return SHARE_PREFIX + sep + rel(p).replace("/", sep)


def present_bytes(local: Path, files):
    total = 0
    for f in files:
        try:
            if (local / f["p"]).stat().st_size == f["s"]:
                total += f["s"]
        except OSError:
            pass
    return total


def effective_patterns(include, keep_docs):
    include = [p for p in (include or []) if p.strip()]
    if include and keep_docs:
        include = include + [d for d in DOC_PATTERNS if d not in include]
    return include


def match_files(files, include, exclude):
    objs = filter_repo_objects(files, allow_patterns=include or None,
                               ignore_patterns=exclude or None, key=lambda f: f["p"])
    return list(objs)


def inspect_repo(repo_id, repo_type="model", revision=None):
    info = hf_api().repo_info(repo_id, repo_type=repo_type, revision=revision, files_metadata=True)
    files = [{"p": s.rfilename, "s": int(s.size or 0)} for s in (info.siblings or [])]
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    try:
        card = card.to_dict() if hasattr(card, "to_dict") else dict(card)
    except Exception:
        card = {}
    tags = list(getattr(info, "tags", None) or [])
    licence = card.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    if isinstance(licence, list):
        licence = ", ".join(map(str, licence))
    params = None
    st = getattr(info, "safetensors", None)
    if st is not None:
        params = getattr(st, "total", None) or (st.get("total") if isinstance(st, dict) else None)
    gguf = getattr(info, "gguf", None)
    if not params and isinstance(gguf, dict):
        params = gguf.get("total")
    lm = getattr(info, "last_modified", None) or getattr(info, "lastModified", None)
    prefix = {"dataset": "datasets/", "space": "spaces/"}.get(repo_type, "")
    return {
        "repo_id": info.id if hasattr(info, "id") else repo_id,
        "repo_type": repo_type,
        "revision": revision,
        "sha": info.sha,
        "url": f"https://huggingface.co/{prefix}{repo_id}",
        "license": licence,
        "gated": getattr(info, "gated", False) or False,
        "pipeline_tag": getattr(info, "pipeline_tag", None),
        "library": getattr(info, "library_name", None),
        "params": params,
        "downloads": getattr(info, "downloads", None),
        "likes": getattr(info, "likes", None),
        "last_modified": lm.isoformat() if hasattr(lm, "isoformat") else lm,
        "tags": tags[:40],
        "formats": formats_of([f["p"] for f in files], tags),
        "files": files,
        "total_bytes": sum(f["s"] for f in files),
        "quant_groups": gguf_groups(files),
    }


def friendly_error(e: Exception):
    name = type(e).__name__
    msg = str(e).split("\n")[0]
    if name == "GatedRepoError":
        return "Gated model — open it on huggingface.co, click 'Agree and access', and save your token in Settings."
    if name == "RepositoryNotFoundError":
        return "Not found on Hugging Face (check the name — or it's private/gated and needs your token)."
    if name == "RevisionNotFoundError":
        return "That branch/revision doesn't exist."
    if "401" in msg or "403" in msg:
        return "Hugging Face refused access — save a valid token in Settings (and accept the model's terms)."
    return f"{name}: {msg}"


# ------------------------------------------------------------------- disk + queue
def disk():
    u = shutil.disk_usage(DATA)
    return {"total": u.total, "used": u.used, "free": u.free}


def job_remaining(j):
    return max(0, j.get("total_bytes", 0) - j.get("done_bytes", 0))


def pending_bytes(exclude_id=None):
    return sum(job_remaining(j) for j in jobs
               if j["state"] in ("queued", "downloading", "paused") and j["id"] != exclude_id)


def measure(j):
    local = DATA / j["local_dir"]
    done = present_bytes(local, j["files"])
    inc = local / ".cache" / "huggingface" / "download"
    if inc.exists():
        for root, _, names in os.walk(inc):
            for n in names:
                if n.endswith(".incomplete"):
                    try:
                        done += os.path.getsize(os.path.join(root, n))
                    except OSError:
                        pass
    return min(done, j["total_bytes"])


def update_progress(j):
    t = time.time()
    b = measure(j)
    last = j.get("_last")
    if last:
        dt = t - last[0]
        if dt > 0:
            inst = max(0.0, (b - last[1]) / dt)
            j["speed"] = inst if not j.get("speed") else 0.7 * j["speed"] + 0.3 * inst
    j["_last"] = (t, b)
    j["done_bytes"] = b
    rem = j["total_bytes"] - b
    j["eta"] = int(rem / j["speed"]) if j.get("speed") and j["speed"] > 1024 else None


def start_job(j):
    s = get_settings()
    local = DATA / j["local_dir"]
    local.mkdir(parents=True, exist_ok=True)
    spec = {
        "repo_id": j["repo_id"], "repo_type": j["repo_type"], "revision": j["sha"],
        "local_dir": str(local), "include": j["include"] or None, "exclude": j["exclude"] or None,
        "max_workers": int(s.get("max_workers") or 8),
    }
    env = dict(os.environ)
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if s.get("token"):
        env["HF_TOKEN"] = s["token"]
    log = open(LOGS / f"{j['id']}.log", "a", encoding="utf-8")
    log.write(f"\n=== {now_iso()} start attempt {j.get('attempts', 0) + 1}\n")
    log.flush()
    proc = subprocess.Popen([sys.executable, "-I", str(FETCH_SCRIPT), json.dumps(spec)],
                            stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    j["state"] = "downloading"
    j["note"] = None
    j["error"] = None
    j["started"] = j.get("started") or now_iso()
    j["attempts"] = j.get("attempts", 0) + 1
    j.pop("_last", None)
    j["speed"] = None
    current.update(job=j, proc=proc, log=log)
    save_jobs()


def stop_proc():
    p = current.get("proc")
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except Exception:
            p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                p.kill()


def last_error(job_id):
    try:
        lines = (LOGS / f"{job_id}.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "Unknown error"
    for ln in reversed(lines):
        if ln.startswith("VAULT_ERROR:"):
            return ln[len("VAULT_ERROR:"):].strip()
    tail = [ln for ln in lines if ln.strip()][-1:]
    return tail[0][:300] if tail else "Unknown error"


def write_manifest(j):
    local = DATA / j["local_dir"]
    m = load_json(local / MANIFEST, {})
    meta = j.get("meta", {})
    m.update({
        "repo_id": j["repo_id"], "repo_type": j["repo_type"], "url": meta.get("url"),
        "license": meta.get("license"), "gated": meta.get("gated"),
        "pipeline_tag": meta.get("pipeline_tag"), "library": meta.get("library"),
        "params": meta.get("params"), "tags": meta.get("tags", []),
        "sha": j["sha"], "revision": j.get("revision") or "main",
        "last_downloaded": now_iso(), "upstream_last_modified": meta.get("last_modified"),
    })
    m.setdefault("notes", "")
    fl = m.get("files", {})
    for f in j["files"]:
        fl[f["p"]] = f["s"]
    m["files"] = fl
    m.setdefault("downloads", []).append({
        "at": now_iso(), "sha": j["sha"], "include": j["include"], "exclude": j["exclude"],
        "bytes": j["total_bytes"], "file_count": len(j["files"]),
    })
    save_json(local / MANIFEST, m)


def finish(j, rc):
    log = current.get("log")
    if log:
        log.close()
    current.update(job=None, proc=None, log=None)
    if j["state"] in ("paused", "cancelled", "queued"):
        save_jobs()
        return
    update_progress(j)
    if rc == 0:
        missing = [f for f in j["files"] if present_bytes(DATA / j["local_dir"], [f]) != f["s"]]
        if missing:
            j["state"] = "failed"
            j["error"] = f"{len(missing)} file(s) didn't finish — press Retry to resume."
        else:
            # clear leftovers from paused/killed attempts so the folder reads as complete
            inc = DATA / j["local_dir"] / ".cache" / "huggingface" / "download"
            for root, _, names in os.walk(inc):
                for n in names:
                    if n.endswith(".incomplete"):
                        try:
                            os.remove(os.path.join(root, n))
                        except OSError:
                            pass
            write_manifest(j)
            j["state"] = "done"
            j["finished"] = now_iso()
            j["done_bytes"] = j["total_bytes"]
            j["speed"] = None
            j["eta"] = None
    elif rc == 2 or j.get("attempts", 0) >= MAX_RETRIES:
        j["state"] = "failed"
        j["error"] = last_error(j["id"])
    else:
        j["state"] = "queued"
        j["not_before"] = time.time() + 60
        j["note"] = f"Connection problem — retrying in a minute (attempt {j['attempts']}/{MAX_RETRIES})"
    save_jobs()


def tick(counter):
    with lock:
        j, p = current["job"], current["proc"]
        if j:
            rc = p.poll()
            update_progress(j)
            if rc is None:
                if not in_window():
                    j["state"] = "queued"
                    j["note"] = "Waiting for the download window"
                    stop_proc()
                    finish(j, 0)
                elif counter % 15 == 0:
                    save_jobs()
                return
            finish(j, rc)
            return
        if not in_window():
            for q in jobs:
                if q["state"] == "queued":
                    q["note"] = "Waiting for the download window"
            return
        for q in jobs:
            if q["state"] == "queued" and q.get("not_before", 0) <= time.time():
                start_job(q)
                return


def worker():
    n = 0
    while True:
        n += 1
        try:
            tick(n)
        except Exception as e:  # never let the worker die
            print("worker error:", repr(e), flush=True)
        time.sleep(2)


# ---------------------------------------------------------------------- catalogue
def walk_size(path: Path):
    total, count, files = 0, 0, []
    for root, dirs, names in os.walk(path):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for n in names:
            if n == MANIFEST:
                continue
            fp = os.path.join(root, n)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                continue
            total += sz
            count += 1
            files.append({"p": os.path.relpath(fp, path).replace(os.sep, "/"), "s": sz})
    return total, count, files


def has_loose_files(path: Path):
    try:
        return any(e.is_file() and not e.name.startswith(".") for e in os.scandir(path))
    except OSError:
        return False


def model_dirs():
    out = []

    def scan(base: Path, repo_type):
        if not base.exists():
            return
        for top in sorted(base.iterdir()):
            if not top.is_dir() or top.name.startswith(".") or (repo_type == "model" and top.name in TYPE_DIRS.values()):
                continue
            if (top / MANIFEST).exists() or has_loose_files(top):
                out.append((top, repo_type))
                continue
            for child in sorted(top.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    out.append((child, repo_type))

    scan(DATA, "model")
    for t, d in TYPE_DIRS.items():
        scan(DATA / d, t)
    return out


def catalogue_entry(path: Path, repo_type):
    m = load_json(path / MANIFEST, None)
    total, count, files = walk_size(path)
    active = next((j for j in jobs if j["local_dir"] == rel(path) and j["state"] in ("queued", "downloading", "paused")), None)
    incomplete = (path / ".cache" / "huggingface" / "download").exists() and any(
        n.endswith(".incomplete") for _, _, ns in os.walk(path / ".cache") for n in ns)
    quants = sorted({quant_of(f["p"]) for f in files if f["p"].lower().endswith(".gguf")})
    m = m or {}
    status = "complete"
    if active:
        status = active["state"]
    elif incomplete:
        status = "partial"
    elif m and m.get("files"):
        have = {f["p"]: f["s"] for f in files}
        if any(have.get(p) != s for p, s in m["files"].items()):
            status = "incomplete"
    return {
        "path": rel(path),
        "name": path.name,
        "org": path.parent.name if path.parent != DATA else "",
        "repo_id": m.get("repo_id") if m else None,
        "repo_type": m.get("repo_type", repo_type) if m else repo_type,
        "managed": bool(m),
        "bytes": total,
        "file_count": count,
        "formats": formats_of([f["p"] for f in files], m.get("tags", [])),
        "quants": quants,
        "license": m.get("license"),
        "gated": m.get("gated"),
        "pipeline_tag": m.get("pipeline_tag"),
        "params": m.get("params"),
        "sha": m.get("sha"),
        "last_downloaded": m.get("last_downloaded"),
        "url": m.get("url"),
        "notes": m.get("notes", ""),
        "status": status,
        "share_path": share_path(path),
        "host_path": f"{HOST_PATH}/{rel(path)}",
        "downloads": m.get("downloads", []),
    }


def safe_path(p: str):
    target = (DATA / p).resolve()
    if DATA.resolve() not in target.parents or target.name.startswith(".") or STATE.resolve() in (target, *target.parents):
        raise HTTPException(400, "Invalid path")
    if not target.is_dir():
        raise HTTPException(404, "Folder not found")
    return target


# --------------------------------------------------------------------------- app
app = FastAPI(title="Model Vault")


@app.on_event("startup")
def _startup():
    threading.Thread(target=worker, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/api/status")
def status():
    s = get_settings()
    d = disk()
    with lock:
        cur = current["job"]["id"] if current["job"] else None
    return {
        "disk": d,
        "reserve_bytes": int(s["reserve_gb"]) * GB,
        "pending_bytes": pending_bytes(),
        "has_token": bool(s.get("token")),
        "token_user": s.get("token_user"),
        "window_start": s.get("window_start"),
        "window_end": s.get("window_end"),
        "in_window": in_window(),
        "keep_docs": s.get("keep_docs", True),
        "max_workers": s.get("max_workers", 8),
        "reserve_gb": s.get("reserve_gb"),
        "current_job": cur,
        "share_prefix": SHARE_PREFIX,
        "host_path": HOST_PATH,
    }


@app.post("/api/settings")
def set_settings(body: dict = Body(...)):
    s = get_settings()
    if "token" in body:
        tok = (body.get("token") or "").strip()
        if tok:
            try:
                who = HfApi(token=tok).whoami()
            except Exception as e:
                raise HTTPException(400, f"Hugging Face rejected that token: {friendly_error(e)}")
            s["token"], s["token_user"] = tok, who.get("name") or who.get("fullname") or "signed in"
        else:
            s["token"], s["token_user"] = "", ""
    for k in ("reserve_gb", "max_workers"):
        if k in body and body[k] is not None:
            s[k] = max(0 if k == "reserve_gb" else 1, int(body[k]))
    for k in ("window_start", "window_end"):
        if k in body:
            v = body[k]
            s[k] = None if v in (None, "", "any") else max(0, min(23, int(v)))
    if "keep_docs" in body:
        s["keep_docs"] = bool(body["keep_docs"])
    save_json(SETTINGS_FILE, s)
    return {"ok": True, "token_user": s["token_user"]}


@app.post("/api/preview")
def preview(body: dict = Body(...)):
    text = body.get("text", "")
    results = []
    for raw in text.splitlines()[:40]:
        try:
            item = parse_line(raw)
        except ValueError as e:
            results.append({"ok": False, "input": raw.strip(), "error": str(e)})
            continue
        if not item:
            continue
        try:
            info = inspect_repo(item["repo_id"], item["repo_type"], item["revision"])
        except Exception as e:
            results.append({"ok": False, "input": item["input"], "repo_id": item["repo_id"], "error": friendly_error(e)})
            continue
        local = local_dir_for(info["repo_id"], info["repo_type"])
        info.update({
            "ok": True, "input": item["input"], "include": item["include"], "exclude": item["exclude"],
            "revision": item["revision"], "local_dir": rel(local),
            "present": {f["p"]: True for f in info["files"]
                        if local.exists() and present_bytes(local, [f]) == f["s"]},
        })
        results.append(info)
    if not results:
        raise HTTPException(400, "Nothing to look up — paste a repo name, link or hf download command.")
    return {"results": results}


@app.get("/api/jobs")
def list_jobs():
    with lock:
        return [{k: v for k, v in j.items() if not k.startswith("_") and k != "files"}
                | {"file_count": len(j.get("files", []))} for j in jobs]


@app.post("/api/jobs")
def add_job(body: dict = Body(...)):
    repo_id = body.get("repo_id")
    repo_type = body.get("repo_type") or "model"
    if not repo_id or not REPO_ID.match(repo_id):
        raise HTTPException(400, "Missing repo")
    s = get_settings()
    keep_docs = body.get("keep_docs", s.get("keep_docs", True))
    include = effective_patterns(body.get("include"), keep_docs)
    exclude = [p for p in (body.get("exclude") or []) if p.strip()]
    try:
        info = inspect_repo(repo_id, repo_type, body.get("revision") or None)
    except Exception as e:
        raise HTTPException(400, friendly_error(e))
    files = match_files(info["files"], include, exclude)
    if not files:
        raise HTTPException(400, "Those filters match no files.")
    local = local_dir_for(info["repo_id"], repo_type)
    total = sum(f["s"] for f in files)
    have = present_bytes(local, files) if local.exists() else 0
    need = total - have
    if need == 0:
        raise HTTPException(409, "Already fully in the vault — nothing to download.")
    with lock:
        dup = next((j for j in jobs if j["local_dir"] == rel(local) and j["state"] in ("queued", "downloading", "paused")), None)
        if dup:
            raise HTTPException(409, "That model already has a download in the queue — wait for it to finish.")
        d = disk()
        after = d["free"] - pending_bytes() - need
        reserve = int(s["reserve_gb"]) * GB
        if after < 0:
            raise HTTPException(409, f"Not enough space: needs {need / GB:,.0f} GB, only {(d['free'] - pending_bytes()) / GB:,.0f} GB available after queued downloads.")
        if after < reserve and not body.get("ignore_reserve"):
            raise HTTPException(409, f"RESERVE|This would leave {after / GB:,.0f} GB free — below your {reserve / GB:,.0f} GB reserve.")
        meta = {k: info.get(k) for k in ("url", "license", "gated", "pipeline_tag", "library", "params", "tags", "last_modified", "formats")}
        j = {
            "id": uuid.uuid4().hex[:12], "repo_id": info["repo_id"], "repo_type": repo_type,
            "revision": body.get("revision") or None, "sha": info["sha"],
            "include": include, "exclude": exclude, "files": files,
            "total_bytes": total, "done_bytes": have, "already_bytes": have,
            "local_dir": rel(local), "state": "queued", "created": now_iso(),
            "attempts": 0, "meta": meta, "note": None, "error": None,
        }
        jobs.append(j)
        save_jobs()
    return {"ok": True, "id": j["id"], "total_bytes": total, "need_bytes": need}


@app.post("/api/jobs/{job_id}/{action}")
def job_action(job_id: str, action: str):
    with lock:
        j = find_job(job_id)
        is_current = current["job"] is j
        if action == "pause" and j["state"] in ("queued", "downloading"):
            j["state"] = "paused"
            j["note"] = "Paused"
            if is_current:
                stop_proc()
        elif action in ("resume", "retry") and j["state"] in ("paused", "failed", "cancelled"):
            j["state"] = "queued"
            j["note"] = None
            j["error"] = None
            j["attempts"] = 0
            j["not_before"] = 0
        elif action == "cancel" and j["state"] in ("queued", "downloading", "paused"):
            j["state"] = "cancelled"
            j["note"] = "Cancelled — partial files kept, press Retry to resume"
            if is_current:
                stop_proc()
        elif action == "remove" and j["state"] in ("done", "failed", "cancelled"):
            jobs.remove(j)
        elif action == "up":
            i = jobs.index(j)
            if i > 0:
                jobs[i - 1], jobs[i] = jobs[i], jobs[i - 1]
        else:
            raise HTTPException(400, f"Can't {action} a {j['state']} download")
        save_jobs()
    return {"ok": True}


@app.post("/api/jobs/clear-finished")
def clear_finished():
    with lock:
        jobs[:] = [j for j in jobs if j["state"] != "done"]
        save_jobs()
    return {"ok": True}


@app.get("/api/library")
def library():
    entries = [catalogue_entry(p, t) for p, t in model_dirs()]
    entries.sort(key=lambda e: e["bytes"], reverse=True)
    return {"items": entries, "total_bytes": sum(e["bytes"] for e in entries)}


@app.get("/api/library/files")
def library_files(path: str):
    target = safe_path(path)
    _, _, files = walk_size(target)
    return {"files": sorted(files, key=lambda f: f["p"])}


@app.post("/api/library/notes")
def library_notes(body: dict = Body(...)):
    target = safe_path(body.get("path", ""))
    m = load_json(target / MANIFEST, {"repo_id": None, "managed_by": "manual"})
    m["notes"] = str(body.get("notes", ""))[:5000]
    save_json(target / MANIFEST, m)
    return {"ok": True}


@app.post("/api/library/verify")
def library_verify(body: dict = Body(...)):
    target = safe_path(body.get("path", ""))
    m = load_json(target / MANIFEST, {})
    expected = m.get("files") or {}
    if not expected:
        return {"ok": True, "checked": 0, "message": "No manifest for this folder — nothing to verify against."}
    missing, wrong = [], []
    for p, s in expected.items():
        try:
            if (target / p).stat().st_size != s:
                wrong.append(p)
        except OSError:
            missing.append(p)
    ok = not missing and not wrong
    return {"ok": ok, "checked": len(expected), "missing": missing, "wrong_size": wrong,
            "message": f"All {len(expected)} files present with the correct sizes." if ok
            else f"{len(missing)} missing, {len(wrong)} wrong size — use 'Re-download' to repair."}


@app.post("/api/library/check")
def library_check(body: dict = Body(...)):
    target = safe_path(body.get("path", ""))
    m = load_json(target / MANIFEST, {})
    if not m.get("repo_id"):
        raise HTTPException(400, "Not downloaded by Model Vault — no source to check.")
    try:
        info = inspect_repo(m["repo_id"], m.get("repo_type", "model"))
    except Exception as e:
        raise HTTPException(400, friendly_error(e))
    remote = {f["p"]: f["s"] for f in info["files"]}
    changed = [p for p, s in (m.get("files") or {}).items() if remote.get(p) not in (None, s)]
    removed = [p for p in (m.get("files") or {}) if p not in remote]
    same = info["sha"] == m.get("sha")
    return {"up_to_date": same or (not changed and not removed), "sha_same": same,
            "changed": changed, "removed_upstream": removed,
            "upstream_last_modified": info["last_modified"]}


@app.post("/api/library/redownload")
def library_redownload(body: dict = Body(...)):
    target = safe_path(body.get("path", ""))
    m = load_json(target / MANIFEST, {})
    if not m.get("repo_id"):
        raise HTTPException(400, "Not downloaded by Model Vault — no source to re-download from.")
    last = (m.get("downloads") or [{}])[-1]
    patterns = sorted({p for d in m.get("downloads", []) for p in (d.get("include") or [])})
    any_full = any(not d.get("include") for d in m.get("downloads", []))
    return add_job({"repo_id": m["repo_id"], "repo_type": m.get("repo_type", "model"),
                    "include": [] if any_full else patterns, "exclude": last.get("exclude") or [],
                    "keep_docs": False, "ignore_reserve": bool(body.get("ignore_reserve"))})


@app.post("/api/library/delete")
def library_delete(body: dict = Body(...)):
    target = safe_path(body.get("path", ""))
    if (body.get("confirm") or "").strip() != target.name:
        raise HTTPException(400, f"Type the folder name '{target.name}' exactly to confirm.")
    with lock:
        if any(j["local_dir"] == rel(target) and j["state"] in ("queued", "downloading", "paused") for j in jobs):
            raise HTTPException(409, "Cancel this model's download before deleting it.")
    size, _, _ = walk_size(target)
    shutil.rmtree(target)
    parent = target.parent
    try:
        if parent != DATA and parent.name not in TYPE_DIRS.values() and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        pass
    return {"ok": True, "freed": size}
