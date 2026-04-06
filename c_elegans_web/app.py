# c_elegans_web/app.py
import os
import uuid
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from core.grouping import build_group_table  # 자동 강제 라벨링은 여기서
from core.quant import run_quantification
from core.reporting import make_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = str(Path(BASE_DIR).parent)
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def _default_model_ckpt() -> str:
    env_ckpt = os.environ.get("MODEL_CKPT", "").strip()
    if env_ckpt:
        return env_ckpt

    candidates = [
        os.path.join(PROJECT_ROOT, "outputs", "2st test", "outputs_unet", "best_unet.pt"),
        os.path.join(PROJECT_ROOT, "outputs_unet", "best_unet.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]

MODEL_REGISTRY = {
    "unet_best": _default_model_ckpt(),
}
DEFAULT_MODEL_KEY = "unet_best"
DEFAULT_MODEL_CKPT = MODEL_REGISTRY.get(DEFAULT_MODEL_KEY, "")

#### Module 1: 앱/템플릿 설정
# FastAPI 앱과 템플릿/정적 경로 등록
app = FastAPI()
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

#### Module 2: 라벨/정렬 기준
# 고정 라벨과 정렬 인덱스
ORDERED_LABELS = [
    "Control", "6-OHDA", "Levodopa", "Treatment",
    "E.V", "E.V(6)", "E.V(L)", "E.V(Treat)",
    "daf-16", "daf-16(6)", "daf-16(L)", "daf-16(Treat)"
]
ORDER_IDX = {k: i for i, k in enumerate(ORDERED_LABELS)}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
JOBS: Dict[str, Dict[str, object]] = {}

#### Module 3: 경로/상태 유틸
# run 디렉터리, 메타, 상태 관리
def _safe_rel(p: str) -> str:
    p = (p or "").replace("\\", "/").lstrip("/")
    p = os.path.normpath(p)
    if p in ("", ".", ".."):
        return ""
    if p.startswith("../") or os.path.isabs(p):
        return ""
    if re.match(r"^[A-Za-z]:", p):
        return ""
    return p.replace("\\", "/")

def _is_hidden_name(rel_path: str) -> bool:
    parts = [x for x in rel_path.replace("\\", "/").split("/") if x]
    return any(part.startswith(".") or part.startswith("._") for part in parts)

def _run_dir(run_id: str) -> str:
    d = os.path.join(UPLOAD_DIR, run_id)
    os.makedirs(d, exist_ok=True)
    return d

def _meta_path(run_id: str) -> str:
    return os.path.join(_run_dir(run_id), "meta.json")

def _job_state(run_id: str) -> Dict[str, object]:
    if run_id not in JOBS:
        JOBS[run_id] = {
            "status": "ready",
            "progress": 0.0,
            "current": "",
            "cancel": False,
            "started_at": None,
            "elapsed_sec": 0.0,
        }
    return JOBS[run_id]

def _pick_baseline(groups: List[str]) -> str:
    if "6-OHDA" in groups:
        return "6-OHDA"
    if "Control" in groups:
        return "Control"
    return groups[0] if groups else "Control"

#### Module 4: 검색 토큰 처리
# 확장자 제거 및 검색용 토큰 추출
def _strip_img_ext(text: str) -> str:
    t = text
    for ext in IMG_EXTS:
        t = re.sub(re.escape(ext) + r"\b", "", t, flags=re.IGNORECASE)
    return t

def _search_blob(row: dict) -> str:
    s = f"{row.get('rel_path','')} {row.get('filename','')} {row.get('token','')} {row.get('group','')}"
    s = _strip_img_ext(s.lower())
    return s

def _tokens_for_search(row: dict) -> set[str]:
    s = _search_blob(row)
    return set(re.findall(r"[a-z0-9]+", s))

def _sort_rows_grouped(rows: List[Dict]) -> None:
    def key(r):
        g = r.get("group", "")
        gi = ORDER_IDX.get(g, 999)
        fn = (r.get("filename") or "").lower()
        return (gi, fn)
    rows.sort(key=key)

#### Module 5: Bulk 라벨 생성
# base/cond 조합을 고정 라벨로 변환
def _normalize_base(base: str) -> str:
    b = (base or "").strip().lower()
    if b in ("ev", "e.v", "e.v.", "vehicle"):
        return "EV"
    if b in ("daf", "daf16", "daf-16", "rnai", "daf_16"):
        return "DAF"
    if b in ("wt", "controlbase", "base", "none", ""):
        return "WT"
    # 사용자가 그냥 "E.V(treat)" 같은 완성 라벨을 넣어도 되게
    return base

def _normalize_cond(cond: str) -> str:
    c = (cond or "").strip().lower()
    if c in ("6", "6ohda", "6-ohda"):
        return "6"
    if c in ("l", "levo", "ldopa", "levodopa"):
        return "L"
    if c in ("t", "treat", "treatment", "drug"):
        return "TREAT"
    if c in ("none", ""):
        return "NONE"
    return cond

def _compose_label(base: str, cond: str) -> Optional[str]:
    """base+cond를 고정 라벨 중 하나로 변환"""
    base = _normalize_base(base)
    cond = _normalize_cond(cond)

    # 사용자가 이미 완성 라벨을 넣은 경우 그대로 허용
    if base in ORDER_IDX and cond in ("", "NONE"):
        return base
    if base in ORDER_IDX and cond not in ("", "NONE"):
        # base가 이미 "E.V" 같은 완성 라벨인데 cond를 또 준 경우는 cond 무시
        return base

    if base == "WT":
        if cond == "NONE": return "Control"
        if cond == "6":    return "6-OHDA"
        if cond == "L":    return "Levodopa"
        if cond == "TREAT":return "Treatment"
    if base == "EV":
        if cond == "NONE": return "E.V"
        if cond == "6":    return "E.V(6)"
        if cond == "L":    return "E.V(L)"
        if cond == "TREAT":return "E.V(Treat)"
    if base == "DAF":
        if cond == "NONE": return "daf-16"
        if cond == "6":    return "daf-16(6)"
        if cond == "L":    return "daf-16(L)"
        if cond == "TREAT":return "daf-16(Treat)"

    return None

def _apply_bulk(rows: List[Dict], query: str, mode: str, base: str, cond: str, direct_label: str) -> int:
    """direct 또는 compose 모드로 일괄 라벨 변경"""
    q = (query or "").strip().lower()
    if not q:
        return 0
    q = _strip_img_ext(q)

    token_only = (len(q) <= 2)
    changed = 0

    # 목표 라벨 결정
    target = None
    if mode == "direct":
        target = (direct_label or "").strip()
    else:
        target = _compose_label(base, cond)

    if not target:
        return 0

    for i, r in enumerate(rows):
        if token_only:
            toks = _tokens_for_search(r)
            hit = (q in toks)
        else:
            blob = _search_blob(r)
            hit = (q in blob)
        if hit:
            rows[i]["group"] = target
            changed += 1

    return changed


def _canonical_group(name: str) -> str:
    s = (name or "").strip()
    if not s:
        return s

    low = s.lower()
    norm = re.sub(r"\s+", "", low).replace(".", "")

    if re.fullmatch(r"(control|ctrl)\d*", norm):
        return "Control"
    if re.fullmatch(r"(6-?ohda|6ohda|6)\d*", norm):
        return "6-OHDA"
    if re.fullmatch(r"(levo|levodopa|l-?dopa|ldopa)\d*", norm):
        return "Levodopa"
    if re.fullmatch(r"(treatment|treat|drug|t)\d*", norm):
        return "Treatment"

    if re.fullmatch(r"(ev|vehicle|emptyvector)\d*", norm):
        return "E.V"
    if re.fullmatch(r"ev(?:\(?6\)?|[_-]6)\d*", norm):
        return "E.V(6)"
    if re.fullmatch(r"ev(?:\(?l\)?|[_-]l|\(?ldopa\)?|[_-]ldopa|\(?levodopa\)?|[_-]levodopa)\d*", norm):
        return "E.V(L)"
    if re.fullmatch(r"ev(?:\(?treat(?:ment)?\)?|[_-]treat(?:ment)?|\(?drug\)?|[_-]drug|\(?t\)?|[_-]t)\d*", norm):
        return "E.V(Treat)"

    if re.fullmatch(r"(daf-?16|daf_16)\d*", norm):
        return "daf-16"
    if re.fullmatch(r"(?:daf-?16|daf_16)(?:\(?6\)?|[_-]6)\d*", norm):
        return "daf-16(6)"
    if re.fullmatch(r"(?:daf-?16|daf_16)(?:\(?l\)?|[_-]l|\(?ldopa\)?|[_-]ldopa|\(?levodopa\)?|[_-]levodopa)\d*", norm):
        return "daf-16(L)"
    if re.fullmatch(r"(?:daf-?16|daf_16)(?:\(?treat(?:ment)?\)?|[_-]treat(?:ment)?|\(?drug\)?|[_-]drug|\(?t\)?|[_-]t)\d*", norm):
        return "daf-16(Treat)"
    return s


def _normalize_if_known(name: str) -> str:
    canon = _canonical_group(name)
    return canon if canon in ORDERED_LABELS else name

#### Module 6: 업로드/리뷰 라우트
# 파일 업로드, 그룹 확인 및 수정
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("upload.html", {"request": request})

@app.post("/upload", response_class=HTMLResponse)
async def upload_folder(request: Request, files: List[UploadFile] = File(...)):
    run_id = str(uuid.uuid4())[:8]
    run_dir = _run_dir(run_id)

    rel_paths: List[str] = []
    run_root = os.path.abspath(run_dir)
    for f in files:
        rel = _safe_rel(f.filename)
        if not rel or rel.endswith("/") or _is_hidden_name(rel):
            continue

        out_path = os.path.abspath(os.path.join(run_dir, rel))
        if not out_path.startswith(run_root + os.sep):
            continue
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if os.path.isdir(out_path):
            continue

        content = await f.read()
        with open(out_path, "wb") as fp:
            fp.write(content)

        rel_paths.append(rel)

    rows, _, _ = build_group_table(rel_paths)
    counts: Dict[str, int] = {}
    ambiguous_groups = set()
    for r in rows:
        g = _canonical_group(r.get("group", ""))
        r["group"] = g
        counts[g] = counts.get(g, 0) + 1
        r["ambiguous"] = "NO" if g in ORDER_IDX else "YES"
        if r["ambiguous"] == "YES":
            ambiguous_groups.add(g)
    _sort_rows_grouped(rows)
    counts = dict(sorted(counts.items(), key=lambda kv: (ORDER_IDX.get(kv[0], 999), kv[0])))

    meta = {
        "run_id": run_id,
        "rel_paths": rel_paths,
        "rows": rows,
        "counts": counts,
        "ambiguous_groups": sorted(ambiguous_groups),
        "settings": {
            "thresh": 0.5,
            "tile": 512,
            "overlap": 64,
            "halo_kernel": 31,
            "baseline": "auto",
            "model_ckpt": DEFAULT_MODEL_CKPT,
        },
        # bulk apply 설정값(UX 유지용)
        "bulk": {
            "mode": "direct",   # direct / compose
            "base": "EV",
            "cond": "TREAT",
            "direct_label": "E.V(Treat)",
            "last_changed": 0,
        }
    }
    with open(_meta_path(run_id), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return RedirectResponse(url=f"/review/{run_id}", status_code=303)

@app.get("/review/{run_id}", response_class=HTMLResponse)
def review(request: Request, run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return RedirectResponse(url="/", status_code=303)

    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return templates.TemplateResponse(
        "review.html",
        {
            "request": request,
            "run_id": run_id,
            "counts": meta["counts"],
            "ambiguous_groups": meta["ambiguous_groups"],
            "rows": meta["rows"],
            "settings": meta["settings"],
            "bulk": meta.get("bulk", {}),
        },
    )

@app.post("/review/{run_id}/apply", response_class=HTMLResponse)
async def apply_changes(request: Request, run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return RedirectResponse(url="/", status_code=303)

    form = await request.form()
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # settings
    def _to_int(x, default):
        try:
            return int(str(x).strip())
        except:
            return default

    def _to_float(x, default):
        try:
            return float(str(x).strip())
        except:
            return default

    meta["settings"]["thresh"] = _to_float(form.get("thresh", meta["settings"]["thresh"]), meta["settings"]["thresh"])
    meta["settings"]["tile"] = _to_int(form.get("tile", meta["settings"]["tile"]), meta["settings"]["tile"])
    meta["settings"]["overlap"] = _to_int(form.get("overlap", meta["settings"]["overlap"]), meta["settings"]["overlap"])
    meta["settings"]["halo_kernel"] = _to_int(form.get("halo_kernel", meta["settings"]["halo_kernel"]), meta["settings"]["halo_kernel"])
    meta["settings"]["baseline"] = str(form.get("baseline", meta["settings"]["baseline"]))
    meta["settings"]["model_ckpt"] = str(form.get("model_ckpt", meta["settings"].get("model_ckpt", ""))).strip()

    rows = meta["rows"]

    # table individual edits
    for i, r in enumerate(rows):
        key = f"group__{i}"
        if key in form:
            new_g = str(form.get(key)).strip()
            if new_g:
                rows[i]["group"] = _normalize_if_known(new_g)

    # bulk apply
    bulk_find = str(form.get("bulk_find", "")).strip()

    bulk_set_select = str(form.get("bulk_set_select", "")).strip()
    bulk_set_other = str(form.get("bulk_set_other", "")).strip()
    bulk_set = ""
    bulk_error = ""
    if bulk_set_select == "Other":
        if not bulk_set_other:
            bulk_error = "Other selected: please enter a group name."
        bulk_set = bulk_set_other
    else:
        bulk_set = bulk_set_select

    # direct 모드 처리
    changed = 0
    if bulk_find and bulk_set and not bulk_error:
        bulk_val = _normalize_if_known(bulk_set) if bulk_set_select != "Other" else _normalize_if_known(bulk_set)
        changed = _apply_bulk(rows, bulk_find, "direct", "", "", bulk_val)
        meta["bulk"] = {
            "mode": "direct",
            "direct_label": bulk_val,
            "last_changed": changed,
            "error": "",
        }
    elif bulk_error:
        meta["bulk"] = {
            "mode": "direct",
            "direct_label": bulk_set_select,
            "last_changed": 0,
            "error": bulk_error,
        }

    # recalc counts
    counts: Dict[str, int] = {}
    ambiguous_groups = set()

    for r in rows:
        g = _canonical_group(r.get("group", ""))
        r["group"] = g
        counts[g] = counts.get(g, 0) + 1
        r["ambiguous"] = "NO" if g in ORDER_IDX else "YES"
        if r["ambiguous"] == "YES":
            ambiguous_groups.add(g)

    # 그룹별로 몰아서 정렬
    _sort_rows_grouped(rows)

    # counts도 고정 순서 + 기타는 뒤
    counts_sorted = dict(sorted(counts.items(), key=lambda kv: (ORDER_IDX.get(kv[0], 999), kv[0])))

    meta["rows"] = rows
    meta["counts"] = counts_sorted
    meta["ambiguous_groups"] = sorted(list(ambiguous_groups))

    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    action = str(form.get("action", "save"))
    if action == "run":
        return RedirectResponse(url=f"/result/{run_id}", status_code=303)
    return RedirectResponse(url=f"/review/{run_id}", status_code=303)

#### Module 7: 결과 페이지/분석 실행
# 결과 페이지 렌더링 및 분석 워커 실행
@app.post("/api/meta/{run_id}")
def get_meta(run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return JSONResponse({"error": "run not found"}, status_code=404)
    with open(mp, "r", encoding="utf-8") as f:
        return JSONResponse(json.load(f))

@app.get("/result/{run_id}", response_class=HTMLResponse)
def result_page(request: Request, run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return RedirectResponse(url="/", status_code=303)
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)
    result = meta.get("result", {})
    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "run_id": run_id,
            "analyzed_at": result.get("analyzed_at", ""),
            "summary_rows": result.get("summary_table", []),
            "stats_rows": result.get("stats_table", []),
            "plot_urls": result.get("plot_urls", []),
        },
    )

@app.post("/run/{run_id}/analyze")
def run_analyze(run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return RedirectResponse(url="/", status_code=303)
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)

    st = _job_state(run_id)
    if st.get("status") == "running":
        return RedirectResponse(url=f"/result/{run_id}", status_code=303)

    rows = meta.get("rows", [])
    if not rows:
        return RedirectResponse(url=f"/review/{run_id}", status_code=303)

    settings = meta.get("settings", {})
    model_ckpt = str(settings.get("model_ckpt", "")).strip()
    if not model_ckpt:
        return RedirectResponse(url=f"/review/{run_id}", status_code=303)

    files = []
    run_root = os.path.abspath(_run_dir(run_id))
    for r in rows:
        rel = r.get("rel_path") or r.get("filename")
        if not rel:
            continue
        p = os.path.abspath(os.path.join(run_root, rel))
        if not p.startswith(run_root + os.sep):
            continue
        files.append({
            "path": p,
            "filename": r.get("filename") or os.path.basename(rel),
            "group": r.get("group") or "Control",
        })

    baseline = settings.get("baseline", "auto")
    if baseline == "auto":
        baseline = _pick_baseline(sorted({r.get("group", "") for r in rows if r.get("group")}))

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    st["status"] = "running"
    st["progress"] = 0.0
    st["current"] = ""
    st["cancel"] = False
    st["started_at"] = time.time()
    st["elapsed_sec"] = 0.0

    def progress_cb(pct: float, cur: str) -> None:
        st["progress"] = float(pct)
        st["current"] = cur
        if st.get("started_at"):
            st["elapsed_sec"] = time.time() - st["started_at"]

    def cancel_cb() -> bool:
        return bool(st.get("cancel"))

    def worker() -> None:
        try:
            quant_out = run_quantification(
                files=files,
                model_ckpt=model_ckpt,
                out_dir=os.path.join(OUTPUT_DIR, run_id),
                device=device,
                thresh=float(settings.get("thresh", 0.5)),
                tile=int(settings.get("tile", 512)),
                overlap=int(settings.get("overlap", 64)),
                halo_kernel=int(settings.get("halo_kernel", 31)),
                baseline=baseline,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
            if quant_out.get("status") == "canceled":
                st["status"] = "canceled"
                st["current"] = "Canceled"
                return

            per_df = quant_out.get("per_df")
            if per_df is None or per_df.empty:
                st["status"] = "error"
                st["current"] = "Empty result"
                return

            df = per_df.rename(columns={
                "head_intden": "raw_intensity",
                "bg_intden": "bg_intensity",
                "head_minus_bg": "corrected_intensity",
                "roi_area_px": "roi_area",
                "qc_png": "overlay_path",
            })
            keep_cols = [
                "filename", "group", "raw_intensity", "bg_intensity",
                "corrected_intensity", "roi_area", "overlay_path",
            ]
            df = df[[c for c in keep_cols if c in df.columns]]

            run_meta = {
                "run_id": run_id,
                "settings": settings,
                "group_counts": meta.get("counts", {}),
                "code_version": "web_v1",
            }
            report = make_report(df, out_root=RESULTS_DIR, run_meta=run_meta)

            plot_urls = []
            plot_map = report.get("plot_paths", {})
            for key in ("boxplot", "bar_fluorescence", "bar_recovery_wt", "bar_recovery_rnai"):
                p = plot_map.get(key)
                try:
                    rel = str(Path(p).relative_to(PROJECT_ROOT))
                except Exception:
                    rel = ""
                if rel:
                    plot_urls.append(f"/{rel.replace(os.sep, '/')}")

            meta["result"] = {
                "out_dir": report.get("out_dir"),
                "xlsx_path": report.get("xlsx_path"),
                "qc_zip_path": report.get("qc_zip_path"),
                "plot_paths": report.get("plot_paths", {}),
                "plot_urls": plot_urls,
                "summary_table": report.get("summary").to_dict("records"),
                "stats_table": report.get("stats").to_dict("records"),
                "analyzed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            st["status"] = "done"
        except Exception as e:
            st["status"] = "error"
            st["current"] = str(e)

    threading.Thread(target=worker, daemon=True).start()
    return RedirectResponse(url=f"/result/{run_id}", status_code=303)

#### Module 8: 상태/다운로드 API
# 진행 상태 및 결과 파일 다운로드
@app.post("/run/{run_id}")
def run_analysis(run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return JSONResponse({"ok": False, "error": "run not found"}, status_code=404)

    st = _job_state(run_id)
    if st.get("status") == "running":
        return JSONResponse({"ok": True, "status": "running"})

    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)

    rows = meta.get("rows", [])
    files = []
    run_root = os.path.abspath(_run_dir(run_id))
    for r in rows:
        rel = r.get("rel_path") or r.get("filename")
        if not rel:
            continue
        p = os.path.abspath(os.path.join(run_root, rel))
        if not p.startswith(run_root + os.sep):
            continue
        files.append({
            "path": p,
            "filename": r.get("filename") or os.path.basename(rel),
            "group": r.get("group") or "unknown",
        })

    settings = meta.get("settings", {})
    thresh = float(settings.get("thresh", 0.5))
    tile = int(settings.get("tile", 512))
    overlap = int(settings.get("overlap", 64))
    halo_kernel = int(settings.get("halo_kernel", 31))
    baseline = settings.get("baseline", "auto")
    model_ckpt = settings.get("model_ckpt", "").strip()
    if baseline == "auto":
        baseline = _pick_baseline(sorted({r.get("group", "") for r in rows if r.get("group")}))
    if not model_ckpt:
        st["status"] = "error"
        st["current"] = "model_ckpt is empty"
        return JSONResponse({"ok": False, "status": "error", "error": "model_ckpt is empty"}, status_code=400)

    out_dir = os.path.join(OUTPUT_DIR, run_id)
    os.makedirs(out_dir, exist_ok=True)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    st["status"] = "running"
    st["progress"] = 0.0
    st["current"] = ""
    st["cancel"] = False

    def progress_cb(pct: float, cur: str) -> None:
        st["progress"] = float(pct)
        st["current"] = cur

    def cancel_cb() -> bool:
        return bool(st.get("cancel"))

    def worker() -> None:
        try:
            result = run_quantification(
                files=files,
                model_ckpt=model_ckpt,
                out_dir=out_dir,
                device=device,
                thresh=thresh,
                tile=tile,
                overlap=overlap,
                halo_kernel=halo_kernel,
                baseline=baseline,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
            st["status"] = result.get("status", "done")
        except Exception as e:
            st["status"] = "error"
            st["current"] = str(e)

    threading.Thread(target=worker, daemon=True).start()
    return JSONResponse({"ok": True, "status": "running"})

@app.get("/status/{run_id}")
def get_status(run_id: str):
    st = _job_state(run_id)
    if st.get("started_at"):
        st["elapsed_sec"] = time.time() - st["started_at"]
    return JSONResponse({
        "ok": True,
        "status": st.get("status", "ready"),
        "progress": st.get("progress", 0.0),
        "current": st.get("current", ""),
        "elapsed_sec": st.get("elapsed_sec", 0.0),
    })

@app.post("/cancel/{run_id}")
def cancel_run(run_id: str):
    st = _job_state(run_id)
    st["cancel"] = True
    st["status"] = "canceled"
    return JSONResponse({"ok": True, "status": "canceled"})

@app.get("/download/xlsx/{run_id}")
def download_xlsx(run_id: str):
    xlsx = os.path.join(OUTPUT_DIR, run_id, "results.xlsx")
    if not os.path.exists(xlsx):
        return HTMLResponse("xlsx not found", status_code=404)
    return FileResponse(xlsx, filename=f"{run_id}_results.xlsx")

@app.get("/download/{run_id}/excel")
def download_excel(run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return HTMLResponse("run not found", status_code=404)
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)
    path = meta.get("result", {}).get("xlsx_path")
    if not path or not os.path.exists(path):
        return HTMLResponse("xlsx not found", status_code=404)
    return FileResponse(path, filename=os.path.basename(path))

@app.get("/download/{run_id}/qc")
def download_qc(run_id: str):
    mp = _meta_path(run_id)
    if not os.path.exists(mp):
        return HTMLResponse("run not found", status_code=404)
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)
    path = meta.get("result", {}).get("qc_zip_path")
    if not path or not os.path.exists(path):
        return HTMLResponse("qc not found", status_code=404)
    return FileResponse(path, filename=os.path.basename(path))
