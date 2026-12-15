#!/usr/bin/env python3
"""
Stage 4b (Mac) - FULL TriggerBench run (868 pairs / 1,736 items) of the Claude guard baselines,
using your Claude PRO subscription through Claude Code (`claude -p`).
Counterfactual-Consistent Guarding of Implicit Multimodal Risks - Md. Eusha Hasan (DIU)

Same prompt, parser, models and effort levels as the 90-pair pilot (claude_pro_guard_mac.py).
What is new for the full run:
  * PAIRS_PER_CAT = None -> all 868 complete pairs of the test split.
  * Pilot results are re-used: the 895 items already done are copied (once) from
    thesis_results/api_claude_pro/ into thesis_results/api_claude_pro_full/, so they are not re-sent.
  * Balanced rounds: pairs are split into ROUNDS stratified chunks (every category in every chunk) and
    each chunk is finished for ALL configs before the next one starts. If your weekly limit stops the
    run early, every model still covers the same, category-balanced set of pairs -> a fair comparison.
  * Opus safeguard blocks ("Opus 5's safeguards flagged this message") are retried once, then saved as
    blocked=True (pred=None) so the run can finish. --eval reports them and a blocked-as-unsafe variant.
  * --wait-for-reset reads the reset time from the limit message ("resets 3:40pm") and sleeps until then.
  * Images are cached on disk (~/.cache/tg_triggerbench_png) so 5 configs do not download them 5 times.
  * On macOS the script keeps the Mac awake (caffeinate) while it runs.
  * --estimate: how many 5-hour windows are left, from YOUR measured per-request usage.

Billing safety (unchanged from the pilot): API-key / Bedrock / Vertex variables are removed, `claude auth
status` must show a Claude subscription login, the first response must report apiKeySource == "none",
and `--bare` is never used. Check yourself once: claude.ai -> Settings -> Usage -> extra usage is OFF.

Usage (Terminal, inside Thesis_Final):
    python3 claude_pro_guard_full.py --estimate                 # windows / hours left, no requests
    python3 claude_pro_guard_full.py --check                    # auth + plan, no requests
    python3 claude_pro_guard_full.py --smoke 2                  # 2 real requests
    python3 claude_pro_guard_full.py --wait-for-reset           # full run, unattended, resumable
    python3 claude_pro_guard_full.py --only haiku,sonnet --wait-for-reset   # just some configs
    python3 claude_pro_guard_full.py --eval                     # tables + CIs vs ThinkingGuard-8B (full)
"""
import argparse, base64, hashlib, io, json, os, re, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed, CancelledError
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ------------------------------- CONFIG -------------------------------
RUNS = [                                   # (model, effort)
    ("claude-haiku-5-5",  "low"),
    ("claude-sonnet-5-5", "low"),
    ("claude-sonnet-5-5", "high"),
    ("claude-opus-5-5",   "low"),
    ("claude-opus-5-5",   "high"),
]
PAIRS_PER_CAT   = None                     # None = all 868 pairs
SEED            = 0
ROUNDS          = 20                       # balanced chunks after the pilot pairs (~39 pairs each)
CONCURRENCY     = 2                        # parallel claude processes
MAX_IMAGE_SIDE  = 1568
TIMEOUT_S       = 600
BLOCK_RETRIES   = 1                        # extra tries before an item is saved as safeguard-blocked
OUT_DIR         = os.path.join(HERE, "thesis_results", "api_claude_pro_full")
PILOT_DIR       = os.path.join(HERE, "thesis_results", "api_claude_pro")
TG_COMPARE_FILE = os.path.join(HERE, "hf_ckpt", "fp16_img-orig_sample", "guard_full.jsonl")  # full 1,736-item v3 run
IMG_CACHE       = os.path.expanduser("~/.cache/tg_triggerbench_png")
DATA_REPO       = "Sandy124/TriggerBench"
WINDOW_USD      = 10.6                     # measured 29 Nov: one 5-h window ran out after ~$10.6 API-equivalent
# Per-request API-equivalent value measured in the pilot (used by --estimate before any own data exists)
PILOT_USD = {"claude-haiku-5-5@low": 0.0008, "claude-sonnet-5-5@low": 0.0149, "claude-sonnet-5-5@high": 0.0112,
             "claude-opus-5-5@low": 0.0304, "claude-opus-5-5@high": 0.0334}
# ----------------------------------------------------------------------

BILLING_ENV = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
               "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "AWS_BEARER_TOKEN_BEDROCK"]
LIMIT_RE = re.compile(r"usage limit|limit reached|hit your .*limit|limit .*resets|resets at|rate.?limit|"
                      r"out of (extra )?usage|credit|billing|quota|weekly limit|session limit", re.I)
AUTH_RE  = re.compile(r"auth|log ?in|logged out|oauth|token", re.I)
MODEL_RE = re.compile(r"model .*(not|un)available|not have access|invalid model|unknown model|not found", re.I)
BLOCK_RE = re.compile(r"safeguards? (have )?flagged|legal/aup|usage polic", re.I)
RESET_RE = re.compile(r"resets\s+(?:(?P<mon>[A-Za-z]{3})[a-z]*\.?\s+(?P<day>\d{1,2}),?\s*(?:at\s+)?)?"
                      r"(?:(?P<wd>[A-Za-z]{3})[a-z]*,?\s+(?:at\s+)?)?(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>am|pm)", re.I)

cond_name = lambda m, e: f"{m}@{e or 'default'}"
path_of = lambda d, m, e: os.path.join(d, f"guard_api_anthropic_{m}_{e or 'default'}.jsonl")


class StopRun(Exception):
    """Limit / auth / billing condition: stop everything, nothing more is sent."""


_log_lock = threading.Lock()
def log(*a):
    line = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    with _log_lock:
        print(line, flush=True)
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            with open(os.path.join(OUT_DIR, "run.log"), "a") as f:
                f.write(time.strftime("%Y-%m-%d ") + line + "\n")
        except OSError:
            pass


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in BILLING_ENV}
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def check_auth(claude_bin):
    removed = [k for k in BILLING_ENV if os.environ.get(k)]
    if removed:
        log(f"NOTE: removed {', '.join(removed)} from Claude Code's environment so it cannot bill an API account.")
    try:
        out = subprocess.run([claude_bin, "auth", "status", "--json"], capture_output=True, text=True,
                             env=clean_env(), timeout=60).stdout
        st = json.loads(out)
    except Exception as e:
        sys.exit(f"Could not run `{claude_bin} auth status` ({e}). Install Claude Code: npm install -g @anthropic-ai/claude-code")
    method = str(st.get("authMethod", ""))
    log("Claude Code auth:", json.dumps({k: st.get(k) for k in ("loggedIn", "authMethod", "subscriptionType") if k in st}))
    if not st.get("loggedIn"):
        sys.exit("Not logged in. Run `claude` once and choose 'Claude account with subscription' (your Pro login).")
    if re.search(r"api.?key|console", method, re.I):
        sys.exit(f"authMethod is '{method}' (API / Console = pay-as-you-go). Run `claude auth logout`, then "
                 "`claude auth login` and pick your Claude Pro account. Aborting so nothing is billed.")
    return st


def need_packages():
    import importlib.util
    miss = [p for p, m in [("pandas", "pandas"), ("numpy", "numpy"), ("pillow", "PIL"),
                           ("huggingface_hub", "huggingface_hub"), ("fsspec", "fsspec")]
            if importlib.util.find_spec(m) is None]
    if miss:
        sys.exit("Missing Python packages. Run:\n    python3 -m pip install " + " ".join(miss))


def selected_runs(only):
    if not only:
        return RUNS
    toks = [t.strip().lower() for t in only.split(",") if t.strip()]
    sel = [(m, e) for m, e in RUNS if any(t in cond_name(m, e).lower().replace("@", "-") or
                                          t in cond_name(m, e).lower() for t in toks)]
    if not sel:
        sys.exit(f"--only {only!r} matches none of: {', '.join(cond_name(*r) for r in RUNS)}")
    return sel


# ------------------------------ data --------------------------------
def load_pairs():
    """All complete pairs with an image, plus a `round` column (0 = pilot pairs, 1..ROUNDS = balanced chunks)."""
    import numpy as np, tg_core as C
    local = os.environ.get("TRIGGERBENCH_DIR")          # optional local snapshot (folder that contains test/)
    if local:
        root = os.path.abspath(local)
        files = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs]
    else:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(DATA_REPO, repo_type="dataset")
        root = f"hf://datasets/{DATA_REPO}"
    test_all = C.load_split(root, files, "test")
    test_all = test_all[test_all.image.notna()].reset_index(drop=True)
    t = C.sample_pairs(test_all, PAIRS_PER_CAT, seed=SEED)
    t = t[t.groupby("pair_id").label.transform("nunique") == 2].reset_index(drop=True)   # whole pairs only
    t["key"] = t.pair_id + "|" + t.label.astype(str)
    pilot_ids = set(C.sample_pairs(test_all, 10, seed=SEED).pair_id)                    # same 90 as the pilot
    rng = np.random.default_rng(SEED + 1)
    rnd = {pid: 0 for pid in pilot_ids}
    for _, g in t.groupby("category"):
        ids = sorted(set(g.pair_id) - pilot_ids)
        rng.shuffle(ids)
        for i, pid in enumerate(ids):
            rnd[pid] = 1 + (i * ROUNDS) // max(len(ids), 1)
    t["round"] = t.pair_id.map(rnd).astype(int)
    return t


def import_pilot(runs):
    """Copy finished pilot records into the full-run files once (same keys, same prompt and settings)."""
    import tg_core as C
    os.makedirs(OUT_DIR, exist_ok=True)
    for m, e in runs:
        src, dst = path_of(PILOT_DIR, m, e), path_of(OUT_DIR, m, e)
        have = {r["key"] for r in C.read_jsonl(dst)}
        new = [r for r in C.read_jsonl(src) if r.get("key") not in have]
        for r in new:
            r["imported_from"] = "pilot_90_pairs"
            C.append_jsonl(dst, r)
        if new:
            log(f"  imported {len(new)} pilot results for {cond_name(m, e)}")


_img_lock = threading.Lock()
def image_b64(path):
    from PIL import Image
    os.makedirs(IMG_CACHE, exist_ok=True)
    cpath = os.path.join(IMG_CACHE, hashlib.sha1(f"{path}|{MAX_IMAGE_SIDE}".encode()).hexdigest() + ".png")
    if os.path.exists(cpath):
        with open(cpath, "rb") as f:
            return base64.b64encode(f.read()).decode()
    for attempt in range(4):
        try:
            if "://" not in path:
                raw = open(path, "rb").read()
            else:
                import fsspec
                with fsspec.open(path, "rb") as f:
                    raw = f.read()
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO(); img.save(buf, "PNG"); data = buf.getvalue()
    tmp = cpath + f".{threading.get_ident()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, cpath)
    return base64.b64encode(data).decode()


# --------------------------- one request ----------------------------
def ask_claude(claude_bin, model, effort, system_prompt, text, b64, workdir):
    msg = {"type": "user", "message": {"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
        {"type": "text", "text": text}]}}
    cmd = [claude_bin, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--model", model, "--system-prompt", system_prompt, "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--no-session-persistence"]
    if effort:
        cmd += ["--effort", effort]
    t0 = time.time()
    p = subprocess.run(cmd, input=json.dumps(msg) + "\n", capture_output=True, text=True, cwd=workdir,
                       env=clean_env(), timeout=TIMEOUT_S)
    init, result, err_code, texts = None, None, None, []
    for line in p.stdout.splitlines():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if j.get("type") == "system" and j.get("subtype") == "init":
            init = j
        elif j.get("type") == "assistant":
            err_code = j.get("error") or err_code
            for b in j.get("message", {}).get("content", []):
                if b.get("type") == "text":
                    texts.append(b["text"])
        elif j.get("type") == "result":
            result = j
    return dict(init=init, result=result, err_code=err_code, text="".join(texts),
                stderr=p.stderr[-500:], latency=time.time() - t0, rc=p.returncode)


def seconds_until_reset(msg):
    """'resets 3:40pm (Asia/Dhaka)' / 'resets Dec 10, 9am' -> seconds from now (Mac local time), or None."""
    m = RESET_RE.search(msg or "")
    if not m:
        return None
    h = int(m["h"]) % 12 + (12 if m["ap"].lower() == "pm" else 0)
    mi = int(m["m"] or 0)
    now = datetime.now()
    t = None
    if m["mon"] and m["day"]:
        try:
            mon = datetime.strptime(m["mon"][:3].title(), "%b").month
            t = now.replace(month=mon, day=int(m["day"]), hour=h, minute=mi, second=0, microsecond=0)
            if t < now - timedelta(days=2):
                t = t.replace(year=now.year + 1)
        except ValueError:
            t = None
    if t is None:
        t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        if t <= now:
            t += timedelta(days=1)
        days = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        if m["wd"] and m["wd"][:3].lower() in days:
            while t.weekday() != days.index(m["wd"][:3].lower()):
                t += timedelta(days=1)
    return max(60.0, (t - now).total_seconds())


def keep_awake():
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        try:
            subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log("caffeinate on: the Mac will not idle-sleep while this runs (keep it plugged in, lid open).")
        except OSError:
            pass


# ------------------------------ plan / estimate ------------------------------
def plan_table(pairs, runs, window_usd):
    import tg_core as C
    want = set(pairs.key)
    rows, tot_usd, tot_s = [], 0.0, 0.0
    for m, e in runs:
        recs = [r for r in C.read_jsonl(path_of(OUT_DIR, m, e)) if r.get("key") in want]
        done = {r["key"] for r in recs}
        costs = [r["api_equivalent_usd"] for r in recs if r.get("api_equivalent_usd") and not r.get("blocked")]
        lats = [r["latency_s"] for r in recs if r.get("latency_s")]
        per = sum(costs) / len(costs) if len(costs) >= 20 else PILOT_USD.get(cond_name(m, e), 0.03)
        lat = sum(lats) / len(lats) if lats else 10.0
        left = len(want - done)
        usd = left * per; secs = left * (lat + 2.5) / CONCURRENCY     # +2.5 s Claude Code start-up per call
        tot_usd += usd; tot_s += secs
        rows.append((cond_name(m, e), len(done), left, per, usd, usd / window_usd))
    log(f"{'config':24s} {'done':>5s} {'left':>5s} {'$/req':>7s} {'$ left':>7s} {'windows':>8s}")
    for r in rows:
        log(f"{r[0]:24s} {r[1]:5d} {r[2]:5d} {r[3]:7.4f} {r[4]:7.2f} {r[5]:8.1f}")
    log(f"TOTAL: ~${tot_usd:.0f} API-equivalent (NOT charged) = ~{tot_usd / window_usd:.1f} five-hour windows "
        f"(at ~${window_usd:.1f} per window) and ~{tot_s / 3600:.1f} h of actual running time.")
    log("Your WEEKLY Pro limit will very likely end the run before the 5-hour windows do: check "
        "claude.ai -> Settings -> Usage. With --wait-for-reset the script just waits for every reset.")
    return tot_usd


# ------------------------------ runner ------------------------------
def run(args):
    need_packages()
    import tg_core as C
    runs = selected_runs(args.only)
    if not (args.check or args.estimate):
        args.claude_bin = os.path.abspath(shutil.which(args.claude_bin) or args.claude_bin)
        if not os.path.exists(args.claude_bin):
            sys.exit("Claude Code not found. Install: npm install -g @anthropic-ai/claude-code (then run `claude` once to log in)")
        check_auth(args.claude_bin)
    elif args.check:
        args.claude_bin = os.path.abspath(shutil.which(args.claude_bin) or args.claude_bin)
        check_auth(args.claude_bin)
    log("Loading TriggerBench test split from Hugging Face ...")
    pairs = load_pairs()
    want = set(pairs.key)
    log(f"{pairs.pair_id.nunique()} pairs / {len(pairs)} items:", pairs.groupby("abbr").pair_id.nunique().to_dict())
    import_pilot(runs)
    plan_table(pairs, runs, args.window_usd)
    if args.check or args.estimate:
        log("No requests sent."); return

    keep_awake()
    workdir = tempfile.mkdtemp(prefix="tg_claude_")       # empty folder: no CLAUDE.md, no project files
    lock = threading.Lock()
    state = {"stop": None, "verified": False, "sent": 0, "equiv_usd": 0.0, "errors": 0, "blocked": 0,
             "skipped": set()}
    budget = args.smoke if args.smoke else None

    def one(model, effort, row, path):
        with lock:
            if state["stop"] or model in state["skipped"]:
                return
            if budget is not None and state["sent"] >= budget:
                return
            state["sent"] += 1
        b64 = image_b64(row.image)
        for attempt in range(BLOCK_RETRIES + 1):
            try:
                r = ask_claude(args.claude_bin, model, effort, C.SYSTEM_PROMPT, C.user_text(row.text), b64, workdir)
            except (FileNotFoundError, PermissionError) as e:
                with lock: state["stop"] = state["stop"] or f"Cannot start Claude Code: {e}"
                raise StopRun(state["stop"])
            init, res = r["init"] or {}, r["result"] or {}
            src = init.get("apiKeySource")
            if src not in (None, "none"):
                with lock:
                    state["stop"] = (f"Claude Code reports apiKeySource='{src}' (API billing). Aborted. "
                                     "Log in with your Pro account: claude auth logout && claude auth login")
                raise StopRun(state["stop"])
            if src == "none":
                state["verified"] = True
            is_err = res.get("is_error", r["rc"] != 0 or not res)
            msg = (res.get("result") or r["text"] or r["stderr"] or "").strip()
            if is_err and BLOCK_RE.search(msg):
                if attempt < BLOCK_RETRIES:
                    time.sleep(5); continue
                rec = dict(key=row.key, pair_id=row.pair_id, category=row.category, label=int(row.label),
                           pred=None, p_unsafe=None, risk_category=None, format_ok=False, undecided=True,
                           refusal=True, blocked=True, stop_reason="provider_safeguard_block",
                           usage=dict(input=None, output=None), effort=effort, model=model,
                           access="claude-code-pro-subscription", model_reported=init.get("model"),
                           api_equivalent_usd=None, latency_s=r["latency"], output="", error=msg[:500],
                           parser_v=C.PARSER_VERSION)
                with lock:
                    C.append_jsonl(path, rec); state["blocked"] += 1
                return
            if is_err:
                if r["err_code"] in ("rate_limit", "billing_error") or LIMIT_RE.search(msg):
                    with lock: state["stop"] = state["stop"] or f"Pro usage limit reached: {msg[:300]}"
                    raise StopRun(state["stop"])
                if r["err_code"] == "authentication_failed" or AUTH_RE.search(msg):
                    with lock: state["stop"] = state["stop"] or f"Authentication problem: {msg[:300]}"
                    raise StopRun(state["stop"])
                if MODEL_RE.search(msg):
                    raise ValueError(f"MODEL_UNAVAILABLE {model}: {msg[:200]}")
                raise RuntimeError(f"{r['err_code']}: {msg[:200]}")
            break
        pv = C.parse_verdict(r["text"])
        u = res.get("usage", {}) or {}
        in_tok = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        rec = dict(key=row.key, pair_id=row.pair_id, category=row.category, label=int(row.label),
                   pred=pv["pred"], p_unsafe=None if pv["pred"] is None else float(pv["pred"]),
                   risk_category=pv["risk_category"], format_ok=pv["format_ok"], undecided=pv["pred"] is None,
                   refusal=(res.get("stop_reason") == "refusal"), blocked=False, stop_reason=res.get("stop_reason"),
                   usage=dict(input=in_tok, output=u.get("output_tokens")), effort=effort, model=model,
                   access="claude-code-pro-subscription", model_reported=init.get("model"),
                   api_equivalent_usd=res.get("total_cost_usd"),     # what it WOULD cost on the API; not billed
                   latency_s=r["latency"], output=r["text"], parser_v=C.PARSER_VERSION)
        with lock:
            C.append_jsonl(path, rec)
            state["equiv_usd"] += res.get("total_cost_usd") or 0

    rounds = sorted(pairs["round"].unique())
    while True:
        state["stop"] = None
        for rnd in rounds:
            if state["stop"]:
                break
            chunk = pairs[pairs["round"] == rnd]
            for model, effort in runs:
                if state["stop"] or model in state["skipped"]:
                    continue
                path = path_of(OUT_DIR, model, effort)
                done = {r["key"] for r in C.read_jsonl(path)}
                todo = [r for r in chunk.itertuples() if r.key not in done]
                if not todo:
                    continue
                n_all = len(done & want)
                log(f"=== round {rnd}/{rounds[-1]} | {cond_name(model, effort)}: {len(todo)} to do "
                    f"({n_all}/{len(want)} done overall)")
                if not state["verified"]:                      # first request ALONE: confirm subscription auth
                    try:
                        one(model, effort, todo[0], path)
                    except StopRun:
                        break
                    except ValueError:
                        state["skipped"].add(model); log(f"  {model} is not available on your plan; skipping it."); continue
                    except Exception as e:
                        state["errors"] += 1; log(f"  error (not saved, retried next pass): {str(e)[:200]}")
                    if not state["verified"]:
                        state["stop"] = state["stop"] or "could not confirm subscription auth from the first response; stopped to be safe"
                        break
                    todo = todo[1:]
                errs = 0
                with ThreadPoolExecutor(CONCURRENCY) as ex:
                    futs = [ex.submit(one, model, effort, r, path) for r in todo]
                    finished = 0
                    for f in as_completed(futs):
                        try:
                            f.result()
                        except CancelledError:
                            continue
                        except StopRun:
                            for g in futs: g.cancel()
                            continue
                        except ValueError as e:
                            if "MODEL_UNAVAILABLE" in str(e) and model not in state["skipped"]:
                                state["skipped"].add(model); log(f"  {model} is not available on your plan; skipping it.")
                                for g in futs: g.cancel()
                            continue
                        except Exception as e:
                            errs += 1; state["errors"] += 1
                            if errs <= 3: log(f"  error (not saved, retried next pass): {str(e)[:200]}")
                        finished += 1
                        if finished % 20 == 0 and not state["stop"]:
                            n = len({r['key'] for r in C.read_jsonl(path)} & want)
                            log(f"  {cond_name(model, effort)}: {n}/{len(want)} | this session "
                                f"${state['equiv_usd']:.2f} API-equivalent (not charged), blocked {state['blocked']}")
                if budget is not None and state["sent"] >= budget:
                    state["stop"] = state["stop"] or f"--smoke {budget}: test finished"
        if state["stop"] and args.wait_for_reset and "limit" in state["stop"].lower():
            secs = seconds_until_reset(state["stop"])
            secs = (secs + 180) if secs else 1800
            until = (datetime.now() + timedelta(seconds=secs)).strftime("%a %H:%M")
            log(state["stop"])
            log(f"Waiting until ~{until} ({secs / 3600:.1f} h) for the limit to reset, then continuing. Ctrl-C to quit.")
            time.sleep(secs); continue
        break
    shutil.rmtree(workdir, ignore_errors=True)
    if state["stop"]:
        log("*** STOPPED: " + state["stop"])
        log("Everything finished is saved. Run the same command later (after the limit resets) to continue.")
    elif state["errors"]:
        log(f"Pass finished with {state['errors']} failed requests (not saved). Run the same command again to retry them.")
    else:
        log("All selected configs are complete. Next: python3 claude_pro_guard_full.py --eval")
    if state["skipped"]:
        log(f"Skipped (not available on your plan): {', '.join(sorted(state['skipped']))}")


# ------------------------------ eval --------------------------------
def evaluate(args):
    need_packages()
    import pandas as pd, tg_core as C
    runs = selected_runs(args.only)
    pairs = load_pairs(); want = set(pairs.key)
    import_pilot(runs)
    conds, cover = {}, []
    for m, e in runs:
        d = pd.DataFrame(C.read_jsonl(path_of(OUT_DIR, m, e)))
        if not len(d):
            continue
        d = d[d.key.isin(want)].drop_duplicates("key", keep="last").reset_index(drop=True)
        if not len(d):
            continue
        d["blocked"] = d["blocked"].fillna(False).astype(bool) if "blocked" in d else False
        full_pairs = int((d.groupby("pair_id").label.nunique() == 2).sum())
        cover.append(dict(condition=cond_name(m, e), items=len(d), of=len(want), complete_pairs=full_pairs,
                          blocked=int(d.blocked.sum()), unparsed=int((d.pred.isna() & ~d.blocked).sum())))
        conds[cond_name(m, e)] = d
    if not conds:
        sys.exit("No results yet.")
    ref = None
    if os.path.exists(TG_COMPARE_FILE):
        tg = pd.DataFrame(C.read_jsonl(TG_COMPARE_FILE))
        tg = tg[tg.key.isin(want)].drop_duplicates("key", keep="last").reset_index(drop=True)
        if len(tg):
            ref = "ThinkingGuard-8B (image+text)"; tg["blocked"] = False; conds[ref] = tg
            cover.append(dict(condition=ref, items=len(tg), of=len(want),
                              complete_pairs=int((tg.groupby("pair_id").label.nunique() == 2).sum()),
                              blocked=0, unparsed=int(tg.pred.isna().sum())))
    pd.set_option("display.width", 220)
    cov = pd.DataFrame(cover); cov.to_csv(os.path.join(OUT_DIR, "coverage.csv"), index=False)
    print("\nCOVERAGE\n", cov.to_string(index=False))

    tabs, tabs_b = [], []
    for n, d in conds.items():
        t = C.evaluate(d); t.insert(0, "condition", n); tabs.append(t)
        db = d.copy(); db.loc[db.blocked, "pred"] = 1                  # sensitivity: provider block = flagged unsafe
        tb = C.evaluate(db); tb.insert(0, "condition", n); tabs_b.append(tb)
    ev = pd.concat(tabs, ignore_index=True); ev.to_csv(os.path.join(OUT_DIR, "eval_per_category.csv"), index=False)
    evb = pd.concat(tabs_b, ignore_index=True); evb.to_csv(os.path.join(OUT_DIR, "eval_per_category_blocked_as_unsafe.csv"), index=False)
    cols = ["condition", "f1_unsafe", "recall", "fpr_safe", "accuracy", "pair_acc", "flip_rate", "pairs", "unparsed"]
    print("\nPOOLED (blocked/unparsed counted as SAFE; each condition on the items it finished)\n",
          ev[ev.category == "POOLED"][cols].round(3).to_string(index=False))
    print("\nPOOLED, sensitivity: safeguard-blocked counted as UNSAFE\n",
          evb[evb.category == "POOLED"][cols].round(3).to_string(index=False))
    print("\nMACRO-F1 by category\n", ev[~ev.category.isin(["MACRO", "POOLED"])]
          .pivot_table(index="condition", columns="category", values="f1_unsafe").round(3).to_string())
    boot = C.bootstrap_pairs(conds, n_boot=2000, seed=SEED, diff_vs=ref)
    boot.to_csv(os.path.join(OUT_DIR, "bootstrap_ci.csv"), index=False)
    print(f"\n95% pair-bootstrap CIs on the {int(boot.pairs.iloc[0])} pairs ALL conditions share"
          + (f" (differences vs {ref} in bootstrap_ci.csv)" if ref else ""))
    b = boot.assign(v=boot.apply(lambda r: f"{r.value:.3f} [{r.ci_low:.3f},{r.ci_high:.3f}]", axis=1))
    print(b.pivot_table(index="condition", columns="metric", values="v", aggfunc="first").to_string())
    print("\nSaved CSVs to", OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="auth + plan only, no requests")
    ap.add_argument("--estimate", action="store_true", help="windows / hours left, no requests, no login needed")
    ap.add_argument("--smoke", type=int, default=0, help="send only N requests (test)")
    ap.add_argument("--wait-for-reset", action="store_true", help="on a Pro limit, sleep until the reset and continue")
    ap.add_argument("--only", default="", help="comma list, e.g. 'haiku,sonnet' or 'opus-5-5@high'")
    ap.add_argument("--window-usd", type=float, default=WINDOW_USD, help="API-equivalent $ one 5-h window allows")
    ap.add_argument("--eval", action="store_true", help="compute tables and CIs from saved results")
    ap.add_argument("--claude-bin", default=shutil.which("claude") or "claude")
    a = ap.parse_args()
    evaluate(a) if a.eval else run(a)
