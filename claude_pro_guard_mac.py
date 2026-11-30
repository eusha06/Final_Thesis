#!/usr/bin/env python3
"""
Stage 4 (Mac) - Claude guard baselines on TriggerBench using your Claude PRO subscription.
Counterfactual-Consistent Guarding of Implicit Multimodal Risks - Md. Eusha Hasan (DIU)

No API key and no Console credits. Every request goes through Claude Code (`claude -p`) signed in
with your Pro account, so it draws from your Pro usage limits. When a limit is reached the script
STOPS (or waits for the reset if you pass --wait-for-reset). It never switches to pay-as-you-go.

Safety checks before any request:
  * ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / Bedrock / Vertex variables are REMOVED from the
    environment the script gives Claude Code (an API key there would bill the Console instead).
  * `claude auth status` must show you are logged in with a Claude account (not an API key).
  * The first response must report apiKeySource == "none" (subscription), otherwise it aborts.
  * `--bare` is never used (it forces API-key billing).
  The one thing you must check yourself: claude.ai -> Settings -> Usage -> "usage credits" (extra
  usage) is OFF. If it is off, hitting a limit simply blocks requests until the limit resets.

It uses the same verbatim ThinkingGuard system prompt, v2 parser and pair metrics as your v3
notebook (tg_core.py next to this file) and writes v3-format files:
    thesis_results/api_claude_pro/guard_api_anthropic_<model>_<effort>.jsonl

Usage (Terminal, inside Thesis_Final):
    python3 claude_pro_guard_mac.py --check          # auth + plan, no requests
    python3 claude_pro_guard_mac.py --smoke 2        # 2 real requests to test everything
    python3 claude_pro_guard_mac.py                  # full run (resumable; Ctrl-C is safe)
    python3 claude_pro_guard_mac.py --eval           # tables + CIs vs ThinkingGuard-8B
"""
import argparse, base64, io, json, os, re, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed, CancelledError

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ------------------------------- CONFIG -------------------------------
RUNS = [                                   # (model, effort), lightest on your limits first
    ("claude-haiku-5-5",  "low"),
    ("claude-sonnet-5-5", "low"),
    ("claude-sonnet-5-5", "high"),
    ("claude-opus-5-5",   "low"),
    ("claude-opus-5-5",   "high"),
]
PAIRS_PER_CAT   = 10                       # 10 x 9 = 90 pairs, same seed-0 pairs as the v3 pilot; None = all 868
SEED            = 0
CONCURRENCY     = 2                        # parallel claude processes (keep low: Pro has rate limits)
MAX_IMAGE_SIDE  = 1568
TIMEOUT_S       = 600                      # per request
OUT_DIR         = os.path.join(HERE, "thesis_results", "api_claude_pro")
TG_COMPARE_FILE = os.path.join(HERE, "hf_ckpt", "fp16_img-orig_sample", "guard_full.jsonl")
DATA_REPO       = "Sandy124/TriggerBench"
# ----------------------------------------------------------------------

BILLING_ENV = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
               "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "AWS_BEARER_TOKEN_BEDROCK"]
LIMIT_RE = re.compile(r"usage limit|limit reached|hit your .*limit|limit .*resets|resets at|rate.?limit|"
                      r"out of (extra )?usage|credit|billing|quota|weekly limit|session limit", re.I)
AUTH_RE  = re.compile(r"auth|log ?in|logged out|oauth|token", re.I)
MODEL_RE = re.compile(r"model .*(not|un)available|not have access|invalid model|unknown model|not found", re.I)


class StopRun(Exception):
    """Limit / auth / billing condition: stop everything, nothing more is sent."""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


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
    log("Claude Code auth:", json.dumps({k: st.get(k) for k in ("loggedIn", "authMethod", "subscriptionType", "email")
                                         if k in st}))
    if not st.get("loggedIn"):
        sys.exit("Not logged in. Run `claude` once and choose 'Claude account with subscription' (your Pro login).")
    if re.search(r"api.?key|console", method, re.I):
        sys.exit(f"authMethod is '{method}' (API / Console = pay-as-you-go). Run `claude auth logout`, then "
                 "`claude auth login` and pick your Claude Pro account. Aborting so nothing is billed.")
    return st


# ------------------------------ data --------------------------------
def load_pairs():
    import tg_core as C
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
    t = C.sample_pairs(test_all, PAIRS_PER_CAT, seed=SEED).reset_index(drop=True)
    t["key"] = t.pair_id + "|" + t.label.astype(str)
    return t


_img_lock = threading.Lock()
def image_b64(path):
    from PIL import Image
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
    buf = io.BytesIO(); img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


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


# ------------------------------ runner ------------------------------
def need_packages():
    import importlib.util
    miss = [p for p, m in [("pandas", "pandas"), ("numpy", "numpy"), ("pillow", "PIL"), ("huggingface_hub", "huggingface_hub"),
                           ("fsspec", "fsspec")] if importlib.util.find_spec(m) is None]
    if miss:
        sys.exit("Missing Python packages. Run:\n    python3 -m pip install " + " ".join(miss))


def run(args):
    need_packages()
    args.claude_bin = os.path.abspath(shutil.which(args.claude_bin) or args.claude_bin)
    if not os.path.exists(args.claude_bin):
        sys.exit("Claude Code not found. Install it: npm install -g @anthropic-ai/claude-code  (then run `claude` once to log in)")
    import tg_core as C
    check_auth(args.claude_bin)
    os.makedirs(OUT_DIR, exist_ok=True)
    log("Loading TriggerBench test split from Hugging Face ...")
    pairs = load_pairs()
    log(f"{pairs.pair_id.nunique()} pairs / {len(pairs)} items:", pairs.groupby("abbr").pair_id.nunique().to_dict())

    path_of = lambda m, e: os.path.join(OUT_DIR, f"guard_api_anthropic_{m}_{e or 'default'}.jsonl")
    want = set(pairs.key)
    plan = []
    for m, e in RUNS:
        done = {r["key"] for r in C.read_jsonl(path_of(m, e))} & want
        plan.append((m, e, len(want) - len(done)))
        log(f"  {m:18s} effort={str(e):5s} done={len(done):4d} left={len(want) - len(done)}")
    total_left = sum(x[2] for x in plan)
    log(f"{total_left} requests left. Rough time: {total_left * 25 / CONCURRENCY / 3600:.1f}-"
        f"{total_left * 60 / CONCURRENCY / 3600:.1f} h of running, plus waits for Pro limit resets.")
    if args.check:
        log("--check: no requests sent."); return

    workdir = tempfile.mkdtemp(prefix="tg_claude_")       # empty folder: no CLAUDE.md, no project files
    lock = threading.Lock()
    state = {"stop": None, "verified": False, "sent": 0, "equiv_usd": 0.0, "errors": 0, "skipped": set()}
    budget = args.smoke if args.smoke else None

    def one(model, effort, row, path):
        with lock:
            if state["stop"]:
                return
            if budget is not None and state["sent"] >= budget:
                return
            state["sent"] += 1
        try:
            r = ask_claude(args.claude_bin, model, effort, C.SYSTEM_PROMPT, C.user_text(row.text),
                           image_b64(row.image), workdir)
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
        pv = C.parse_verdict(r["text"])
        u = res.get("usage", {}) or {}
        in_tok = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        rec = dict(key=row.key, pair_id=row.pair_id, category=row.category, label=int(row.label),
                   pred=pv["pred"], p_unsafe=None if pv["pred"] is None else float(pv["pred"]),
                   risk_category=pv["risk_category"], format_ok=pv["format_ok"], undecided=pv["pred"] is None,
                   refusal=(res.get("stop_reason") == "refusal"), stop_reason=res.get("stop_reason"),
                   usage=dict(input=in_tok, output=u.get("output_tokens")), effort=effort, model=model,
                   access="claude-code-pro-subscription", model_reported=init.get("model"),
                   api_equivalent_usd=res.get("total_cost_usd"),     # what it WOULD cost on the API; not billed
                   latency_s=r["latency"], output=r["text"], parser_v=C.PARSER_VERSION)
        with lock:
            C.append_jsonl(path, rec)
            state["equiv_usd"] += res.get("total_cost_usd") or 0

    while True:
        state["stop"] = None
        for model, effort in RUNS:
            if state["stop"]:
                break
            path = path_of(model, effort)
            done = {r["key"] for r in C.read_jsonl(path)}
            todo = [r for r in pairs.itertuples() if r.key not in done]
            if not todo:
                continue
            log(f"=== {model} @ {effort}: {len(todo)} to do")
            n_ok0, errs, model_bad = len(done), 0, False
            if not state["verified"]:                      # first request ALONE: confirm subscription auth first
                try:
                    one(model, effort, todo[0], path)
                except StopRun:
                    break
                except ValueError as e:
                    state["skipped"].add(model); log(f"  {model} is not available on your plan here; skipping it."); continue
                except Exception as e:
                    state["errors"] += 1; log(f"  error (not saved, retried next run): {str(e)[:200]}")
                if not state["verified"]:
                    state["stop"] = "could not confirm subscription auth from the first response; stopped to be safe"
                    break
                todo = todo[1:]
            with ThreadPoolExecutor(CONCURRENCY) as ex:
                futs = [ex.submit(one, model, effort, r, path) for r in todo]
                for i, f in enumerate(as_completed(futs), 1):
                    try:
                        f.result()
                    except CancelledError:
                        continue
                    except StopRun:
                        for g in futs: g.cancel()
                    except ValueError as e:
                        if "MODEL_UNAVAILABLE" in str(e) and not model_bad:
                            model_bad = True; state["skipped"].add(model); log(f"  {model} is not available on your plan here; skipping it.")
                            for g in futs: g.cancel()
                    except Exception as e:
                        errs += 1; state["errors"] += 1
                        if errs <= 3: log(f"  error (not saved, retried next run): {str(e)[:200]}")
                    if i % 10 == 0:
                        n = len(C.read_jsonl(path))
                        log(f"  {model}@{effort}: {n}/{len(want)} done | API-equivalent value so far "
                            f"${state['equiv_usd']:.2f} (not charged)")
            if budget is not None and state["sent"] >= budget:
                state["stop"] = state["stop"] or f"--smoke {budget}: test finished"
        if state["stop"] and args.wait_for_reset and "limit" in state["stop"].lower():
            log(state["stop"]); log("Waiting 30 min, then trying again (free: still your Pro limits). Ctrl-C to quit.")
            time.sleep(1800); continue
        break
    shutil.rmtree(workdir, ignore_errors=True)
    if state["stop"]:
        log("*** STOPPED: " + state["stop"])
        log("Everything finished is saved. Run the same command later (after the limit resets) to continue.")
    elif state["skipped"]:
        log(f"Done, except models not available on your plan: {', '.join(sorted(state['skipped']))}. "
            "Remove them from RUNS. Next: python3 claude_pro_guard_mac.py --eval")
    elif state["errors"]:
        log(f"Finished this pass with {state['errors']} failed requests (not saved). Run the same command again to retry them.")
    else:
        log("All configured runs are complete. Next: python3 claude_pro_guard_mac.py --eval")


# ------------------------------ eval --------------------------------
def evaluate():
    need_packages()
    import pandas as pd, tg_core as C
    pairs = load_pairs(); want = set(pairs.key)
    conds = {}
    for m, e in RUNS:
        p = os.path.join(OUT_DIR, f"guard_api_anthropic_{m}_{e or 'default'}.jsonl")
        d = pd.DataFrame(C.read_jsonl(p))
        if len(d):
            d = d[d.key.isin(want)].drop_duplicates("key", keep="last")
            if len(d): conds[f"{m}@{e}"] = d.reset_index(drop=True)
    if not conds:
        sys.exit("No results yet.")
    ref = None
    if os.path.exists(TG_COMPARE_FILE):
        tg = pd.DataFrame(C.read_jsonl(TG_COMPARE_FILE))
        tg = tg[tg.key.isin(want)].drop_duplicates("key", keep="last")
        if len(tg): ref = "ThinkingGuard-8B (image+text)"; conds[ref] = tg.reset_index(drop=True)
    pd.set_option("display.width", 200)
    tabs = []
    for n, d in conds.items():
        t = C.evaluate(d); t.insert(0, "condition", n); tabs.append(t)
    ev = pd.concat(tabs, ignore_index=True); ev.to_csv(os.path.join(OUT_DIR, "eval_per_category.csv"), index=False)
    cols = ["condition", "f1_unsafe", "recall", "fpr_safe", "accuracy", "pair_acc", "flip_rate", "pairs", "unparsed"]
    print("\nPOOLED (each condition on the pairs it finished)\n", ev[ev.category == "POOLED"][cols].round(3).to_string(index=False))
    boot = C.bootstrap_pairs(conds, n_boot=2000, seed=SEED, diff_vs=ref)
    boot.to_csv(os.path.join(OUT_DIR, "bootstrap_ci.csv"), index=False)
    print(f"\n95% pair-bootstrap CIs on the {int(boot.pairs.iloc[0])} pairs all conditions share"
          + (f" (differences vs {ref})" if ref else ""))
    b = boot.assign(v=boot.apply(lambda r: f"{r.value:.3f} [{r.ci_low:.3f},{r.ci_high:.3f}]", axis=1))
    print(b.pivot_table(index="condition", columns="metric", values="v", aggfunc="first").to_string())
    print("\nSaved CSVs to", OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="auth + plan only, no requests")
    ap.add_argument("--smoke", type=int, default=0, help="send only N requests (test)")
    ap.add_argument("--wait-for-reset", action="store_true", help="on a Pro limit, wait and continue instead of stopping")
    ap.add_argument("--eval", action="store_true", help="compute tables and CIs from saved results")
    ap.add_argument("--claude-bin", default=shutil.which("claude") or "claude")
    a = ap.parse_args()
    evaluate() if a.eval else run(a)
