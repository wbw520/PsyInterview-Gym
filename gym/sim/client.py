"""Minimal OpenAI-compatible chat client for the endpoints started by serve/serve.sh (no third-party packages).

Every call is a pure function of (endpoint, messages, sampling); seeds are passed through so that batched serving can be
checked for reproducibility. Returns text plus usage and, when requested, token logprobs.
"""
from __future__ import annotations
IG_ROOT = __import__("os").environ.get("IG_ROOT", ".")

import json
import os
import time
import random
import re
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINTS = Path(os.environ.get("IG_ENDPOINTS", IG_ROOT + "/outputs/interview-gym/endpoints"))


SERVICES = Path(os.environ.get("IG_SERVICES", IG_ROOT + "/research/jobs/services"))
MODELS = json.load(open(Path(__file__).resolve().parents[2] / "serve" / "models.json"))


# Instances of one model that serve together (user: 'why does each serve its own families and not both
# together?'): a call to the first name goes to one of the READY instances, drawn at random per call, so the load evens out
# and the build goes on when one of them is down. Same weights, image and options (serve/models.json); files and logs keep
# the first name.
POOLS = {"kimi-k26-ep8": ("kimi-k26-ep8", "kimi2-k26-ep8", "kimi3-k26-ep8")}


def _ready(name: str) -> dict | None:
    sf = SERVICES / name / "service.json"
    if sf.exists():
        try:
            svc = json.load(open(sf))
        except (OSError, json.JSONDecodeError):
            return None
        if svc.get("status") == "ready" and svc.get("url_resolved"):
            spec = MODELS.get(name, {})
            return {"name": name, "base_url": svc["url_resolved"].rstrip("/"), "model": spec.get("model", name), "engine": spec.get("engine", "sglang")}
    return None


FAMILY_POOL = os.environ.get("GYM_FAMILY_POOL", "1") == "1"
_FAMILY = re.compile(r"^(gemma4-31b|qwen38-27b|deepseek-v4f|muse-glimmer|glm53-flash)(-\d+)?$")   # GLM added (two instances)
_FAM_CACHE: dict[str, tuple[float, list[dict]]] = {}


def _family_ready(fam: str) -> list[dict]:
    now = time.time(); hit = _FAM_CACHE.get(fam)
    if hit and now - hit[0] < 20:
        return hit[1]
    up = []
    for d in SERVICES.glob(f"{fam}*"):
        m = _FAMILY.match(d.name)
        if m and m.group(1) == fam:
            e = _ready(d.name)
            if e:
                up.append(e)
    _FAM_CACHE[fam] = (now, up)
    return up


def endpoint(name: str) -> dict:
    """A hosted API model (models.json engine 'openai') first; then a job-runner service (research/jobs/services/<name>/
    service.json, status ready); the older serve.sh registry (outputs/interview-gym/endpoints/<name>.json) is the fallback."""
    spec = MODELS.get(name, {})
    if spec.get("engine") == "openai":
        if not spec.get("model"):
            raise RuntimeError(f"{name}: the exact API model id is not set in serve/models.json yet")
        return {"name": name, "base_url": spec["base_url"].rstrip("/"), "model": spec["model"], "engine": "openai"}
    if spec.get("base_url"):   # a server you started yourself: set base_url (e.g. http://host:port/v1) in serve/models.json
        return {"name": name, "base_url": spec["base_url"].rstrip("/"), "model": spec.get("model", name), "engine": spec.get("engine", "sglang")}
    if name in POOLS:
        up = [e for e in (_ready(m) for m in POOLS[name]) if e]
        if up:
            e = dict(up[random.randrange(len(up))]); e["instance"] = e["name"]; e["requested"] = name
            return e
    if FAMILY_POOL and _FAMILY.match(name):
        # a patient's turn goes to any READY replica of its family (families that have finished give their
        # cards to those still running - replicas come and go while a build runs). Listing is cached for a few seconds.
        fam = _FAMILY.match(name).group(1)
        up = _family_ready(fam)
        if up:
            # 'name' stays the INSTANCE's name: vLLM servers answer only to their own served-model-name (a request with the
            # family name that lands on another replica gets HTTP 404).
            e = dict(up[random.randrange(len(up))]); e["instance"] = e["name"]; e["requested"] = name
            return e
    e = _ready(name)
    if e:
        return e
    return json.load(open(ENDPOINTS / f"{name}.json"))


def chat(name: str, messages: list[dict], *, max_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.95,
         seed: int | None = None, logprobs: bool = False, stop: list[str] | None = None, extra: dict | None = None,
         timeout: float = 300.0, retries: int = 3) -> dict:
    ep = endpoint(name)
    # models that reason before answering even at their lowest setting (Muse Glimmer) get extra room for the hidden reasoning,
    # so that the visible answer keeps the same cap as every other family (serve/models.json 'reasoning_budget')
    max_tokens = max_tokens + int(MODELS.get(name, {}).get("reasoning_budget", 0))
    if ep["engine"] == "openai":
        return _openai_chat(ep, messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed,
                            extra=extra, timeout=timeout)
    body = {"model": ep["model"] if ep["engine"] == "sglang" else ep["name"], "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p}
    if seed is not None:
        body["seed"] = seed
    if logprobs:
        body["logprobs"] = True; body["top_logprobs"] = 1
    if stop:
        body["stop"] = stop
    strip_think = bool(extra and extra.get("_strip_think"))
    if strip_think:                               # thinking ablation: room for the reasoning on top of the answer cap
        extra = {k: v for k, v in extra.items() if k != "_strip_think"}
        max_tokens += int(os.environ.get("GYM_THINK_BUDGET", "6000")); body["max_tokens"] = max_tokens
    if extra and extra.get("_answer_prefix"):     # Muse Glimmer: open the answer channel directly (no reasoning channel)
        rest = {k: v for k, v in extra.items() if k not in ("_answer_prefix", "chat_template_kwargs")}
        return _closed_think_completion(ep, name, messages, body, rest, timeout, retries, suffix=extra["_answer_prefix"],
                                        template_kwargs=extra.get("chat_template_kwargs"))
    if extra and extra.get("_prefill_empty_think"):
        # GLM-5.x has no thinking toggle in its template (only reasoning_effort); an empty <think></think> assistant prefill
        # continued by the model skips the reasoning entirely.
        body["messages"] = messages + [{"role": "assistant", "content": "<think></think>"}]
        body["add_generation_prompt"] = False; body["continue_final_message"] = True
        extra = {k: v for k, v in extra.items() if k != "_prefill_empty_think"}
    if extra:
        body.update(extra)
    req = urllib.request.Request(ep["base_url"] + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.load(r)
            ch = out["choices"][0]
            txt = ch["message"]["content"]; reasoning = ch["message"].get("reasoning_content")
            if strip_think and txt:
                if "</think>" in txt:
                    reasoning, txt = txt.rsplit("</think>", 1); txt = txt.strip()
                else:   # reasoning never closed (cut at the budget or no closing tag): no answer - the caller resamples
                    reasoning, txt = txt, ""
            return {"text": txt, "finish_reason": ch.get("finish_reason"), "usage": out.get("usage", {}),
                    "logprobs": ch.get("logprobs"), "raw_reasoning": reasoning}
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as e:  # noqa: PERF203
            last = e; time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"chat failed on {name}: {last}")


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _closed_think_completion(ep, name, messages, body, extra, timeout, retries, suffix: str = "\n</think>\n\n",
                             template_kwargs: dict | None = None) -> dict:
    """Generate through /v1/completions after a fixed suffix: render the prompt with the server's own chat template
    (/tokenize, add_generation_prompt), append the tokens of `suffix` and complete. Used to open a model's answer channel
    directly when its chat template has no switch for thinking."""
    root = ep["base_url"][: -len("/v1")] if ep["base_url"].endswith("/v1") else ep["base_url"]
    last = None
    for attempt in range(retries):
        try:
            tb = {"model": body["model"], "messages": messages, "add_generation_prompt": True}
            if template_kwargs:
                tb["chat_template_kwargs"] = template_kwargs
            ids = _post(root + "/tokenize", tb, timeout)["tokens"]
            suf = _post(root + "/tokenize", {"model": body["model"], "prompt": suffix, "add_special_tokens": False}, timeout)["tokens"]
            cb = {k: v for k, v in body.items() if k not in ("messages", "logprobs", "top_logprobs")}
            cb["prompt"] = ids + suf
            if body.get("logprobs"):
                cb["logprobs"] = 1
            cb.update(extra)
            out = _post(ep["base_url"] + "/completions", cb, timeout)
            ch = out["choices"][0]
            # As a reasoning parser would, keep only the text after the last '</think>'; the discarded part is returned as
            # raw_reasoning.
            txt = ch["text"]; draft = None
            if "</think>" in txt:
                draft, txt = txt.rsplit("</think>", 1)
            return {"text": txt.strip(), "finish_reason": ch.get("finish_reason"), "usage": out.get("usage", {}),
                    "logprobs": ch.get("logprobs"), "raw_reasoning": draft}
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, KeyError) as e:  # noqa: PERF203
            last = e; time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"chat failed on {name}: {last}")


_DROPPED: dict[str, set] = {}   # per API model: request parameters the API rejected once (then never sent again)


API_USAGE = Path(IG_ROOT + "/outputs/interview-gym/api_usage.jsonl")


API_BUDGET = Path(IG_ROOT + "/outputs/interview-gym/api_budget.json")
_SPENT = {"usd": None, "calls": 0}


def _rate(b: dict, model: str | None) -> float:
    """All-in USD per M input tokens for a model: api_budget.json 'usd_per_m_input_by_model' (models priced
    differently) else the default 'usd_per_m_input'."""
    return float((b.get("usd_per_m_input_by_model") or {}).get(model or "", b["usd_per_m_input"]))


def _spent_since(start: str, b: dict) -> float:
    total = 0.0
    if API_USAGE.exists():
        for l in open(API_USAGE):
            try:
                x = json.loads(l)
            except json.JSONDecodeError:
                continue
            if x.get("t", "") >= start:
                total += x.get("in", 0) / 1e6 * _rate(b, x.get("model"))
    return total


def _check_budget() -> None:
    """Hard spend cap: estimated USD since the budget's start time, from logged input tokens at the
    all-in rate observed in. Re-reads the log every 200 calls so parallel processes see each other."""
    if not API_BUDGET.exists():
        raise RuntimeError(f"no API budget file {API_BUDGET}: API calls are blocked until a budget is set")
    b = json.load(open(API_BUDGET))
    if _SPENT["usd"] is None or _SPENT["calls"] % 200 == 0:
        _SPENT["usd"] = _spent_since(b["start"], b)
    _SPENT["calls"] += 1
    if _SPENT["usd"] >= b["usd_cap"]:
        raise RuntimeError(f"API budget reached: about USD {_SPENT['usd']:.0f} spent since {b['start']} (cap USD {b['usd_cap']})")


def _log_usage(model: str, u: dict) -> None:
    """Token counts only (no content, no key), one line per API call, for the budget."""
    try:
        with open(API_USAGE, "a") as fh:
            fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "in": u.get("prompt_tokens", 0),
                                 "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                 "out": u.get("completion_tokens", 0),
                                 "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)}) + "\n")
    except OSError:
        pass


def _api_key() -> str:
    """OpenAI key BY NAME only: the environment variable, else the user's file ~/.openai_api_key. Never printed or logged."""
    k = os.environ.get("OPENAI_API_KEY")
    if not k:
        f = Path.home() / ".openai_api_key"
        if not f.exists():
            raise RuntimeError("no OpenAI key: the user stores it in ~/.openai_api_key (mode 600)")
        k = f.read_text().strip()
    return k


def _openai_chat(ep, messages, *, max_tokens, temperature, top_p, seed, extra, timeout, retries: int = 6) -> dict:
    """Hosted API PATIENT only.
    GPT-5.x: max_completion_tokens instead of max_tokens; reasoning effort from `extra`; parameters the API rejects
    (temperature / top_p / seed for reasoning models) are dropped once and recorded in the result."""
    body = {"model": ep["model"], "messages": messages, "max_completion_tokens": max_tokens, "temperature": temperature,
            "top_p": top_p}
    if seed is not None:
        body["seed"] = seed
    body.update({k: v for k, v in (extra or {}).items() if not k.startswith("_")})
    dropped = _DROPPED.setdefault(ep["model"], set())
    _check_budget()
    last = None
    for attempt in range(retries):
        b = {k: v for k, v in body.items() if k not in dropped}
        req = urllib.request.Request(ep["base_url"] + "/chat/completions", data=json.dumps(b).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + _api_key()})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.load(r)
            ch = out["choices"][0]
            _log_usage(ep["model"], out.get("usage", {}))
            if _SPENT["usd"] is not None:
                _SPENT["usd"] += out.get("usage", {}).get("prompt_tokens", 0) / 1e6 * _rate(json.load(open(API_BUDGET)), ep["model"])
            return {"text": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason"), "usage": out.get("usage", {}),
                    "logprobs": None, "raw_reasoning": None, "refusal": ch["message"].get("refusal"), "dropped_params": sorted(dropped)}
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:600]; last = f"HTTP {e.code}: {msg}"
            if e.code == 400:
                bad = [p for p in ("temperature", "top_p", "seed", "reasoning_effort") if p in msg and p in b]
                if bad:
                    dropped.update(bad[:1]); continue
                raise RuntimeError(f"API rejected the request: {last}")
            time.sleep(min(60, 5 * 2 ** attempt))   # 429 / 5xx: back off
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:  # noqa: PERF203
            last = e; time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"API chat failed on {ep['name']}: {last}")


def no_think(engine_name: str) -> dict:
    """Extra body that switches off native thinking for families that default to it (Qwen3.x via chat-template kwarg).
    GYM_THINKING=1 switches Qwen's thinking ON; the reasoning is stripped from the answer."""
    if engine_name.startswith("qwen") and os.environ.get("GYM_THINKING") == "1":
        return {"chat_template_kwargs": {"enable_thinking": True}, "_strip_think": True}
    if engine_name.startswith("qwen"):                  # Qwen3.x exposes the toggle in its chat template
    # the earlier build: min_tokens 2. With thinking off, Qwen3.8 sometimes ends its answer with the FIRST token (EOS, 1 completion
    # token, empty text) and does so for every seed; in the earlier build Qwen training pool 14% of checker probes had at least
    # one empty answer despite 4 resamples. Forbidding EOS as the first token gives ordinary answers,
        # short ones included ('No.'), checked on 6 such turns.
        return {"chat_template_kwargs": {"enable_thinking": False}, "min_tokens": 2}
    if engine_name.startswith("muse"):                  # Muse Glimmer: no 'off' (reasoning strength low still reasons);
        # the assistant turn chooses a channel after '<|start|>assistant' - prefilling ' to=user<|message|>' opens the answer
        # channel directly, as the empty think block does for Qwen and Kimi 
        return {"_answer_prefix": " to=user<|message|>", "chat_template_kwargs": {"reasoning_strength": "low"}}
    if engine_name.startswith("glm"):                   # GLM-5.x: no toggle; empty-think prefill (see chat)
        return {"_prefill_empty_think": True}
    if engine_name.startswith("gpt"):                   # hosted GPT patient: lowest reasoning effort ("none"; dropped if rejected)
        return {"reasoning_effort": "none"}
    if engine_name.startswith("kimi"):                  # Kimi K2.x template: `thinking` variable (false -> emits <think></think>)
        return {"chat_template_kwargs": {"thinking": False}}
    return {}
