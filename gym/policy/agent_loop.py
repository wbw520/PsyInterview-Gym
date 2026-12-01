"""Interview episodes for verl's agent-loop rollout: multi-turn GRPO of the interviewer policy.

One sample of the RL dataset = one simulated patient with a question budget. The loop plays the same episode as
gym/interviewer/policy.py, token by token, inside verl's rollout:

    prompt = system prompt + "[interview start] You may ask at most N questions." (dataset `prompt`, plain ChatML)
    response = policy turn (mask 1) | patient turn (mask 0) | policy turn (mask 1) |... | stop + ratings (mask 1)

so the loss falls on the interviewer's tokens only and the patient's tokens are context. The environment is the frozen
one: the patient is served by its own family's simulator (gym.sim.client.chat, thinking off, temperature 0.7, the patient's
system prompt and reminder from the population), the turn rules are checked on every question, and the reward is a rule
(gym/policy/reward.py) on the policy's final ratings against the planted vector - no model judges anything.

Episode ends
- policy: the policy wrote <stop/> and 17 valid ratings -> reward = rule reward
- forced: the budget is used up and the policy asks again; that question is dropped, the assistant turn is prefilled up
           to `<ratings>` (mask 0) and the policy completes its ratings (mask 1) -> reward = rule reward
- failed: a turn that does not parse or breaks the turn rules, or unparseable forced ratings -> reward = FAIL_REWARD
- env: the simulator failed or the token budget of the trajectory ran out; the trajectory is masked out (no gradient)
           and gets reward 0

Configuration (environment variables, read in every rollout worker):
  GYM_PATIENT_ENDPOINTS JSON {family: [endpoint,...]} replicas of each simulator family (service names)
  GYM_PATIENT_ENDPOINTS_FILE the same mapping in a JSON file, re-read whenever it changes (takes precedence)
  GYM_TURN_COST cost per question (default 0.01)
  GYM_REWARD mse (default; run grpo_s1) or kappa (kappa-aligned accuracy term, gym/policy/reward.py)
  GYM_GROUP_SEED 1 = the rollouts of one patient share the patient's random seed (variance reduction; default 0)
  GYM_PATIENT_THREADS size of the thread pool for the blocking simulator calls (default 512)
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import random
import time
from typing import Any
from uuid import uuid4

import numpy as np
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from ..population.framework import patient_view, answered, PATIENT_TRIES
from ..sim.client import chat, no_think
from .format import NAMES, Belief, parse_turn
from .reward import episode_reward

FAIL_REWARD = -1.0
TURN_MAX_TOKENS = 400
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get("GYM_PATIENT_THREADS", "512")))
_EPS: dict[str, list[str]] = json.loads(os.environ.get("GYM_PATIENT_ENDPOINTS", "{}"))
_EPS_FILE = os.environ.get("GYM_PATIENT_ENDPOINTS_FILE")       # JSON file with the same mapping; re-read when it changes,
_EPS_STATE = {"mtime": 0.0, "eps": _EPS}                        # so replicas can be added or removed during a run


def _endpoints(family: str) -> list[str]:
    if _EPS_FILE:
        try:
            m = os.path.getmtime(_EPS_FILE)
            if m != _EPS_STATE["mtime"]:
                _EPS_STATE["eps"] = json.load(open(_EPS_FILE)); _EPS_STATE["mtime"] = m
        except (OSError, json.JSONDecodeError):
            pass
    return _EPS_STATE["eps"].get(family) or [family]
TURN_COST = float(os.environ.get("GYM_TURN_COST", "0.01"))
REWARD = os.environ.get("GYM_REWARD", "mse")          # mse (grpo_s1) | kappa (gym/policy/reward.py)
GROUP_SEED = os.environ.get("GYM_GROUP_SEED", "0") == "1"   # same patient seed for all rollouts of a patient 


def _patient_answer(ep: str, pmsgs: list[dict], question: str, reminder: str | None, seed: int, n: int) -> str | None:
    """Blocking simulator call (same resampling of empty answers as the scripted interviewers)."""
    pmsgs.append({"role": "user", "content": question}); ans = ""
    try:
        for j in range(PATIENT_TRIES):
            r = chat(ep, patient_view(pmsgs, reminder), max_tokens=320, temperature=0.7, seed=seed + 1000 * j + n, extra=no_think(ep))
            ans = (r["text"] or "").strip()
            if answered(ans):
                break
    except Exception:  # noqa: BLE001 - simulator unreachable after the client's own retries
        return None
    pmsgs.append({"role": "assistant", "content": ans})
    return ans or "(no answer)"


@register("interview_agent")
class InterviewAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length
        self.im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _enc(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    async def _gen(self, request_id: str, ids: list[int], sampling_params: dict[str, Any], metrics: dict):
        t0 = time.time()
        out = await self.server_manager.generate(request_id=request_id, prompt_ids=ids,
                                                 sampling_params={**sampling_params, "max_tokens": TURN_MAX_TOKENS})
        metrics["generate_sequences"] += time.time() - t0
        return out

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra = kwargs["extra_info"]
        truth = json.loads(extra["vector"]); budget = int(extra["budget"]); family = extra["family"]
        reminder = extra.get("reminder") or None
        patient_ep = random.choice(_endpoints(family))
        request_id = uuid4().hex; seed = random.getrandbits(30)
        if GROUP_SEED:        # common random numbers: every rollout of one patient gets the same patient seed, so that the
            # same question after the same history draws the same answer and the rollouts of a group differ only by what the
            # policy does (the group advantage then compares policies, not the simulator's dice)
            seed = (1000003 * int(extra.get("index", 0)) + 7919 * int(extra.get("pid", 0)) + 12345) % (1 << 30)
            patient_ep = _endpoints(family)[seed % len(_endpoints(family))]
        metrics = {"generate_sequences": 0.0, "tool_calls": 0.0}
        prompt_ids = list(await self.apply_chat_template(list(kwargs["raw_prompt"])))
        ids = list(prompt_ids); mask: list[int] = []; logps: list[float] = []; have_lp = False

        def add(tokens: list[int], m: int, lp=None):       # append tokens with their mask and rollout log-probs (0 for context)
            nonlocal ids, mask, logps, have_lp
            ids += tokens; mask += [m] * len(tokens)
            if lp is not None and len(lp) == len(tokens):
                logps += list(lp); have_lp = True
            else:
                logps += [0.0] * len(tokens)
        pmsgs = [{"role": "system", "content": extra["patient_system"]}]
        belief = Belief(); n = 0; nj = 0; ni = 0; stop = "failed"; ratings = None; extra_fields: dict[str, Any] = {}   # nj: joint questions

        while True:
            if self.response_length - len(mask) < 2 * TURN_MAX_TOKENS + 400:      # no room for another exchange and the stop
                stop = "env"; break
            out = await self._gen(request_id, ids, sampling_params, metrics)
            if not extra_fields:
                extra_fields.update(out.extra_fields)
            toks = list(out.token_ids)
            # in the thread pool: with GYM_TURN_JUDGE the turn rule may call the judge model (blocking HTTP); run in the event
            # loop it stalled every episode of the worker and the rollout engine timed out 
            p = await self.loop.run_in_executor(_POOL, parse_turn, self.tokenizer.decode(toks, skip_special_tokens=True))
            if not p["ok"] or not toks or toks[-1] != self.im_end:
                add(toks, 1, out.log_probs); stop = "failed"; break
            belief.update(p["belief"])
            if p["kind"] == "stop":
                add(toks, 1, out.log_probs); ratings = p["ratings"]; stop = "policy"; break
            if n >= budget:                                                        # budget used up: forced stop
                prefix = f"<belief>{json.dumps(p['belief'], separators=(', ', ': '))}</belief>\n<stop/>\n<ratings>"
                pre = self._enc(prefix)
                out2 = await self._gen(request_id, ids + pre, sampling_params, metrics)
                t2 = list(out2.token_ids)
                p2 = parse_turn(prefix + self.tokenizer.decode(t2, skip_special_tokens=True))
                add(pre, 0); add(t2, 1, out2.log_probs)
                if p2["ok"] and p2["kind"] == "stop":
                    ratings = p2["ratings"]; stop = "forced"
                break
            add(toks, 1, out.log_probs)
            nj += len(p.get("items") or []) > 1; ni += p.get("item") == "insight"
            t0 = time.time()
            answer = await self.loop.run_in_executor(_POOL, _patient_answer, patient_ep, pmsgs, p["say"], reminder, seed, n)
            metrics["tool_calls"] += time.time() - t0
            if answer is None:
                stop = "env"; break
            user = self._enc("\n<|im_start|>user\n" + answer + "<|im_end|>\n<|im_start|>assistant\n")
            add(user, 0); n += 1

        t = np.array([truth[k] for k in NAMES])
        info = {"turns": float(n), "joint": float(nj), "insight_q": float(ni), "budget": float(budget), "stop_policy": float(stop == "policy"), "stop_forced": float(stop == "forced"),
                "stop_failed": float(stop == "failed"), "stop_env": float(stop == "env"), "exact": 0.0, "acc": 0.0}
        if ratings is not None:
            y = np.array([ratings[k] for k in NAMES])
            score, acc = episode_reward(REWARD, t, y, n, TURN_COST)
            info["exact"] = float((t == y).mean()); info["acc"] = float(acc)
        elif stop == "failed":
            score = FAIL_REWARD
        else:                                    # environment failure: no learning signal from this trajectory
            score = 0.0; mask = [0] * len(mask)
        if not mask:                             # nothing generated at all (cannot happen in practice): keep shapes valid
            add([self.im_end], 0)
        response_ids = ids[len(prompt_ids):][: self.response_length]
        output = AgentLoopOutput(prompt_ids=prompt_ids, response_ids=response_ids, response_mask=mask[: self.response_length],
                                 response_logprobs=logps[: self.response_length] if have_lp else None,
                                 reward_score=float(score), num_turns=2 * n + 2, metrics=metrics, extra_fields=extra_fields)
        output.extra_fields["reward_extra_info"] = info
        return output
