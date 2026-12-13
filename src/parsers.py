"""
Parsing strategies for natural-language HEMS commands.

Three parsers with a common signature parse(utterance) -> dict:

  - StubParser            : deterministic keyword/regex parser
  - SimulatedLLMParser    : richer pattern-based parser used as a
                            stand-in for an actual LLM (works offline
                            on Streamlit Cloud without API keys)
  - DirectParser          : maps utterance straight to theta, bypassing
                            structured intent and fuzzy mapping
                            (baseline for the ablation requested by
                            the reviewer)

If an OpenAI or Anthropic API key is configured in Streamlit secrets,
LLMParser uses the real API; otherwise it transparently falls back to
SimulatedLLMParser.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional, List


@dataclass
class Intent:
    guest_flag: int = 0
    window_start: Optional[int] = None
    window_end: Optional[int] = None
    comfort_label: str = "neutral"
    comfort_priority: float = 0.5
    comfort_intensity: float = 1.0
    cost_label: str = "medium"
    budget: Optional[float] = None
    dr_label: str = "medium"
    dr_priority: float = 0.5
    medical_context: int = 0
    clarification_needed: int = 0
    parser_name: str = "stub"
    fallback: bool = False
    schema_violations: List[str] = field(default_factory=list)

    # ---- schema validation -------------------------------------------
    _LABELS = {
        "comfort_label": {"cool", "neutral", "warm", "hot"},
        "cost_label":    {"low", "medium", "high"},
        "dr_label":      {"low", "medium", "high"},
    }
    _UNIT = ("comfort_priority", "comfort_intensity", "dr_priority")
    _BINARY = ("guest_flag", "medical_context", "clarification_needed")

    def __post_init__(self):
        """Coerce out-of-schema values to defaults and record every
        violation, so the paper's 'schema-validated' claim is actually
        enforced rather than merely asserted. Invalid values are never
        silently propagated into the optimizer."""
        if self.schema_violations is None:
            self.schema_violations = []

        for f_ in self._BINARY:
            v = getattr(self, f_)
            try:
                iv = int(v)
            except (TypeError, ValueError):
                iv = 0
                self.schema_violations.append(f"{f_}: not an integer ({v!r})")
            if iv not in (0, 1):
                self.schema_violations.append(f"{f_}: {v!r} not in {{0,1}}")
                iv = 1 if iv > 1 else 0
            setattr(self, f_, iv)

        for f_ in self._UNIT:
            v = getattr(self, f_)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = 0.5
                self.schema_violations.append(f"{f_}: not a number ({v!r})")
            if not (0.0 <= fv <= 1.0):
                self.schema_violations.append(f"{f_}: {v!r} outside [0,1]")
                fv = min(1.0, max(0.0, fv))
            setattr(self, f_, fv)

        for f_, allowed in self._LABELS.items():
            v = getattr(self, f_)
            if v not in allowed:
                self.schema_violations.append(
                    f"{f_}: {v!r} not in {sorted(allowed)}")
                setattr(self, f_, "neutral" if f_ == "comfort_label" else "medium")

        for f_ in ("window_start", "window_end"):
            v = getattr(self, f_)
            if v is None:
                continue
            try:
                iv = int(v)
            except (TypeError, ValueError):
                self.schema_violations.append(f"{f_}: not an integer ({v!r})")
                setattr(self, f_, None); continue
            if not (0 <= iv <= 23):
                self.schema_violations.append(f"{f_}: {v!r} outside [0,23]")
                setattr(self, f_, None)
            else:
                setattr(self, f_, iv)

        if (self.window_start is not None and self.window_end is not None
                and self.window_end < self.window_start):
            self.schema_violations.append(
                f"window_end {self.window_end} < window_start {self.window_start}")
            self.window_start, self.window_end = None, None

        if self.budget is not None:
            try:
                bv = float(self.budget)
                if bv < 0:
                    self.schema_violations.append("budget: negative")
                    bv = None
            except (TypeError, ValueError):
                self.schema_violations.append(f"budget: not a number ({self.budget!r})")
                bv = None
            self.budget = bv

    @property
    def schema_valid(self) -> bool:
        return not self.schema_violations

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------
# Stub parser - deterministic keyword matching
# ---------------------------------------------------------------------
GUEST_LEX   = {"guest", "guests", "company", "friends", "family", "party",
               "visitor", "visitors"}
WARM_LEX    = {"warm", "warmer", "cosy", "cozy", "heat", "heated", "hot"}
COOL_LEX    = {"cool", "cooler", "chilly", "cold", "ac"}
CHEAP_LEX   = {"cheap", "cheaper", "bill", "save", "money", "expensive",
               "afford"}
DR_LEX      = {"peak", "demand response", "dr event", "grid", "help during",
               "off-peak"}
MEDICAL_LEX = {"elderly", "grandma", "grandpa", "baby", "infant", "newborn",
               "sick", "ill", "asthma"}

INSISTENT = {"must", "essential", "critical", "absolutely", "no matter",
             "definitely"}
HEDGED    = {"try", "if possible", "kind of", "ish", "a bit", "slightly",
             "maybe"}


class StubParser:
    name = "stub"

    def parse(self, utterance: str) -> Intent:
        u = utterance.lower()
        words = set(re.findall(r"[a-z]+", u))

        intent = Intent(parser_name=self.name)

        if words & GUEST_LEX:
            intent.guest_flag = 1
        if words & WARM_LEX:
            intent.comfort_label = "warm"
            intent.comfort_priority = 0.7
        if words & COOL_LEX:
            intent.comfort_label = "cool"
            intent.comfort_priority = 0.5
        if words & CHEAP_LEX:
            intent.cost_label = "high"
        if any(p in u for p in DR_LEX):
            intent.dr_label = "high"
        if words & MEDICAL_LEX:
            intent.medical_context = 1
            intent.comfort_priority = max(intent.comfort_priority, 0.9)

        if any(w in u for w in INSISTENT):
            intent.comfort_intensity = 1.0
        elif any(w in u for w in HEDGED):
            intent.comfort_intensity = 0.4

        # Time window: "from 7 to 11", "after 7", "tonight"
        m = re.search(r"from\s+(\d{1,2})\s+to\s+(\d{1,2})", u)
        if m:
            intent.window_start = int(m.group(1))
            intent.window_end   = int(m.group(2))
        elif re.search(r"after\s+(\d{1,2})", u):
            mm = re.search(r"after\s+(\d{1,2})", u)
            intent.window_start = int(mm.group(1))
            intent.window_end   = 23

        # Clarification: vague time references or contradictions
        vague = any(t in u for t in ["tonight", "later", "soon", "evening",
                                     "around", "before bed"])
        conflict = (("max comfort" in u or "warm" in u) and
                    ("cheapest" in u or "lowest cost" in u))
        if (vague and intent.window_start is None) or conflict:
            intent.clarification_needed = 1
        return intent


# ---------------------------------------------------------------------
# Simulated LLM parser - the richer fallback used when no API key exists
# ---------------------------------------------------------------------
PARAPHRASTIC = {
    "warm": [r"crank\s+(?:the\s+)?heat", r"toast(y|i)", r"snug", r"don'?t\s+let.*freeze"],
    "cool": [r"cool\s+(?:it|down)", r"bring.*temperature.*down", r"air\s+con"],
    "save": [r"watch.*(?:the\s+)?bill", r"don'?t\s+spend", r"save.*money",
             r"keep.*low", r"on\s+a\s+budget", r"penny"],
    "dr":   [r"avoid.*peak", r"during.*expensive.*hours", r"off-?peak",
             r"help.*grid"],
}


class SimulatedLLMParser:
    """
    Drop-in stand-in for an LLM parser. Recognises paraphrastic and
    implicit phrasings that the stub parser misses. Always returns a
    schema-valid Intent so no fallback is triggered.
    """
    name = "llm-sim"

    def parse(self, utterance: str) -> Intent:
        u = utterance.lower()
        base = StubParser().parse(u)
        base.parser_name = self.name

        # Paraphrastic recovery
        for pat in PARAPHRASTIC["warm"]:
            if re.search(pat, u):
                base.comfort_label = "warm"
                base.comfort_priority = max(base.comfort_priority, 0.7)
        for pat in PARAPHRASTIC["cool"]:
            if re.search(pat, u):
                base.comfort_label = "cool"
        for pat in PARAPHRASTIC["save"]:
            if re.search(pat, u):
                base.cost_label = "high"
        for pat in PARAPHRASTIC["dr"]:
            if re.search(pat, u):
                base.dr_label = "high"

        # Implicit guest signals
        if any(p in u for p in ["dinner party", "people over", "mother-in-law",
                                "in-laws"]):
            base.guest_flag = 1

        # Italian / code-switched cues (Milan context)
        if any(t in u for t in ["bolletta", "caldo", "freddo", "ospiti",
                                "risparmiare"]):
            if "ospiti" in u:
                base.guest_flag = 1
            if "caldo" in u:
                base.comfort_label = "warm"
            if "freddo" in u or "fresco" in u:
                base.comfort_label = "cool"
            if "bolletta" in u or "risparmiare" in u:
                base.cost_label = "high"

        # Time window resolution
        if base.window_start is None:
            if "evening" in u or "dinner" in u or "tonight" in u:
                base.window_start, base.window_end = 19, 23
                base.clarification_needed = 0
            elif "morning" in u:
                base.window_start, base.window_end = 7, 11
            elif "after work" in u:
                base.window_start, base.window_end = 18, 22

        return base


# ---------------------------------------------------------------------
# Optional real LLM parser
# ---------------------------------------------------------------------
class LLMParser:
    """
    Schema-validated LLM parser. Tries to use OpenAI or Anthropic API
    if credentials exist; otherwise falls back to SimulatedLLMParser.
    """
    name = "llm"

    def __init__(self):
        self.simulated = SimulatedLLMParser()
        self._client      = None
        self._backend     = None
        self._model       = None
        self._base_url    = None
        self._last_error  = None
        self._is_reasoning = False
        try:
            import streamlit as st
            secrets = st.secrets
            if "OPENAI_API_KEY" in secrets:
                import openai
                self._base_url = secrets.get("OPENAI_BASE_URL", None)
                self._model    = secrets.get("LLM_MODEL", "gpt-4o-mini")
                # Reasoning models (o1/o3/o4 family, gpt-5 family) reject
                # `max_tokens` and need `max_completion_tokens`; they also
                # reject `temperature` overrides.
                self._is_reasoning = any(
                    self._model.lower().startswith(p)
                    for p in ("o1", "o3", "o4", "gpt-5")
                )
                kwargs = {
                    "api_key":     secrets["OPENAI_API_KEY"],
                    "timeout":     30.0,   # seconds per call, prevents 46x hangs
                    "max_retries": 1,
                }
                if self._base_url:
                    kwargs["base_url"] = self._base_url
                self._client  = openai.OpenAI(**kwargs)
                self._backend = "openai"
            elif "ANTHROPIC_API_KEY" in secrets:
                import anthropic
                self._client  = anthropic.Anthropic(
                    api_key=secrets["ANTHROPIC_API_KEY"],
                    timeout=30.0)
                self._model   = secrets.get("LLM_MODEL",
                                            "claude-haiku-4-5-20251001")
                self._backend = "anthropic"
        except Exception as e:
            self._client     = None
            self._last_error = f"init: {type(e).__name__}: {e}"

    def status(self) -> dict:
        """Return a dict describing which backend (if any) is active."""
        return {
            "client_ready": self._client is not None,
            "backend":      self._backend,
            "model":        self._model,
            "base_url":     self._base_url,
            "last_error":   self._last_error,
        }

    def parse(self, utterance: str) -> Intent:
        if self._client is None:
            out = self.simulated.parse(utterance)
            out.parser_name = self.name + "-sim-fallback"
            return out

        prompt = self._build_prompt(utterance)
        try:
            if self._backend == "openai":
                if self._is_reasoning:
                    # Reasoning models burn tokens on internal CoT before
                    # any output. The 5000 budget covers reasoning + a
                    # ~150-token JSON. No temperature: they reject it.
                    resp = self._client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "user", "content": prompt}],
                        max_completion_tokens=5000,
                    )
                else:
                    resp = self._client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=400,
                        temperature=0.0,
                    )
                text = resp.choices[0].message.content or ""

                if not text.strip():
                    try:
                        snippet = resp.model_dump_json()[:400]
                    except Exception:
                        snippet = str(resp)[:400]
                    raise ValueError(
                        f"empty content; finish_reason="
                        f"{getattr(resp.choices[0], 'finish_reason', '?')}; "
                        f"raw={snippet}"
                    )
            else:
                resp = self._client.messages.create(
                    model=self._model,
                    max_tokens=1500,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = resp.content[0].text

            # Strip markdown ```json ... ``` fences if present
            text = text.strip()
            if text.startswith("```"):
                text = text.strip("`")
                if text.lower().startswith("json"):
                    text = text[4:]
                text = text.strip()

            import json
            data = json.loads(text)
            # LLM responses often contain null for "unknown" fields
            # (the prompt explicitly invites this). Drop them so the
            # dataclass defaults (0, "", None, ...) take over and
            # downstream int() casts never see None.
            clean = {k: v for k, v in data.items()
                     if k in Intent.__annotations__ and v is not None}
            intent = Intent(parser_name=self.name, **clean)
            # Safety fail-safe (revision 2): the medical flag can be raised by
            # the deterministic lexicon but never cleared by the language
            # model. If the rule-based parser detects a medical context, the
            # flag stays on, which forces alpha = 0 downstream.
            rules = self.simulated.parse(utterance)
            if int(getattr(rules, "medical_context", 0)) == 1:
                intent.medical_context = 1
                intent.comfort_priority = max(
                    float(getattr(intent, "comfort_priority", 0.0) or 0.0),
                    float(getattr(rules, "comfort_priority", 0.9)))
            return intent
        except Exception as e:
            self._last_error = f"call: {type(e).__name__}: {e}"
            out = self.simulated.parse(utterance)
            out.parser_name = self.name
            out.fallback = True
            return out

    def _build_prompt(self, utterance: str) -> str:
        return f"""You are a strict JSON intent parser for a home energy
management system. Reply with exactly one JSON object and nothing else
(no prose, no markdown, no code fences, no commentary before or after).

Schema fields (all optional, use null for unknown):
  guest_flag (0|1), window_start (int 0-23 or null),
  window_end (int 0-23 or null),
  comfort_label ("cool"|"neutral"|"warm"|"hot"),
  comfort_priority (0..1), comfort_intensity (0..1; 1=insistent, 0.3=hedged),
  cost_label ("low"|"medium"|"high"), budget (number or null),
  dr_label ("low"|"medium"|"high"), dr_priority (0..1),
  medical_context (0|1), clarification_needed (0|1).

Utterance: "{utterance}"
JSON:"""


# ---------------------------------------------------------------------
# Direct parser: utterance -> theta (no structured intent, no fuzzy)
# ---------------------------------------------------------------------
class DirectParser:
    """
    Baseline: skips structured intent + fuzzy mapping. Maps utterance
    straight to a theta dict. Used to ablate the modular pipeline.
    """
    name = "direct"

    def parse_to_theta(self, utterance: str) -> Dict[str, Any]:
        u = utterance.lower()
        T_tar = 21.5 if any(w in u for w in WARM_LEX) else \
                19.0 if any(w in u for w in COOL_LEX) else 20.5
        cost_w = 4.0 if any(w in u for w in CHEAP_LEX) else 1.5
        dr_w   = 4.0 if any(p in u for p in DR_LEX) else 1.5
        guest  = 1 if any(g in u for g in GUEST_LEX) else 0

        return {
            "T_target": T_tar,
            "T_min":    T_tar - (1.0 if guest else 2.0),
            "lambda_comf": 8.0 if guest else 3.0,
            "lambda_min":  20.0 if guest else 12.0,
            "lambda_cost": cost_w,
            "lambda_dr":   dr_w,
            "lambda_sw":   0.3,
            "guest_hard":  guest == 1,
            "_parser":     "direct",
        }


PARSERS = {
    "stub":   StubParser(),
    "llm":    LLMParser(),
    "direct": DirectParser(),
}
