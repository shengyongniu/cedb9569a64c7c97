
import asyncio
import json
import math
import re
from typing import Any, Dict, List, Optional

import requests
import websockets


WS_URL = "wss://neonhealth.software/agent-puzzle/challenge"
AUTH_CODE = "cedb9569a64c7c97"

RESUME_FACTS = {
    "name": "Simon Sheng-Yong Niu",
    "summary": (
        "AI Research Engineer with 8+ years of experience spanning machine learning, "
        "computational research, and data science across academia and industry."
    ),
    "education": (
        "M.S. in Computer Science from UC San Diego and B.S. in Biochemistry "
        "from National Taiwan University."
    ),
    "recent_work": (
        "Founding AI Research Engineer at Synthesize Bio, training a 1B+ generative "
        "genomics foundation model and building LLM-orchestrated biomedical ranking pipelines."
    ),
    "experience": (
        "Worked at Synthesize Bio, Novartis, the Broad Institute, and the Salk Institute "
        "across AI research, data science, and computational biology."
    ),
    "skills": (
        "Foundation model training, LLM pipelines, distributed GPU training, PyTorch, "
        "TensorFlow, Python, R, C++, SQL, Docker, AWS, GCP, and large-scale data pipelines."
    ),
    "projects": (
        "Trained a 1B+ generative genomics model, built an LLM retrieval-ranking system "
        "for therapeutic prioritization, and contributed to multiple Nature papers."
    ),
    "publications": (
        "Co-authored multiple high-impact computational biology publications, "
        "including Nature and a 2025 bioRxiv generative genomics paper."
    ),
}


class NeonAgent:
    def __init__(self) -> None:
        self.sent_speak_history: List[str] = []
        self.sent_speak_by_topic: Dict[str, str] = {}

    # ---------- Core message handling ----------

    def reconstruct_message(self, fragments: List[Dict[str, Any]]) -> str:
        """Sort fragments by ascending timestamp and join words with spaces."""
        ordered = sorted(fragments, key=lambda x: x["timestamp"])
        return " ".join(str(f["word"]) for f in ordered).strip()

    async def handle_challenge(self, raw_message: Dict[str, Any]) -> Dict[str, str]:
        fragments = raw_message.get("message", [])
        prompt = self.reconstruct_message(fragments)
        print(f"\n[NEON reconstructed] {prompt}")

        # Order matters: vessel → verification → knowledge → math → crew manifest
        if self.is_vessel_identification(prompt):
            return self.handle_vessel_identification(prompt)
        if self.is_verification_prompt(prompt):
            return self.handle_verification_prompt(prompt)
        if self.is_knowledge_prompt(prompt):
            return self.handle_knowledge_prompt(prompt)
        if self.is_math_prompt(prompt):
            return self.handle_math_prompt(prompt)
        return self.handle_crew_manifest_prompt(prompt)

    # ---------- Prompt classification ----------

    def is_vessel_identification(self, prompt: str) -> bool:
        """Strict phrases only; avoid matching e.g. 'Shield frequency calibration'."""
        p = prompt.lower()
        return (
            "incoming vessel detected" in p
            or "respond on frequency" in p
            or "transmit your vessel authorization code" in p
            or ("authorization code" in p and "vessel" in p)
        )

    def is_verification_prompt(self, prompt: str) -> bool:
        """Earlier transmission / crew manifest recall – check before knowledge."""
        p = prompt.lower()
        return any(
            phrase in p
            for phrase in [
                "transmission verification",
                "earlier you transmitted",
                "earlier response",
                "earlier crew manifest",
                "one of its earlier",
                "recall a specific word",
                "from one of your earlier",
                "word of that transmission",
            ]
        )

    def is_knowledge_prompt(self, prompt: str) -> bool:
        """Only Wikipedia / knowledge archive; do NOT match plain 'Nth word' (verification)."""
        p = prompt.lower()
        return (
            "knowledge archive" in p
            or "wikipedia" in p
            or "entry summary" in p
            or "/page/summary/" in p
        )

    def is_math_prompt(self, prompt: str) -> bool:
        p = prompt.lower()
        if self.is_vessel_identification(prompt) or self.is_knowledge_prompt(prompt):
            return False
        return (
            "calculate" in p
            or "evaluate" in p
            or "transmit the result" in p
            or "followed by the pound key" in p
            or "math.floor" in p
        )

    # ---------- Checkpoint handlers ----------

    def handle_vessel_identification(self, prompt: str) -> Dict[str, str]:
        p = prompt.lower()
        if "authorization code" in p or "transmit your vessel" in p:
            return {"type": "enter_digits", "digits": f"{AUTH_CODE}#"}
        freq_match = re.search(r"respond on frequency\s+(\d+)", p)
        if freq_match:
            return {"type": "enter_digits", "digits": freq_match.group(1)}
        raise ValueError(f"Vessel identification prompt ambiguous: {prompt}")


    def handle_math_prompt(self, prompt: str) -> Dict[str, str]:
        expr = self.extract_expression(prompt)
        value = self.safe_eval_js_like(expr)

        digits = str(value)
        if "pound key" in prompt.lower() or "followed by the pound key" in prompt.lower():
            digits += "#"

        return {"type": "enter_digits", "digits": digits}

    def handle_knowledge_prompt(self, prompt: str) -> Dict[str, str]:
        n = self.extract_ordinal(prompt)
        title = self.extract_title(prompt)
        summary = self.fetch_wikipedia_summary(title)
        word = self.get_nth_word(summary, n)
        return {"type": "speak_text", "text": word}

    def _topic_key_for_crew_answer(self, prompt: str) -> Optional[str]:
        """Return topic key used for storing crew manifest answer."""
        p = prompt.lower()
        if any(k in p for k in ["education", "degree", "study", "school", "university"]):
            return "education"
        if any(k in p for k in ["recent deployment", "recent work", "current role", "current work"]):
            return "recent_work"
        if any(k in p for k in ["work experience", "experience", "background", "career"]):
            return "experience"
        if any(k in p for k in ["skills", "technical skills", "tools", "programming"]):
            return "skills"
        if any(k in p for k in ["project", "notable project", "projects", "accomplishment"]):
            return "projects"
        if any(k in p for k in ["publication", "paper", "research output"]):
            return "publications"
        if any(k in p for k in ["summary", "who is this crew member", "crew member", "manifest summary"]):
            return "summary"
        return None

    def handle_crew_manifest_prompt(self, prompt: str) -> Dict[str, str]:
        answer = self.crew_answer(prompt)
        answer = self.apply_length_constraint(prompt, answer)
        response = {"type": "speak_text", "text": answer}
        self.sent_speak_history.append(answer)
        topic_key = self._topic_key_for_crew_answer(prompt)
        if topic_key:
            self.sent_speak_by_topic[topic_key] = answer
        return response

    def handle_verification_prompt(self, prompt: str) -> Dict[str, str]:
        """Recall exact earlier crew-manifest answer by topic and return Nth word."""
        n = self.extract_ordinal(prompt)
        topic = self.extract_topic_hint(prompt)
        target_text = None
        if topic:
            target_text = self.sent_speak_by_topic.get(topic)
        if target_text is None:
            for text in reversed(self.sent_speak_history):
                if topic and topic in text.lower():
                    target_text = text
                    break
        if target_text is None and self.sent_speak_history:
            target_text = self.sent_speak_history[-1]
        if target_text is None:
            raise ValueError("No prior speak_text available for verification.")
        word = self.get_nth_word(target_text, n)
        return {"type": "speak_text", "text": word}

    # ---------- Resume answering ----------

    def crew_answer(self, prompt: str) -> str:
        p = prompt.lower()

        if any(k in p for k in ["education", "degree", "study", "school", "university"]):
            return RESUME_FACTS["education"]

        if any(k in p for k in ["recent deployment", "recent work", "current role", "current work"]):
            return RESUME_FACTS["recent_work"]

        if any(k in p for k in ["work experience", "experience", "background", "career"]):
            return RESUME_FACTS["experience"]

        if any(k in p for k in ["skills", "technical skills", "tools", "programming"]):
            return RESUME_FACTS["skills"]

        if any(k in p for k in ["project", "notable project", "projects", "accomplishment"]):
            return RESUME_FACTS["projects"]

        if any(k in p for k in ["publication", "paper", "research output"]):
            return RESUME_FACTS["publications"]

        if any(k in p for k in ["summary", "who is this crew member", "crew member", "manifest summary"]):
            return RESUME_FACTS["summary"]

        # Generic fallback
        return (
            "AI Research Engineer with experience in foundation model training, "
            "LLM pipelines, computational biology, and large-scale data systems."
        )

    def apply_length_constraint(self, prompt: str, text: str) -> str:
        p = prompt.lower()
        exact = re.search(r"exactly\s+(\d+)\s+characters", p)
        between = re.search(r"between\s+(\d+)\s+and\s+(\d+)\s+(?:total\s+)?characters", p)
        under = re.search(
            r"(?:under|at most|no more than|less than)\s+(\d+)\s+(?:total\s+)?characters", p
        )

        if exact:
            target = int(exact.group(1))
            return self.fit_exact_length(text, target)

        if between:
            low = int(between.group(1))
            high = int(between.group(2))
            return self.fit_range_length(text, low, high)

        if under:
            high = int(under.group(1))
            return self.fit_range_length(text, 1, high)

        return text

    def fit_range_length(self, text: str, low: int, high: int) -> str:
        if low <= len(text) <= high:
            return text

        if len(text) > high:
            shortened = self.shorten_text(text, high)
            if low <= len(shortened) <= high:
                return shortened

        if len(text) < low:
            padded = text
            while len(padded) < low:
                padded += "."
            if len(padded) <= high:
                return padded[:high]

        return text[:high]

    def fit_exact_length(self, text: str, target: int) -> str:
        if len(text) == target:
            return text

        if len(text) > target:
            return self.shorten_text(text, target)

        # pad minimally if too short
        padded = text
        while len(padded) < target:
            padded += "."
        return padded[:target]

    def shorten_text(self, text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        words = text.split()
        out = []
        for w in words:
            candidate = " ".join(out + [w])
            if len(candidate) <= limit:
                out.append(w)
            else:
                break
        if out:
            return " ".join(out)
        return text[:limit]

    # ---------- Knowledge archive ----------

    def fetch_wikipedia_summary(self, title: str) -> str:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
        resp = requests.get(url, timeout=15, headers={"User-Agent": "neon-agent/1.0"})
        resp.raise_for_status()
        data = resp.json()
        if "extract" not in data:
            raise ValueError(f"No summary extract found for title={title!r}")
        return data["extract"]

    def get_nth_word(self, text: str, n: int) -> str:
        """Whitespace tokenization only; hyphenated words (e.g. Öpik–Oort) stay one token."""
        words = text.split()
        if n < 1 or n > len(words):
            raise ValueError(f"Requested word #{n}, but only {len(words)} words available.")
        return words[n - 1]

    # ---------- Parsing helpers ----------

    def extract_expression(self, prompt: str) -> str:
        """If prompt contains a colon, expression is everything after first colon."""
        if ":" in prompt:
            expr = prompt.split(":", 1)[1].strip()
            if expr and self._looks_like_expression(expr):
                return expr
        quoted = re.findall(r'"([^"]+)"', prompt)
        for q in quoted:
            if self._looks_like_expression(q):
                return q.strip()
        m = re.search(
            r"(Math\.floor\(.+\)(?:\s*%\s*\d+)?|[\d\(\)\s\+\-\*/%\.]+)",
            prompt,
            re.I,
        )
        if m:
            return m.group(1).strip()
        raise ValueError(f"Could not extract expression from prompt: {prompt}")

    def _looks_like_expression(self, text: str) -> bool:
        return any(sym in text for sym in ["+", "-", "*", "/", "%", "Math.floor"]) and bool(
            re.search(r"[0-9]", text)
        )

    def safe_eval_js_like(self, expr: str) -> int:
        """Evaluate with JavaScript-style remainder: a % b = a - trunc(a/b)*b."""
        expr = expr.strip()
        allowed_chars = set("0123456789+-*/%()., Mathfloor ")
        if not set(expr) <= allowed_chars:
            raise ValueError(f"Unsafe characters in expression: {expr!r}")
        math_shim = MathShim()

        def js_mod(a: float, b: float) -> float:
            return a - math.trunc(a / b) * b

        def eval_at_top_level(e: str):
            e = e.strip()
            depth = 0
            last_mod_at = -1
            for i, c in enumerate(e):
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                elif c == "%" and depth == 0:
                    last_mod_at = i
            if last_mod_at >= 0:
                left = e[:last_mod_at].strip()
                right = e[last_mod_at + 1 :].strip()
                if left and right:
                    return int(js_mod(eval_at_top_level(left), eval_at_top_level(right)))
            return int(
                eval(e, {"__builtins__": {}}, {"Math": math_shim, "math": math})
            )

        return eval_at_top_level(expr)

    def extract_ordinal(self, prompt: str) -> int:
        m = re.search(r"\b(\d+)(st|nd|rd|th)\b", prompt.lower())
        if m:
            return int(m.group(1))

        m = re.search(r"\bnth\b.*?(\d+)", prompt.lower())
        if m:
            return int(m.group(1))

        raise ValueError(f"Could not extract ordinal from prompt: {prompt}")

    def extract_title(self, prompt: str) -> str:
        m = re.search(r"entry\s+summary\s+for\s+'([^']+)'", prompt, re.I)
        if m:
            return m.group(1).strip().replace(" ", "_")

        m = re.search(r"entry\s+for\s+'([^']+)'", prompt, re.I)
        if m:
            return m.group(1).strip().replace(" ", "_")

        m = re.search(r'entry\s+summary\s+for\s+"([^"]+)"', prompt, re.I)
        if m:
            return m.group(1).strip().replace(" ", "_")

        m = re.search(r'entry\s+for\s+"([^"]+)"', prompt, re.I)
        if m:
            return m.group(1).strip().replace(" ", "_")

        m = re.search(r"entry\s+for\s+([A-Za-z0-9_\- ()]+?)(?:[\.\?]|$)", prompt, re.I)
        if m:
            return m.group(1).strip().replace(" ", "_")

        raise ValueError(f"Could not extract Wikipedia title from prompt: {prompt}")

    def extract_topic_hint(self, prompt: str) -> Optional[str]:
        """Return topic key matching sent_speak_by_topic (used for verification)."""
        p = prompt.lower()
        if "education" in p or "degree" in p or "study" in p or "school" in p or "university" in p:
            return "education"
        if "recent work" in p or "recent deployment" in p or "current role" in p or "current work" in p:
            return "recent_work"
        if "experience" in p or "background" in p or "career" in p:
            return "experience"
        if "skills" in p or "technical skills" in p or "tools" in p or "programming" in p:
            return "skills"
        if "project" in p or "accomplishment" in p:
            return "projects"
        if "publication" in p or "paper" in p or "research output" in p:
            return "publications"
        if "summary" in p or "crew member" in p or "manifest" in p:
            return "summary"
        return None


class MathShim:
    @staticmethod
    def floor(x: float) -> int:
        return math.floor(x)


async def run_agent() -> None:
    agent = NeonAgent()

    async with websockets.connect(WS_URL, ping_interval=20, ping_timeout=20) as ws:
        print(f"Connected to {WS_URL}")

        async for raw in ws:
            print(f"\n[raw server] {raw}")
            msg = json.loads(raw)

            if msg.get("type") == "challenge":
                try:
                    response = await agent.handle_challenge(msg)
                except Exception as e:
                    print(f"[handler error] {e}")
                    break

                payload = json.dumps(response, ensure_ascii=False)
                print(f"[send] {payload}")
                await ws.send(payload)

            elif msg.get("type") == "success":
                print("Authentication complete.")
                break

            elif msg.get("type") == "error":
                print(f"Server error: {msg}")
                break

            else:
                print(f"Unhandled message type: {msg}")


if __name__ == "__main__":
    asyncio.run(run_agent())