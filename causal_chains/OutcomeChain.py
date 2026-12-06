"""Predict the probable next outcomes of an event with a reasoning model.

Where ``CausalChain`` extracts cause -> effect pairs that are already written in
a text, ``OutcomeChain`` starts from one event and asks a reasoning model what
is likely to happen next: Claude by default, or your own fine-tuned model served
behind a chat-completions API (``ServerBackend``). Each predicted outcome is expanded in
turn, which builds a tree of possible futures with a probability on every edge.
"""

import json
import re
from typing import Dict, List, Optional, Tuple

import pydot
from pydantic import BaseModel, Field, ValidationError

try:
    from IPython.display import Image, display
except ImportError:  # IPython is only needed for inline display in notebooks
    Image = display = None


SYSTEM_PROMPT = """You are a careful causal forecaster. Given an event and the \
chain of events that led to it, reason about the mechanisms involved (actors, \
incentives, constraints, base rates) and predict the distinct outcomes most \
likely to follow directly from it.

Rules:
- Each outcome is a single concrete event, written as one short sentence.
- Outcomes are direct consequences of the given event, not distant ones.
- Outcomes are distinct from each other and from events already in the chain.
- probability is your estimate (0 to 1) that the outcome happens as a result \
of the event. Outcomes are not mutually exclusive, so they need not sum to 1.
- reasoning is one sentence naming the causal mechanism."""


class Outcome(BaseModel):
    event: str = Field(description="The predicted next event, one short sentence.")
    probability: float = Field(description="Estimated probability, 0 to 1.")
    reasoning: str = Field(description="One sentence on the causal mechanism.")


class OutcomePrediction(BaseModel):
    outcomes: List[Outcome]


JSON_INSTRUCTIONS = """

Reply with only a JSON object, no other text, in exactly this form:
{"outcomes": [{"event": "...", "probability": 0.0, "reasoning": "..."}]}"""


class ClaudeBackend:
    """Predicts outcomes with Claude (adaptive thinking + structured output)."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", client=None):
        import anthropic  # only needed when this backend is used

        # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def predict(self, system: str, prompt: str) -> List[Outcome]:
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            # If the model declines for policy reasons, retry on the default fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
            output_format=OutcomePrediction,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            return []
        return response.parsed_output.outcomes


class ServerBackend:
    """Predicts outcomes with your own model behind a chat-completions server.

    Works with servers that expose ``POST {base_url}/chat/completions``:
    vLLM (``vllm serve``), Hugging Face TGI, Ollama, llama.cpp server, SGLang.

    Example, with the model served on a cluster and an SSH tunnel to it::

        backend = ServerBackend("http://localhost:8000/v1", model="/path/to/my-model")
        oc = OutcomeChain("Event...", backend=backend)
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        timeout: float = 600,
        retries: int = 2,
        structured: bool = True,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        # Ask the server to constrain output to the JSON schema. Turned off
        # automatically if the server rejects the option.
        self.structured = structured

    def _post(self, body: dict) -> str:
        import requests

        r = requests.post(self.url, json=body, headers=self.headers, timeout=self.timeout)
        if r.status_code == 400 and "response_format" in body:
            # Older servers don't know response_format: retry without it.
            self.structured = False
            body = {k: v for k, v in body.items() if k != "response_format"}
            r = requests.post(self.url, json=body, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""

    def predict(self, system: str, prompt: str) -> List[Outcome]:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system + JSON_INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.structured:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "outcomes", "schema": OutcomePrediction.model_json_schema()},
            }
        for _ in range(self.retries + 1):
            parsed = parse_outcomes(self._post(body))
            if parsed is not None:
                return parsed
        print("Warning: the model did not return valid JSON; skipping this event.")
        return []


def parse_outcomes(text: str) -> Optional[List[Outcome]]:
    """Pull the outcomes JSON out of a model reply.

    Reasoning models often write ``<think>...</think>`` or prose around the
    JSON, so the reasoning is dropped and the first valid JSON object is used.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.split("</think>")[-1]  # an opening tag the server already removed
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
            return OutcomePrediction.model_validate(obj).outcomes
        except (ValueError, ValidationError):
            continue
    return None


class OutcomeChain:
    """Build a tree of probable future outcomes starting from one event.

    Uses Claude by default. Pass ``backend=ServerBackend(...)`` to use your own
    fine-tuned model instead.

    Example::

        oc = OutcomeChain("The central bank raises interest rates by 1%")
        oc.predict(depth=3, breadth=3)
        oc.visualize(oc.most_probable_chain())
    """

    def __init__(
        self,
        event: str,
        context: str = "",
        backend=None,
        model: str = "claude-opus-5-5",
        effort: str = "high",
        client=None,
    ):
        self.backend = backend or ClaudeBackend(model=model, effort=effort, client=client)
        self.root = event
        self.context = context
        # Same shape as CausalChain.connections: event -> [(next_event, probability)]
        self.connections: Dict[str, List[Tuple[str, float]]] = {}
        self.reasoning: Dict[Tuple[str, str], str] = {}

    def next_outcomes(self, event: str, history: List[str], breadth: int = 3) -> List[Outcome]:
        """Ask the model for the ``breadth`` most probable outcomes of ``event``."""
        prompt = ""
        if self.context:
            prompt += f"<context>\n{self.context}\n</context>\n\n"
        if history:
            prompt += "<chain_so_far>\n" + "\n".join(
                f"{i + 1}. {e}" for i, e in enumerate(history)
            ) + "\n</chain_so_far>\n\n"
        prompt += f"<event>\n{event}\n</event>\n\nPredict the {breadth} most probable next outcomes."

        outcomes = self.backend.predict(SYSTEM_PROMPT, prompt)
        for o in outcomes:
            o.probability = min(max(o.probability, 0.0), 1.0)
        return sorted(outcomes, key=lambda o: o.probability, reverse=True)[:breadth]

    def predict(self, depth: int = 2, breadth: int = 3, min_probability: float = 0.2):
        """Expand the tree ``depth`` levels deep from the root event.

        Outcomes below ``min_probability`` are kept as leaves but not expanded,
        which keeps the number of model calls down.
        """
        self.connections = {}
        frontier = [(self.root, [])]
        for level in range(depth):
            print(f"Predicting level {level + 1}/{depth} ({len(frontier)} events)...")
            next_frontier = []
            for event, history in frontier:
                for o in self.next_outcomes(event, history, breadth):
                    if o.event == event or o.event in history:
                        continue  # an outcome that loops back to the chain adds nothing
                    self.connections.setdefault(event, []).append(
                        (o.event, round(o.probability, 3))
                    )
                    self.reasoning[(event, o.event)] = o.reasoning
                    if o.probability >= min_probability:
                        next_frontier.append((o.event, history + [event]))
            frontier = next_frontier
        self.biggest_chain = self.most_probable_chain()
        return self.connections

    def chain_probability(self, chain: List[str]) -> float:
        """Product of the edge probabilities along ``chain``."""
        p = 1.0
        for a, b in zip(chain, chain[1:]):
            p *= dict(self.connections.get(a, [])).get(b, 0.0)
        return p

    def all_chains(self, start: Optional[str] = None, _seen: Tuple[str, ...] = ()) -> List[List[str]]:
        """Every root-to-leaf path in the outcome graph (cycles are cut)."""
        start = start or self.root
        seen = _seen + (start,)
        nexts = [n for n, _ in self.connections.get(start, []) if n not in seen]
        if not nexts:
            return [[start]]
        return [[start] + rest for n in nexts for rest in self.all_chains(n, seen)]

    def most_probable_chain(self) -> List[str]:
        """The longest chain with the highest joint probability."""
        chains = self.all_chains()
        return max(chains, key=lambda c: (len(c), self.chain_probability(c)))

    def ranked_chains(self) -> List[Tuple[List[str], float]]:
        """All chains, most probable first."""
        chains = [(c, self.chain_probability(c)) for c in self.all_chains()]
        return sorted(chains, key=lambda x: x[1], reverse=True)

    def visualize(self, chain: Optional[List[str]] = None, path: str = "outcomes.png"):
        """Draw the whole tree; edges on ``chain`` (if given) are highlighted."""
        graph = pydot.Dot(graph_type="digraph", rankdir="LR")
        on_chain = set(zip(chain, chain[1:])) if chain else set()
        ids: Dict[str, str] = {}

        def node(text, color="yellow"):
            # Use short ids so event text with ':' or quotes can't break the DOT syntax.
            if text not in ids:
                ids[text] = f"n{len(ids)}"
                label = '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
                graph.add_node(pydot.Node(ids[text], label=label, style="filled", fillcolor=color))
            return ids[text]

        node(self.root, "lightblue")
        for event, outs in self.connections.items():
            for nxt, p in outs:
                bold = (event, nxt) in on_chain
                graph.add_edge(pydot.Edge(node(event), node(nxt), label=str(p),
                                          color="red" if bold else "black",
                                          penwidth=2.5 if bold else 1.0))
        graph.write_png(path)
        if display is not None:
            display(Image(graph.create_png()))
        return path
