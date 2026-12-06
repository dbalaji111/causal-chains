"""Predict the probable next outcomes of an event with a reasoning model.

Where ``CausalChain`` extracts cause -> effect pairs that are already written in
a text, ``OutcomeChain`` starts from one event and asks Claude (with adaptive
thinking) what is likely to happen next. Each predicted outcome is expanded in
turn, which builds a tree of possible futures with a probability on every edge.
"""

from typing import Dict, List, Optional, Tuple

import anthropic
import pydot
from pydantic import BaseModel, Field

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


class OutcomeChain:
    """Build a tree of probable future outcomes starting from one event.

    Example::

        oc = OutcomeChain("The central bank raises interest rates by 1%")
        oc.predict(depth=3, breadth=3)
        oc.visualize(oc.most_probable_chain())
    """

    def __init__(
        self,
        event: str,
        context: str = "",
        model: str = "claude-opus-5-5",
        effort: str = "high",
        client: Optional[anthropic.Anthropic] = None,
    ):
        # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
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

        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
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
        outcomes = response.parsed_output.outcomes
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
