# Causal Chain Extractor
This code implements a tool to extract causal chains from text by summarizing the text using the `bart-cause-effect` model from [Hugging Face Transformers](https://huggingface.co/taskload/bart-cause-effect) and then linking the causes and effects with cosine similarity calculated using the `Sentence Transformer` model.

![image](https://github.com/helliun/causal-chains/blob/main/pydotcause.png)

## Installation
Library can be installed with `pip install causal-chains`

## Usage
1. Initialize a `CausalChain` object with a list of chunks of text as input.
2. Run the `create_effects` method to get the cause and effect pairs from the text and then link the events based on cosine similarity of their embeddings.
3. Run the `visualize` method to see the largest chain.

## Methods:

The class "CausalChain" has the following methods:

1. `create_effects`: This method uses the pipeline from the transformers library to analyze the text for cause-effect relationships. The text is first split into chunks, with each chunk containing a maximum of 3 sentences. This is done to limit the output length and avoid memory issues. The pipeline then generates summaries of the cause-effect relationships in the text. The triggers and effects of these relationships are stored in separate lists.

2. `create_connections`: This method uses the SentenceTransformer from the sentence-transformers library to encode the triggers and effects generated in the create_effects method. The method then calculates the cosine similarity between the triggers and effects to determine if there is a cause-effect relationship between them. If the cosine similarity score is above a certain threshold (default is 0.6), a connection is established between the trigger and effect. The connections between triggers and effects are stored in a dictionary.

3. `find_biggest_chain`: This method finds the longest chain of cause-effect relationships in the text. It starts from an effect and follows the connections stored in the connections dictionary to find other effects that are connected to it. The method continues this process until there are no more connections or the chain reaches a certain length (default is 10). The longest chain found is stored in the biggest_chain attribute.

4. `visualize`: This method displays a given chain using pydot.

## Example Usage:

```python
from causal_chains.CausalChain import CausalChain, util
import wikipedia 

text = wikipedia.page("ChristopherColumbus").content
chunks = util.create_chunks(text)
cc = CausalChain(chunks,device=0)
cc.create_connections()
biggest_chain = cc.biggest_chain
cc.visualize(biggest_chain)
```
The display that this code produces is shown at the top of this page.

## Colab Demo

[Google Colab Demo](https://colab.research.google.com/drive/15jePDNKEf_5EXbwyAF8v3eGIMozG4hBF?usp=sharing)


## Predicting next outcomes with a reasoning model

`OutcomeChain` works the other way round from `CausalChain`. Instead of extracting causes and effects that are already in a text, it starts from a single event and asks a reasoning model (Claude, with adaptive thinking) which outcomes are most likely to follow. Each predicted outcome is expanded in turn, which builds a tree of possible futures with a probability on every edge.

Set up credentials first: run `ant auth login` or set `ANTHROPIC_API_KEY`.

```python
from causal_chains.OutcomeChain import OutcomeChain

oc = OutcomeChain(
    "The central bank raises interest rates by 1%",
    context="Inflation is at 6% and unemployment is low.",  # optional background
)
oc.predict(depth=3, breadth=3, min_probability=0.2)

for chain, p in oc.ranked_chains()[:5]:
    print(round(p, 3), " -> ".join(chain))

oc.visualize(oc.most_probable_chain())  # whole tree, most probable chain in red
```

- `next_outcomes(event, history, breadth)` makes one model call and returns the `breadth` most probable outcomes of `event`, each with a `probability` and one sentence of `reasoning`.
- `predict(depth, breadth, min_probability)` expands the tree `depth` levels deep. Outcomes below `min_probability` stay as leaves and aren't expanded, which limits the number of model calls (at most `1 + breadth + breadth^2 + ...`).
- `connections` has the same shape as in `CausalChain`: `{event: [(next_event, probability), ...]}`. `reasoning[(event, next_event)]` holds the model's explanation for each edge.
- `ranked_chains()` lists every chain by joint probability (the product of its edge probabilities). `most_probable_chain()` returns the longest chain with the highest joint probability.
- `visualize()` needs Graphviz installed (for example, `apt-get install graphviz`).

The probabilities are the model's own estimates, not calibrated frequencies. Use them to rank the outcomes, not as exact odds.

### Using your own fine-tuned model

`OutcomeChain` can also use your own model, for example one fine-tuned on a cluster or supercomputer. Serve it behind a chat-completions API (vLLM, Hugging Face TGI, Ollama, llama.cpp server or SGLang), then pass a `ServerBackend`:

```python
from causal_chains.OutcomeChain import OutcomeChain, ServerBackend

backend = ServerBackend(
    base_url="http://localhost:8000/v1",  # the server's address
    model="/path/to/my-model",            # the model name the server reports
    api_key=None,                         # only if the server needs one
)
oc = OutcomeChain("The central bank raises interest rates by 1%", backend=backend)
oc.predict(depth=3, breadth=3)
```

Example setup with vLLM on a Slurm cluster, used from a laptop:

```bash
# 1. On the cluster, in a GPU job (e.g. `srun --gres=gpu:1 --pty bash`):
pip install vllm
vllm serve /path/to/my-model --port 8000
# A LoRA adapter instead of merged weights:
# vllm serve <base-model> --enable-lora --lora-modules mymodel=/path/to/adapter --port 8000

# 2. On your laptop, tunnel to the compute node through the login node:
ssh -N -L 8000:<compute-node>:8000 <user>@<login-node>

# 3. Check it answers:
curl http://localhost:8000/v1/models
```

Notes:
- The model is asked for JSON. When the server supports it, the output is constrained to the JSON schema. Older servers that reject this option are retried without it.
- `<think>...</think>` reasoning and any text around the JSON are removed. A reply with no valid JSON is retried (`retries=2`), then that event is skipped.
- If your model was fine-tuned on its own prompt format, the prompts in `SYSTEM_PROMPT` and `next_outcomes` are the places to change.
