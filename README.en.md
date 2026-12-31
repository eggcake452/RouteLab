# RouteLab

[中文](README.md) · [Offline demo](docs/demo.html) · [Automated checks](https://github.com/eggcake452/RouteLab/actions)

RouteLab explores when to recommend a tool, ask for clarification or use a larger model. It includes 100–1,000 synthetic tools, Chinese queries, an optional local neural retriever, a trained logistic regression gate and two rule-based model simulators. The app recommends tools without executing them. No API key is required.

![Planner preview](docs/planner.png)

## Try it

Download the project and open `docs/demo.html` locally. It replays 50 recorded examples without a server or network access. For free-form queries, use Python 3.14. Windows users can double-click `start.bat`. On Linux or macOS, run the following commands from the repository root.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Alternatively, run the base app in Docker.

```bash
docker build -t routelab .
docker run --rm -p 127.0.0.1:8517:8517 routelab
```

Open [the local app](http://127.0.0.1:8517). Try **先查询订单，再统计订单，不要删除订单**. The planner proposes two read-only steps and omits deletion. Session feedback can suppress a tool. Resetting the session clears the cache and feedback. This is a rule-based research prototype, unsuitable for autonomous actions.

## Reproduce

```bash
python -m unittest -v
python audit.py
python study.py
python provider.py
```

The last command sends a fixed synthetic example to a loopback stub. Token counts in this fixture are illustrative. No cloud provider is called by default. The optional provider CLI is separate from the web app.

The historical benchmark always picks a tool. The new planner can abstain. With seed 42 and 1,000 tools on [30 reformulated queries](docs/challenge.csv), the historical adaptive gate answered 22 correctly and 8 incorrectly. The planner answered 20 correctly and asked for clarification 10 times. The reduction from 185.07 to 28.67 estimated tokens per request partly reflects abstention. These small development sets cannot establish production accuracy or savings.

For real local retrieval, install the optional dependencies and explicitly download about 321 MB of ONNX weights and tokenizer data.

```bash
python -m pip install -r requirements-neural.txt
python neural.py --download --evaluate
```

On the same 30 queries, hybrid reranking placed the correct tool first 23 times versus 22 for lexical retrieval. CPU latency was much higher. The planner therefore defaults to lexical retrieval. See [per-query measurements](docs/neural.csv), [paired statistics](docs/challenge-summary.csv) and [implementation notes in Chinese](docs/planning.md).
