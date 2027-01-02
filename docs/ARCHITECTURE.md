# Architecture

```mermaid
flowchart LR
  user([User]) -->|POST /chat| agent

  subgraph cluster[minikube: namespace breast-cancer-agent]
    agent[Agent<br/>validates input, calls tools]
    ollama[Ollama<br/>qwen2.5:3b]
    part1[Part 1 API<br/>breast cancer model]
    prom[Prometheus<br/>metrics, SLO alerts]
    tempo[Tempo<br/>traces]
    grafana[Grafana<br/>dashboard]
    agent -->|1. which tool?| ollama
    agent -->|2. POST /predict| part1
    agent -->|traces| tempo
    prom -->|scrapes :9101| agent
    grafana --> prom
    grafana --> tempo
  end

  dev([Developer]) -->|pull request| git[GitHub main]
  argo[Argo CD] -->|watches deploy/k8s| git
  argo -->|syncs| cluster
```

## One prediction

1. The user sends ten features to the agent's `/chat` endpoint.
2. The agent validates them and asks the LLM which tool to call.
3. The LLM calls `predict_breast_cancer`.
4. The agent sends the user's validated values, not the LLM's, to Part 1.
5. Part 1 returns the class and probabilities, and the agent formats them.
6. The whole request is one trace in Tempo: `agent.request` contains
   `llm.call` and `tool.predict_breast_cancer`, which contains `part1_api.predict`.

## One change

1. A pull request changes a file in `deploy/k8s` and is merged into `main`.
2. Argo CD sees that the cluster differs from Git and applies the change.
3. A changed setting gives its ConfigMap a new name, so the pods restart with it.
