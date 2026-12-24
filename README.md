# Breast Cancer Classification API (MLOps)

FastAPI inference service serving `ml/artifacts/model.joblib` with Kubernetes manifests in `k8s/`.

## Endpoints
- `GET /health` — Health check
- `POST /predict` — Breast cancer classification inference
- `GET /docs` — Interactive OpenAPI docs

## Minikube Deployment
```bash
minikube image build -t mlo-project:local .
kubectl apply -f k8s/
kubectl set image deployment/breast-cancer-api api=docker.io/library/mlo-project:local
kubectl patch deployment breast-cancer-api -p '{"spec":{"template":{"spec":{"containers":[{"name":"api","imagePullPolicy":"IfNotPresent"}]}}}}'
kubectl get pods
kubectl port-forward svc/breast-cancer-api-svc 8000:80
```

## LLM Setup (Ollama — Person 1)

This project uses **Ollama** to serve the local LLM (`qwen2.5:3b`) for the agent.

### Prerequisites
- WSL2 Ubuntu / Linux environment
- `zstd` installed (`sudo apt-get update && sudo apt-get install -y zstd`)

### Installation & Model Pull
    curl -fsSL https://ollama.com/install.sh | sh
    ollama --version
    curl http://127.0.0.1:11434
    ollama pull qwen2.5:3b

### Integration Contract
- **Base URL:** `http://127.0.0.1:11434`
- **Model:** `qwen2.5:3b`
- **Benchmark & Selection Rationale:** See `MODEL_SELECTION_MEMO.md` and `llm_benchmark.json`.

> **Note for Kubernetes / Minikube:** If running Ollama inside Minikube alongside Argo CD and monitoring stacks causes memory pressure, run Ollama via Docker Compose next to the cluster and document that deployment topology here.
