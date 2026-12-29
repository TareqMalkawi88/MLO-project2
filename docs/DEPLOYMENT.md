# Deployment Runbook

Every command is one line and works in PowerShell and in Bash.
Needed: Docker, minikube, kubectl, Python 3.12 and Git.

## 1. Start the cluster

```
minikube start --cpus=4 --memory=8g
```

## 2. Build the two images inside minikube

Run from the root of this repository. The Part 1 repository is cloned next to it.

```
minikube image build -t mlo-project2-agent:v2 .
git clone https://github.com/TareqMalkawi88/MLO-project ../MLO-project
minikube image build -t mlo-project:local ../MLO-project
minikube image ls
```

## 3. Install Argo CD

```
kubectl create namespace argocd
kubectl apply -n argocd --server-side -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
kubectl -n argocd rollout status deployment/argocd-server --timeout=600s
```

## 4. Deploy through Argo CD

Argo CD deploys what is on `main`, so merge `deploy/` first.

```
kubectl apply -f deploy/argocd/application.yaml
kubectl -n breast-cancer-agent get pods -w
```

The first start downloads the LLM (about 2 GB). The `ollama` pod stays in
`Init` until that finishes. To follow it:

```
kubectl -n breast-cancer-agent logs deploy/ollama -c pull-model -f
```

Argo CD UI: https://localhost:8081, user `admin`. The second command prints the password.

```
kubectl -n argocd port-forward svc/argocd-server 8081:443
kubectl -n argocd get secret argocd-initial-admin-secret -o go-template="{{.data.password | base64decode}}"
```

## 5. Open the services

Each command needs its own terminal. Run the agent one again after every
agent rollout, because a port-forward ends when its pod is replaced.

```
kubectl -n breast-cancer-agent port-forward svc/agent 8080:8080 9101:9101
kubectl -n breast-cancer-agent port-forward svc/grafana 3000:3000
kubectl -n breast-cancer-agent port-forward svc/prometheus 9090:9090
```

Grafana: http://localhost:3000 (`admin` / `admin`, local demo only).
Prometheus alerts: http://localhost:9090/alerts

Send one minute of predictions to check everything end to end:

```
python scripts/cost_report.py load --seconds 60
```

## 6. Measure the cost before and after

1. With `TOOL_SCHEMA_MODE=full` deployed:
   `python scripts/cost_report.py measure --out cost/before.json`
2. Open a pull request that changes `TOOL_SCHEMA_MODE=full` to
   `TOOL_SCHEMA_MODE=compact` in `deploy/k8s/kustomization.yaml`. Merge it.
3. Wait for the sync, and restart the agent port-forward.
4. `python scripts/cost_report.py measure --out cost/after.json`
5. `python scripts/cost_report.py report` writes `COST.md`.
6. Commit `cost/` and `COST.md`.

Keep the laptop plugged in and close heavy programs during both runs.

## 7. Demo: GitOps

Argo CD checks Git about every three minutes. To check at once:

```
kubectl -n argocd annotate application breast-cancer-agent argocd.argoproj.io/refresh=normal --overwrite
```

Self-healing: delete the agent Service and watch Argo CD create it again.

```
kubectl -n breast-cancer-agent delete svc agent
kubectl -n breast-cancer-agent get svc -w
```

## 8. Demo: fault injection

The fault: the Part 1 model goes down while the agent keeps receiving requests.

1. Start traffic: `python scripts/cost_report.py load --seconds 600`
2. Break it: `kubectl -n breast-cancer-agent scale deploy/breast-cancer-api --replicas=0`
3. **Dashboard:** Error Rate rises, and Prediction Tool Calls shows `error`.
4. **Alert:** `HighErrorRate` goes Pending, then Firing after two minutes.
5. **Trace:** in Grafana, Explore, Tempo, TraceQL, run `{ status = error }`. In a
   failed trace `llm.call` is fine and `part1_api.predict` is red, so the
   fault is Part 1 and not the LLM.
6. **Confirm:** `kubectl -n breast-cancer-agent get deploy` shows `breast-cancer-api 0/0`.
7. Fix it: `kubectl -n breast-cancer-agent scale deploy/breast-cancer-api --replicas=1`

Argo CD does not undo step 2, because `part1-api.yaml` leaves out `replicas`.

## Releasing new agent code

Build the image with a new tag (`v3`), then change `newTag` in
`deploy/k8s/kustomization.yaml` through a pull request.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ErrImagePull` on `agent` or `breast-cancer-api` | The image is not in minikube. Repeat step 2. |
| `ollama` pod is `Pending` or `OOMKilled` | Not enough memory. See below. |
| `LLM error: model not found` | `kubectl -n breast-cancer-agent logs deploy/ollama -c pull-model` |
| `HighP95Latency` fires | The LLM runs on CPU in minikube, slower than the GPU benchmark in the memo. |

**Not enough memory for Ollama in the cluster:** run Ollama on the laptop
instead, listening on all interfaces (`OLLAMA_HOST=0.0.0.0`). Remove
`ollama.yaml` from `deploy/k8s/kustomization.yaml`, set
`OLLAMA_HOST=http://host.minikube.internal:11434` there, and state the reason
in the README, as the project brief asks.

## Design choices

- **Images built in minikube, no registry.** Works offline and needs no
  credentials. Trade-off: each new machine must build them.
- **Kustomize reuses the files in `observability/`.** Docker Compose and
  Kubernetes share one set of alerts and one dashboard.
- **The model is stored on a volume.** Ollama restarts without downloading again.
