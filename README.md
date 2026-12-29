## AI Agent Integration (Person 2)

This component implements an English-language AI Agent for the Breast Cancer Classification system using a locally hosted Large Language Model (LLM) and Tool Calling.

### Architecture

- **LLM:** Qwen2.5:3b served locally using Ollama.
- **Agent:** Python-based AI assistant.
- **Tool Calling:** Ollama function/tool calling mechanism.
- **Prediction Tool:** `agent/prediction_tool.py`.
- **Backend API:** Part 1 FastAPI inference service.
- **Input Validation:** Python-based validation before prediction.
- **Automated Testing:** Pytest.

### Architecture Workflow

1. The user provides a JSON object containing the required features.
2. The Agent validates the input.
3. The Agent sends a Tool Calling request to Qwen2.5:3b through Ollama.
4. Qwen invokes the `predict_breast_cancer` tool.
5. The Agent verifies the tool name and required feature structure.
6. The Agent passes the original validated user-provided values to the Part 1 prediction tool.
7. The prediction tool sends an HTTP POST request to the Part 1 FastAPI endpoint.
8. The Agent displays the prediction returned by the API.

**API Endpoint:**

`POST http://127.0.0.1:8000/predict`

### Required Features

The prediction model requires exactly 10 numerical features:

1. `mean_radius`
2. `mean_texture`
3. `mean_perimeter`
4. `mean_area`
5. `mean_smoothness`
6. `mean_compactness`
7. `mean_concavity`
8. `mean_concave_points`
9. `mean_symmetry`
10. `mean_fractal_dimension`

### Setup

Create and activate a Python virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

### LLM Setup

Install Ollama and download the Qwen model:

```bash
ollama pull qwen2.5:3b
```

Make sure the Ollama service is running and the model is available.

The default Ollama endpoint is:

`http://127.0.0.1:11434`

### Running the Agent

**1. Start the Part 1 FastAPI service**

Make sure the Part 1 API is running on port 8000.

**2. Start the Ollama service**

Ensure Ollama is running and accessible from the Agent environment.

**3. Start the Agent**

From the project root directory:

```powershell
python -m agent.agent
```

### Prediction Input

The Agent accepts a JSON object containing all 10 required features.

Both single-line and multi-line JSON input are supported.

Example:

```json
{
  "mean_radius": 17.99,
  "mean_texture": 10.38,
  "mean_perimeter": 122.8,
  "mean_area": 1001.0,
  "mean_smoothness": 0.1184,
  "mean_compactness": 0.2776,
  "mean_concavity": 0.3001,
  "mean_concave_points": 0.1471,
  "mean_symmetry": 0.2419,
  "mean_fractal_dimension": 0.07871
}
```

### Input Validation and Guardrails

The Agent validates user input before sending a prediction request.

The validation layer rejects:

- Missing features.
- Unexpected features.
- Non-numeric values.
- NaN and Infinity values.
- Boolean values.

The Agent also verifies the prediction tool name, the number of tool calls, and the required feature structure.

The original validated user-provided values are preserved when calling the Part 1 API rather than relying on values returned by the LLM.

### Automated Testing

Run the complete test suite:

```powershell
python -m pytest tests/test_agent.py -v
```

The test suite currently contains **16 automated tests** covering:

- Valid feature inputs.
- Missing and unexpected features.
- Invalid numeric values.
- NaN and Infinity values.
- Boolean values.
- Tool argument validation.
- Preservation of original user values.
- Successful prediction tool execution.
- API connection errors.
- API timeout handling.

The API tool tests use mocked HTTP responses to test success and failure scenarios without requiring a live Part 1 service.

### End-to-End Testing

The Agent was manually tested with:

- Qwen2.5:3b running through Ollama.
- Tool Calling successfully invoking `predict_breast_cancer`.
- Part 1 FastAPI successfully processing the prediction request.
- The Agent successfully displaying the API response.

### Important Notice

This project is experimental and is not a medical diagnosis. Predictions must not replace professional medical evaluation.

## Deployment, GitOps and FinOps (Person 5)

- [Architecture diagram](docs/ARCHITECTURE.md)
- [Deployment runbook](docs/DEPLOYMENT.md): minikube, Argo CD, cost measurement and the fault demo
- Kubernetes manifests: `deploy/k8s`. Argo CD Application: `deploy/argocd`.
- Cost measurement: `scripts/cost_report.py`

In Kubernetes the agent runs as an HTTP service (`agent/server.py`). The
command-line agent still works as described above.

### Why Ollama and not vLLM

We serve one user at a time on a laptop CPU. vLLM is built for high throughput
with many parallel requests on a GPU. Ollama runs a quantised `qwen2.5:3b` on the
CPU with little setup, and it runs inside our minikube cluster.
