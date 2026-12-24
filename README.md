---

## AI Agent Integration (Person 2)

This component provides an English-language AI assistant for the
Breast Cancer Classification system.

### Architecture

- **LLM:** Qwen2.5:3b served locally using Ollama.
- **Agent:** Python-based assistant.
- **Prediction Tool:** `agent/prediction_tool.py`
- **Backend API:** Part 1 FastAPI inference service.
- **Input Validation:** Python-based validation before prediction.
- **Testing:** Pytest automated tests.

### Required Features

The prediction model requires exactly 10 numerical features:

1. mean_radius
2. mean_texture
3. mean_perimeter
4. mean_area
5. mean_smoothness
6. mean_compactness
7. mean_concavity
8. mean_concave_points
9. mean_symmetry
10. mean_fractal_dimension

### Setup

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Running the Agent

Make sure Ollama is running and the Qwen model is available:

```bash
ollama pull qwen2.5:3b
```

Make sure the Part 1 FastAPI service is running on port 8000.

Start the Agent from the project root:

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

Python validates the input before calling the Part 1 prediction service.

The validation layer rejects:

- Missing features.
- Unexpected features.
- Non-numeric values.
- NaN and Infinity values.
- Boolean values.

### Automated Tests

Run the validation test suite:

```powershell
python -m pytest tests/test_agent.py -v
```

The test suite currently includes 8 automated tests covering
valid inputs and invalid feature values.

### Important Notice

This project is experimental and is not a medical diagnosis.
Predictions must not replace professional medical evaluation.
