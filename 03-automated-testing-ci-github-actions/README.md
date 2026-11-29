# Lab 03: Automated Testing, Linting Harnesses & CI Branch Gates 🛡️

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Pytest](https://img.shields.io/badge/Pytest-Automated%20Tests-0A9EDC.svg)](https://docs.pytest.org/)
[![Coverage](https://img.shields.io/badge/Coverage-80%25%2B%20Required-brightgreen.svg)]()
[![Ruff](https://img.shields.io/badge/Linter-Ruff%20Harness-D7FF64.svg)](https://docs.astral.sh/ruff/)
[![GitHub Actions](https://img.shields.io/badge/CI%2FCD-Branch%20Protection%20Gate-2088FF.svg)](https://github.com/features/actions)

> **Audience**: AI Engineers, ML Engineers, Undergrad Students & Infrastructure Beginners  
> **Estimated Lab Duration**: **2 Hours Total**  
> **Structure**: **70% Pre-built Production Baseline + 30% Student Hands-On Deliverables**  
> 
> 💡 *Need a quick conceptual refresher on Linters, Unit Tests, and GitHub Actions? Read our companion theory guide: **[`CORE_CONCEPTS.md`](./CORE_CONCEPTS.md)**.*

---

## ⏱️ 2-Hour Student Lab Roadmap

To make this lab lightweight, highly effective, and achievable within a 2-hour practical session, the lab is split into structured milestones:

| Time | Phase | Focus Area | Workload |
| :---: | :--- | :--- | :---: |
| **0:00 – 0:25** (25 min) | **Phase 1: Setup & Explore** | Install new packages (`pytest-cov`, `ruff`), run existing 70% starter code, inspect `/docs`. | 🟢 **Explore (70% Done)** |
| **0:25 – 0:55** (30 min) | **Phase 2: Task 1 (Batch API)** | Implement `POST /predict/batch` endpoint & schema validation in `app.py`. | 🟡 **Code (Student Task 1)** |
| **0:55 – 1:20** (25 min) | **Phase 3: Task 2 (Unit Tests)** | Write automated unit tests for batch inference in `test_app.py` & check coverage. | 🟡 **Test (Student Task 2)** |
| **1:20 – 1:40** (20 min) | **Phase 4: Task 3 (CI & Coverage)** | Inspect GitHub Actions `.github/workflows/ci.yml` & enforce coverage gates. | 🟡 **Automate (Student Task 3)** |
| **1:40 – 2:00** (20 min) | **Phase 5: Task 4 (PR Gate Challenge)**| Create branch, trigger CI, see branch protection block broken code, fix & merge! | 🔵 **Git & MLOps Gate** |

---

## 📑 Table of Contents
1. [What is Already Done (70% Starter Baseline)](#1-what-is-already-done-70-starter-baseline)
2. [What You Will Implement (30% Hands-On Tasks)](#2-what-you-will-implement-30-hands-on-tasks)
3. [System Architecture](#3-system-architecture)
4. [Step-by-Step Hands-On Instructions](#4-step-by-step-hands-on-instructions)
   - [Phase 1: Setup & Running Pre-Built Baseline](#phase-1-setup--running-pre-built-baseline)
   - [Phase 2: Student Task 1 — Implement Batch Prediction API](#phase-2-student-task-1--implement-batch-prediction-api)
   - [Phase 3: Student Task 2 — Write Unit Tests for Batch Inference](#phase-3-student-task-2--write-unit-tests-for-batch-inference)
   - [Phase 4: Student Task 3 — Enforce Code Coverage Gate in CI](#phase-4-student-task-3--enforce-code-coverage-gate-in-ci)
   - [Phase 5: Student Task 4 — The PR Branch Protection Challenge](#phase-5-student-task-4--the-pr-branch-protection-challenge)
5. [Evaluation Rubric & Submission Checklist](#5-evaluation-rubric--submission-checklist)

---

## 1. What is Already Done (70% Starter Baseline)

You do **not** have to write a machine learning system from scratch! The following production components are already implemented for you:

1. **`train_model.py`**: A complete Scikit-Learn training pipeline with `StandardScaler` + `RandomForestClassifier` that saves a verified `model.joblib`.
2. **`app.py` (Base Microservice)**:
   - Modern FastAPI async lifespan startup with model loading.
   - Bounded `ThreadPoolExecutor` CPU isolation so predictions never block async I/O.
   - `GET /`: Root endpoint returning API metadata.
   - `GET /health`: Healthcheck probe for uptime monitoring.
   - `POST /predict`: Single-sample inference endpoint with strict 5-feature Pydantic validation.
3. **`test_app.py` (Base Tests)**: 8 starter tests checking status codes, JSON keys, feature shapes, and determinism.
4. **Repository-root `.github/workflows/ci.yml` (CI Pipeline)**: GitHub Actions workflow that runs linting, tests, and the coverage gate on Ubuntu with Python 3.10.

---

## 2. What You Will Implement (30% Hands-On Tasks)

You will complete the missing 30% to transform this into an enterprise-ready batch serving pipeline:

- [ ] **Task 1: Batch Prediction (`app.py`)**: Implement `BatchPredictRequest`, `BatchPredictResponse`, and the `POST /predict/batch` endpoint so clients can score 10, 50, or 100 rows in a single API call.
- [ ] **Task 2: Batch Unit Tests (`test_app.py`)**: Write automated tests that verify valid batch predictions, shape errors (fewer than 5 features per sample), and empty batch rejection.
- [ ] **Task 3: Code Coverage Gate (`ci.yml`)**: Run `pytest --cov=app --cov-fail-under=80` to enforce that tests cover at least 80% of application code before GitHub permits a merge.
- [ ] **Task 4: The CI Gatekeeper Git Workflow**: Open a Pull Request from a feature branch and prove that GitHub Actions blocks merges if tests fail.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph StudentWork["💻 Student Local Tasks (30% Hands-On)"]
        T1["Task 1: Complete POST /predict/batch in app.py"]
        T2["Task 2: Write batch tests in test_app.py"]
        T3["Verify 80%+ test coverage with pytest-cov"]
        T1 --> T2 --> T3
    end

    subgraph GitCloud["☁️ GitHub Actions Cloud CI Gate"]
        Push["git push origin feature/batch-api"] --> GHA["GitHub Actions Runner"]
        GHA --> Step1["🔍 ruff check . (Linter)"]
        Step1 --> Step2["🧠 python train_model.py"]
        Step2 --> Step3["🧪 pytest --cov=app --cov-fail-under=80"]
    end

    subgraph MergeGate["🛡️ Branch Protection Rule"]
        Step3 -->|Pass ✅| Unlocked["🔓 Merge Button Unlocked"]
        Step3 -->|Fail ❌| Locked["🛑 Merge Button Disabled!"]
    end

    T3 --> Push
```

---

## 4. Step-by-Step Hands-On Instructions

### Phase 1: Setup & Running Pre-Built Baseline

#### 1. Open your terminal and navigate to the Lab 03 folder:
```bash
cd 03-automated-testing-ci-github-actions
```

#### 2. Create and activate a clean Python virtual environment:
* **On Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
* **On macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

#### 3. Install dependencies:
Notice we are installing `pytest-cov` to measure code coverage:
```bash
pip install -r requirements.txt
```

#### 4. Train the baseline model artifact:
```bash
python train_model.py
```
*Output:*
```text
✅ Model artifact trained and saved successfully.
```

#### 5. Run the existing 70% starter tests:
```bash
pytest -v
```
You should see all 8 starter tests pass in under 1 second!

#### 6. (Optional) Start the server and view Swagger UI:
```bash
uvicorn app:app --reload
```
Open your browser to: **`http://127.0.0.1:8000/docs`**  
Test `GET /health` and `POST /predict`. Press `CTRL + C` in your terminal when done.

---

### Phase 2: Student Task 1 — Implement Batch Prediction API

In production MLOps, clients send multiple records at once (e.g. 50 customer profiles to score credit risk).

Open **`app.py`** and locate the sections marked **`TODO [STUDENT TASK 1]`**:

#### 1.1 Complete the Pydantic Schemas:
Check `BatchPredictRequest` and `BatchPredictResponse` in `app.py`:
```python
class BatchPredictRequest(BaseModel):
    instances: list[list[float]] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Batch of samples, where each sample contains exactly 5 features."
    )

class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total_samples: int
```

#### 1.2 Inspect `run_batch_prediction()`:
Notice how it validates that every row in `instances` has exactly 5 features, executes vectorized inference with `model.predict_proba(X)`, and returns a list of prediction dictionaries.

#### 1.3 Complete `POST /predict/batch`:
Ensure the endpoint offloads computation to `thread_pool` and returns `BatchPredictResponse`:
```python
@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest):
    loop = asyncio.get_running_loop()
    try:
        results = await loop.run_in_executor(
            thread_pool,
            run_batch_prediction,
            request.instances
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return BatchPredictResponse(
        predictions=results,
        total_samples=len(results)
    )
```

---

### Phase 3: Student Task 2 — Write Unit Tests for Batch Inference

Now you must test the endpoint you just built!

Open **`test_app.py`** and locate **`SECTION 2 – STUDENT TASK 2`**:

#### 2.1 Test Valid Batch Requests:
Inspect `test_predict_batch_success(client)`:
- Sends 3 valid 5-feature samples.
- Asserts that status code is `200`.
- Asserts that `total_samples == 3` and `len(predictions) == 3`.

#### 2.2 Test Dimension Validation (Invalid Shape):
Inspect `test_predict_batch_invalid_dimension_in_sample(client)`:
- Sends a sample with only 3 features.
- Asserts that status code is `400` (Bad Request).
- Asserts that `"expected 5"` is in the error detail.

#### 2.3 Run Pytest with Code Coverage:
Run pytest with the coverage flag:
```bash
pytest -v --cov=app --cov-report=term-missing
```

*Expected Terminal Output:*
```text
---------- coverage: platform win32, python 3.10 -----------
Name      Stmts   Miss  Cover   Missing
---------------------------------------
app.py       58      3    95%   
---------------------------------------
TOTAL        58      3    95%

============================== 11 passed in 0.52s ==============================
```
🎉 **Congratulations! Your code coverage is over 90%!**

---

### Phase 4: Student Task 3 — Enforce Code Coverage Gate in CI

Open the repository-root **`.github/workflows/ci.yml`**. GitHub only discovers workflows from this root-level directory. The workflow sets its working directory to `03-automated-testing-ci-github-actions`. Look at the coverage gate:

```yaml
      # Step 6: Automated Unit & Batch Tests with Code Coverage
      - name: 🧪 Run Pytest Suite with Coverage
        run: |
          pytest -v --cov=app --cov-report=term-missing --cov-fail-under=80
```

Notice the flag: **`--cov-fail-under=80`**.
> 💡 **Why this is critical in MLOps:** If a developer adds untested code that drops overall test coverage below 80%, GitHub Actions **automatically fails the build**, forcing the engineer to write proper unit tests before their code can be merged!

---

### Phase 5: Student Task 4 — The PR Branch Protection Challenge

Now put on your DevOps hat and verify that your automated CI gate protects `main`!

#### Step 1: Create a feature branch
```bash
git checkout -b feature/batch-inference-api
```

#### Step 2: Run linter to ensure clean style
```bash
ruff check .
```
*(If any warnings appear, fix them!)*

#### Step 3: Push your feature branch to GitHub
```bash
git add .
git commit -m "feat: implement batch prediction endpoint with 95% test coverage"
git push -u origin feature/batch-inference-api
```

#### Step 4: Open a Pull Request & Inspect GitHub Actions
1. Open your repository on GitHub.
2. Click **Compare & pull request** -> **Create pull request**.
3. Under the Pull Request, watch the check:  
   `Run Linting, Pytest Suite & Coverage` run live on an Ubuntu cloud VM.
4. Once it finishes, observe the glorious **Green Checkmark ✅**!

#### Step 5: Test the Failure Mode (The "Break and Block" Check)
To prove the gate works:
1. In `app.py`, change `/health` to return `{"status": "degraded"}`.
2. Commit and push:
   ```bash
   git add app.py
   git commit -m "test: simulate broken health check"
   git push origin feature/batch-inference-api
   ```
3. Look at your Pull Request: GitHub Actions turns **Red ❌** and locks the merge button!
4. Restore `"status": "healthy"`, push again, and watch it turn **Green ✅**!
5. Click **Merge pull request** to safely merge your code into `main`!

---

## 5. Evaluation Rubric & Submission Checklist

Students will submit the link to their GitHub repository and Pull Request.

| Criteria | Points | What the Evaluator Checks |
| :--- | :---: | :--- |
| **Batch Endpoint Logic** | 30 pts | `POST /predict/batch` correctly processes multi-sample payloads and offloads to thread pool. |
| **Unit Test Suite & Coverage** | 30 pts | All 11 tests pass with `pytest -v`, and coverage is ≥ 80% with `pytest-cov`. |
| **Linting Cleanliness** | 15 pts | `ruff check .` returns 0 warnings or formatting errors. |
| **GitHub Actions PR Gate** | 25 pts | Closed/Merged Pull Request with passing CI run and branch protection rule enabled. |
| **Total** | **100 pts** | |
