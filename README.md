
<div align="center">

# ⚖️ LearnedCounsel

### Multi-Agent Legal Issue Spotting for Access to Justice

**An Evidence-Grounded, Collaborative and Locally Executed AI System**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qwen3](https://img.shields.io/badge/LLM-Qwen3%208B-615CED)](https://ollama.com/library/qwen3)
[![Ollama](https://img.shields.io/badge/Inference-Ollama-black)](https://ollama.com/)
[![Streamlit](https://img.shields.io/badge/Local%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LegalBench](https://img.shields.io/badge/Dataset-LegalBench-orange)](https://github.com/HazyResearch/legalbench)
[![Penn State](https://img.shields.io/badge/Penn%20State-CMPSC%20448-001E44)](https://www.psu.edu/)

### The Pennsylvania State University

**CMPSC 448 — Machine Learning and Artificial Intelligence**  
Final Project | Fall 2026

| Team Member | Role |
| :--- | :--- |
| **Siddharth Pendyala** | **Team Leader** |
| **Palash Doshi** | **Team Member** |

[Final Research Report (PDF)](report.pdf) ·
[Architecture](#system-architecture) ·
[Results](#experimental-results) ·
[Local Demo](#local-interactive-demonstration) ·
[Setup](#setup-and-installation)

</div>

---

## Project Overview

LearnedCounsel is a multi-agent artificial intelligence
system designed to identify potential legal issues from
natural-language descriptions of real-world problems.

Individuals facing legal difficulties may not know which
area of law applies to their situation or which type of
legal assistance they should seek. LearnedCounsel explores
how collaborative AI agents can support this initial
legal issue identification process.

Given a person's story, the system produces:

- **Legal Issue Classification:** Identification of
  relevant issues across 16 legal categories.
- **Supporting Evidence:** Quotations extracted from
  the original description.
- **Urgency Assessment:** An estimated urgency level.
- **Referral Information:** A short, plain-language
  note suggesting an appropriate type of assistance.

The original architecture consists of nine AI agent
roles: an intake agent, a router, five domain specialists,
a skeptic and a coordinator.

Agents communicate through a structured shared case file,
review each other's findings and collaboratively produce
a final assessment.

The entire system operates locally using Qwen3 8B through
Ollama. No paid APIs, cloud language models or external
model-provider accounts are required.

> [!IMPORTANT]
> **This is not legal advice.**
>
> LearnedCounsel is an academic research prototype.
> It can make mistakes, and some generated notes may
> exceed their intended referral scope despite prompt
> restrictions. Urgency estimates have not been
> independently validated. Consult a qualified lawyer
> or legal aid organization for actual legal matters.

---

## Research Highlights

<div align="center">

| **16** | **9** | **5** |
| :---: | :---: | :---: |
| Legal Categories | Original Agent Roles | Baseline Systems |
| **120** | **60** | **90** |
| Original Test Posts | Ablation Posts | Fresh V2 Test Posts |

### LearnedCounsel V2 — Fresh Test Results

| Micro-F1 | Recall | Precision | Evidence Validity |
| :---: | :---: | :---: | :---: |
| **92.4%** | **92.9%** | **91.9%** | **94.8%** |

*Results on the separate 90-post fresh test sample.*

</div>

### What Makes This Project Interesting?

- A complete multi-agent AI architecture with specialized
  responsibilities and structured communication.
- Evidence verification to check generated quotations
  against the original input.
- Five baseline systems for meaningful comparative
  evaluation.
- Controlled ablation experiments to identify the
  contribution of individual architectural components.
- An improved second architecture developed from the
  original experimental findings.
- A separate fresh test set for evaluating the
  redesigned system.
- A local Streamlit demonstration supporting both
  architecture versions.
- Reproducible experimental scripts, saved results,
  statistical comparisons and automated tests.

---

## Table of Contents

- [Motivation and Research Question](#motivation-and-research-question)
- [Example Use Case](#example-use-case)
- [System Architecture](#system-architecture)
- [Agent Collaboration](#agent-collaboration)
- [Version 1 and Version 2](#version-1-and-version-2)
- [Dataset and Evaluation](#dataset-and-evaluation)
- [Experimental Results](#experimental-results)
- [Ablation Studies and Error Analysis](#ablation-studies-and-error-analysis)
- [Local Interactive Demonstration](#local-interactive-demonstration)
- [Technology Stack](#technology-stack)
- [Setup and Installation](#setup-and-installation)
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Repository Structure](#repository-structure)
- [Lessons Learned](#lessons-learned)
- [Limitations and Future Work](#limitations-and-future-work)
- [Data, License and Privacy](#data-license-and-privacy)
- [Conclusion](#conclusion)
- [Research Team](#research-team)
- [References](#references)

---

## Motivation and Research Question

Legal problems are often described through personal
experiences rather than formal legal terminology.

A single description may involve multiple interconnected
issues, such as housing, employment, consumer protection
or family law.

This creates a multi-label classification problem in
which identifying only one relevant category may overlook
other important aspects of the person's circumstances.

### Research Question

> Can specialized AI agents working collaboratively
> identify legal issues more effectively than a
> single language model operating independently?

The project investigates four dimensions:

| Dimension | Objective |
|---|---|
| Classification | Identify relevant legal categories accurately |
| Collaboration | Evaluate specialization, communication and review |
| Reliability | Verify supporting evidence against the original text |
| Efficiency | Measure the computational cost of collaboration |

Our objective is not simply to build a multi-agent
system, but to determine whether its additional
architectural complexity provides measurable benefits.

---

## Example Use Case

### User Input

> My landlord refuses to return my security deposit,
> and my employer has not paid me for the last two weeks.

### Illustrative System Output

| Identified Issue | Supporting Evidence |
|---|---|
| Housing | "landlord refuses to return my security deposit" |
| Employment | "employer has not paid me for the last two weeks" |

**Illustrative referral:** Contact an appropriate legal
aid organization or qualified professional who handles
housing and employment matters.

This hypothetical example illustrates the intended
behavior of LearnedCounsel. It is not a recorded
inference result.

---

## System Architecture

The original LearnedCounsel architecture decomposes
legal issue identification into nine agent roles.

```mermaid
flowchart TD

    A[User's Legal Description] --> B[Intake Agent]
    B --> C[Router Agent]

    C --> D1[Housing Specialist]
    C --> D2[Family Specialist]
    C --> D3[Work and Money Specialist]
    C --> D4[Courts and Crime Specialist]
    C --> D5[Health and More Specialist]

    D1 --> E[Shared Case File]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E

    E --> F[Skeptic Agent]
    F --> G[Specialist Reconsideration]
    G --> H[Coordinator Agent]

    H -->|Additional Questions| G
    H -->|Final Decision| I[Legal Issue Assessment]

    I --> J[Supporting Evidence]
    I --> K[Urgency Estimate]
    I --> L[Referral Note]
```

*Figure 1. Simplified conceptual architecture of
LearnedCounsel V1.*

All agents use the same underlying Qwen3 8B model.
Their specialization is achieved through different
prompts, category definitions, responsibilities and
structured output requirements.

### Agent Responsibilities

| Agent | Primary Responsibility |
|---|---|
| Intake Agent | Extract relevant facts, parties, timeline and goals |
| Router Agent | Determine which specialists should participate |
| Housing Specialist | Identify housing-related legal issues |
| Family Specialist | Analyze family-related matters |
| Work & Money Specialist | Examine employment and financial matters |
| Courts & Crime Specialist | Identify court-related and criminal matters |
| Health & More Specialist | Analyze health and other assigned categories |
| Skeptic Agent | Review predictions and identify possible omissions |
| Coordinator Agent | Consolidate findings and produce the final assessment |

---

## Agent Collaboration

LearnedCounsel uses a structured shared case file
to manage communication between agents.

Instead of operating as independent chatbots, agents
exchange information through validated data structures.

### Collaboration Workflow

1. The intake agent extracts relevant information.
2. The router selects participating specialists in V1.
3. Specialists independently evaluate their assigned
   legal categories.
4. Findings and supporting evidence are recorded in
   the shared case file.
5. The skeptic reviews claims and identifies potentially
   missed categories.
6. Specialists reconsider predictions when necessary.
7. The coordinator consolidates the findings and may
   request additional analysis.
8. The system produces a final structured assessment.

Review rounds are bounded to prevent uncontrolled
agent interactions.

### Evidence Verification

Generated quotations are checked against the original
input rather than being accepted automatically.

```mermaid
flowchart TD

    A[Generated Evidence] --> B[Normalize Text]
    B --> C{Quote Found in Original Input?}

    C -->|Yes| D[Verified Evidence]
    C -->|No| E[Request Evidence Correction]

    E --> F[Record Evidence Status]
    D --> F

    F --> G[Shared Case File]
```

*Figure 2. Evidence verification workflow.*

This mechanism improves textual traceability and
reduces unsupported quotations.

However, finding a quotation in the original text
does not establish that the associated legal
interpretation is correct.

### Technical Implementation

| Component | Implementation |
|---|---|
| Structured agent communication | Pydantic schemas |
| Shared information | Case file |
| Agent behavior | Role-specific Markdown prompts |
| Model responses | JSON schema validation |
| Invalid responses | One repair attempt |
| Evidence grounding | Programmatic quotation verification |
| Runtime management | Configurable compute budget |
| Repeated inference | Disk caching |
| Debugging | Saved agent transcripts |
| Automated testing | FakeLLM and Pytest |

Relevant source files:

- [`src/agents.py`](src/agents.py)
- [`src/orchestrator.py`](src/orchestrator.py)
- [`src/schemas.py`](src/schemas.py)
- [`src/llm.py`](src/llm.py)

---

## Version 1 and Version 2

The original architecture was improved after examining
the results of controlled experiments.

Version 2 addresses limitations identified in
selective routing and agent disagreement mechanisms.

```mermaid
flowchart LR

    subgraph V1[Version 1]
        direction TB

        A1[Intake] --> A2[Selective Router]
        A2 --> A3[Selected Specialists]
        A3 --> A4[Skeptic Review]
        A4 --> A5[Reconsideration]
        A5 --> A6[Coordinator]
    end

    subgraph V2[Version 2]
        direction TB

        B1[Intake] --> B2[All Five Specialists]
        B1 --> B3[Independent Scout]

        B2 --> B4[Disagreement Review]
        B3 --> B4

        B4 --> B5[Possible-Miss Review]
        B5 --> B6[Coordinator]
    end
```

*Figure 3. Conceptual comparison of the original
and improved architectures.*

| Component | Version 1 | Version 2 |
|---|---|---|
| Specialist activation | Selective routing | All five specialists |
| Independent broad analysis | Not included | Scout |
| Skeptic role | Challenges and possible misses | Possible misses only |
| Disagreement resolution | Specialist review | Scout-specialist review |
| Research objective | Test collaborative classification | Improve issue coverage |
| Evaluation | Original test samples | Fresh test sample |

Version 2 was evaluated on 90 previously unused posts
after candidate selection on a separate development set.

This provides a more meaningful assessment than simply
reevaluating the redesigned architecture on the
examples that motivated its development.

---

## Dataset and Evaluation

### Dataset

LearnedCounsel uses the Learned Hands tasks of
[LegalBench](https://github.com/HazyResearch/legalbench).

The benchmark provides sixteen legal issue categories
derived from legal questions originating on Reddit.

The data are processed into binary and multi-label
evaluation sets.

See the complete [Data Card](data/DATA_CARD.md)
for dataset construction, attribution and limitations.

### Evaluation Design

| Dataset | Size | Purpose |
|---|---:|---|
| Set A | 240 items | Binary category-level evaluation |
| Set B | 120 posts | Original multi-label evaluation |
| Ablation subset | 60 posts | Architectural component analysis |
| V2 development set | 24 posts | Improved architecture selection |
| V2 fresh test set | 90 posts | Evaluation on previously unused data |

Unknown category annotations are masked instead of
being automatically interpreted as negative labels.

### Baseline Systems

The multi-agent architecture is evaluated against
five alternative approaches.

| ID | Baseline | Description |
|---|---|---|
| B1 | TF-IDF + Logistic Regression | Traditional supervised machine learning |
| B2 | Binary Classification | Independent zero-shot category classification |
| B3 | Single-Call LLM | All categories evaluated in one model call |
| B4 | Single-Prompt Workflow | Comparable workflow within one prompt |
| B5 | Majority Voting | Repeated predictions with category-level voting |

These comparisons help distinguish the effects of
specialization, structured prompting, repeated
inference and multi-agent collaboration.

### Evaluation Metrics

- Classification accuracy
- Precision
- Recall
- Micro-F1
- Macro-F1
- Exact-match accuracy
- Recall by number of known legal issues
- Evidence quotation validity
- Token consumption
- Inference latency

Statistical comparisons use bootstrap confidence
intervals and McNemar tests where applicable.

---

## Experimental Results

### 1. Original Architecture

The original multi-agent system did not outperform
a single call to the same 8B language model on
the primary classification metric.

| Metric | B3: Single Call | LearnedCounsel V1 |
|---|---:|---:|
| Micro-F1 | **0.909** | 0.883 |
| Tokens per post | **1,465** | 11,619 |
| Latency per post | **11.3 s** | 70.7 s |

The original architecture consumed approximately
eight times as many tokens without demonstrating
an overall classification advantage.

This result motivated further investigation into
the effectiveness of individual agent roles.

### 2. Improved Architecture — Fresh Test Results

The improved architecture was evaluated on
90 previously unused posts.

| System | Micro-F1 | Precision | Recall |
|---|---:|---:|---:|
| B3 — Single Call | 0.906 | **0.967** | 0.853 |
| B4 — Single-Prompt Workflow | 0.920 | 0.928 | 0.912 |
| LearnedCounsel V1 | 0.911 | 0.949 | 0.876 |
| **LearnedCounsel V2** | **0.924** | 0.919 | **0.929** |

### 3. Recall Improvement

Version 2 identifies more known legal issues
than the single-call baseline.

```text
Recall on the fresh 90-post test set

B3  |█████████████████░░░| 85.3%
V1  |██████████████████░░| 87.6%
B4  |██████████████████░░| 91.2%
V2  |███████████████████░| 92.9%
```

V2 improves recall by **7.6 percentage points**
relative to B3.

However, this improvement comes with lower precision
and a greater number of positive predictions.

### 4. Evidence Reliability and Computational Cost

| System | Verified Quotations | Tokens/Post |
|---|---:|---:|
| B3 | 90.8% | **1,449** |
| B4 | 62.0% | 2,528 |
| LearnedCounsel V1 | **95.5%** | 11,959 |
| LearnedCounsel V2 | 94.8% | 15,279 |

The single-prompt workflow, B4, achieves a similar
micro-F1 score to V2 while consuming approximately
one-sixth of its tokens.

However, only 62% of B4's quotations are found in the
original input, compared with approximately 95% for V2.

This demonstrates an important distinction between
classification performance and evidence reliability.

### 5. Statistical Interpretation

| V2 Compared with B3 | Observed Difference |
|---|---:|
| Micro-F1 | +0.018 |
| Recall | +0.076 |
| Precision | -0.048 |

The observed micro-F1 improvement is not statistically
significant (95% paired bootstrap confidence interval:
[-0.007, +0.045]). The recall improvement has a
95% interval of [+0.036, +0.117].

The results therefore do not establish that V2 is
a universally superior classifier.

Instead, the improved architecture demonstrates a
different balance between issue coverage, precision,
evidence reliability and computational cost.

### Experimental Visualizations

![Fresh V2 evaluation results](figures/fig9_v2_test.png)

*Recorded evaluation on 90 previously unused posts.*

Additional experimental figures are available in the
[`figures/`](figures/) directory.

Recorded experimental outputs are available in
[`results/`](results/).

The detailed statistical analysis and interpretation
can be found in the
[Final Research Report (PDF)](report.pdf).

---

## Ablation Studies and Error Analysis

Ablation experiments examine the contribution of
individual architectural components by removing or
modifying them under controlled conditions.

The analysis investigates:

- Selective specialist routing
- Domain specialization
- Collaborative debate
- Skeptic review
- Confidence thresholds
- Smaller specialist models
- Few-shot prompting

### Architectural Findings

| Component | Observation | Design Implication |
|---|---|---|
| Selective routing | Relevant specialists can be excluded | Broaden category coverage |
| Specialization | Potential benefits depend on coordination | Retain domain-specific roles |
| Skeptic challenges | Correct predictions can be withdrawn | Restrict unproductive challenges |
| Possible-miss review | Can recover overlooked issues | Preserve targeted review |
| Confidence thresholds | Performance varies across samples | Evaluate threshold choices carefully |
| Smaller models | Can reduce classification performance | Balance capability and cost |

The analysis demonstrates that collaboration can
introduce errors as well as correct them.

These observations motivated the improved V2
architecture and its independent Scout mechanism.

---

## Local Interactive Demonstration

LearnedCounsel includes a **local Streamlit application**
that provides an interactive interface for demonstrating
the multi-agent system.

The application runs on the user's computer and
communicates with the locally hosted Ollama model.

It is not a publicly deployed website and does not
require a cloud-based inference service.

### Demonstration Features

- Choose a fictional preset story or enter a
  natural-language description of a legal problem.
- Select either LearnedCounsel V1 or V2.
- Identify potentially relevant legal categories.
- View highlighted supporting quotations and the
  case file as agents work.
- Inspect intermediate agent messages and decisions.
- Review the estimated urgency level.
- Receive a short referral note.
- Compare the behavior of the two architectures.

### Demonstration Architecture

```mermaid
flowchart LR

    A[Local Web Browser] <--> B[Streamlit Application]
    B <--> C[LearnedCounsel Orchestrator]
    C <--> D[Ollama]
    D <--> E[Qwen3 8B Model]

    C --> F[Structured Legal Assessment]
    F --> B
```

*Figure 4. Local demonstration architecture.*

### Launch the Demo

After completing the installation steps:

```bash
.venv/Scripts/python -m streamlit run app.py
```

Open the local URL displayed in the terminal:

```text
http://localhost:8501
```

The Streamlit demonstration is used to showcase the
working implementation and compare V1 with V2.

> [!NOTE]
> Fictional presets can reuse saved model responses
> when available; the application identifies cached
> responses. Presets are not benchmark examples.
> A custom story requires local model inference,
> and its processing time depends on the hardware,
> architecture and input complexity.

---

## Technology Stack

| Technology | Application |
|---|---|
| Python 3.11 | Core system implementation |
| Qwen3 8B | Underlying large language model |
| Ollama | Local model inference |
| Streamlit | Local interactive demonstration |
| Pydantic | Structured data validation |
| Scikit-learn | Traditional machine learning baseline |
| Pandas | Dataset processing |
| SciPy | Statistical analysis |
| Matplotlib | Experimental visualization |
| Pytest | Automated software testing |
| Git and GitHub | Version control and collaboration |

---

## Setup and Installation

### Tested Experimental Environment

The reported experimental runs were performed using
Windows, Git Bash and an NVIDIA GPU with 8 GB of memory.

| Requirement | Configuration |
|---|---|
| Operating system | Windows |
| Terminal | Git Bash |
| GPU memory | 8 GB |
| Python | 3.11 |
| Language model | Qwen3 8B |
| Main experimental Ollama version | 0.40.17 |
| Final fixes and demo presets | 0.40.19 |

The commands below follow the tested Windows
experimental environment.

The complete workflow has not been validated on macOS.

### Step 1 — Install Prerequisites

- [Python 3.11](https://www.python.org/downloads/)
- [Git](https://git-scm.com/downloads)
- [Ollama](https://ollama.com/)

No accounts, API keys or cloud models are required.

### Step 2 — Clone the Repository

```bash
git clone https://github.com/sidpendyala/LearnedCounsel.git
cd LearnedCounsel
```

### Step 3 — Download the Model

```bash
ollama pull qwen3:8b
```

For the smaller-model ablation experiment only:

```bash
ollama pull qwen3:4b
```

### Step 4 — Create the Python Environment

```bash
py -3.11 -m venv .venv

.venv/Scripts/python -m pip install -r requirements.txt
```

### Step 5 — Prepare the Dataset

```bash
.venv/Scripts/python -m src.data
```

This downloads LegalBench at the pinned repository
commit and constructs the evaluation sets.

### Step 6 — Run Automated Tests

```bash
.venv/Scripts/python -m pytest -q tests
```

The automated tests can run without Ollama using
the simulated language model implementation.

### Step 7 — Launch the Local Streamlit Demo

```bash
.venv/Scripts/python -m streamlit run app.py
```

---

## Reproducing the Experiments

The repository includes scripts for reproducing
the original experiments, architectural ablations,
V2 development, fresh test evaluation and statistical
comparisons.

| Experiment | Command |
|---|---|
| Local demo | `.venv/Scripts/python -m streamlit run app.py` |
| B1 — TF-IDF baseline | `.venv/Scripts/python -m src.experiments --system b1` |
| Main runs and ablations | `bash scripts/run_all.sh` |
| V2 candidate selection | `bash scripts/run_v2_dev.sh` |
| V2 fresh test evaluation | `bash scripts/run_v2_test.sh` |
| Generate figures and results table | `.venv/Scripts/python -m src.figures` |

### Main Statistical Comparisons

```bash
.venv/Scripts/python -m src.compare \
  --main learnedcounsel_main \
  --others b1_main b2_A b3_main b4_main b5_B
```

### Version 2 Statistical Comparisons

```bash
.venv/Scripts/python -m src.compare \
  --main learnedcounsel_v2_test \
  --others b3_v2_test b4_v2_test learnedcounsel_v1_test b1_main \
  --set v2_test
```

### Inspect an Agent Transcript

```bash
.venv/Scripts/python -m src.orchestrator \
  logs/transcripts/<run>/<post_id>.jsonl
```

Replace `<run>` and `<post_id>` with an available
locally generated experiment identifier.

### Reproducibility Notes

- The complete original experimental suite took
  approximately 16 hours on the team's laptop.
- Runs are resumable through cached language model calls.
- The `cache/` directory is not committed to GitHub.
- Runtime is controlled by `compute_budget_hours`
  in `config.yaml`.
- Keep the laptop connected to external power when
  collecting comparable latency measurements.
- GPU performance is reduced during battery operation.
- Temperature-zero inference with parallel requests
  is not guaranteed to be bit-for-bit reproducible.
- Fresh executions may differ in a small number
  of category predictions.

---

## Repository Structure

```text
LearnedCounsel/
│
├── .streamlit/          # Local demonstration configuration
├── data/                # Dataset documentation and processing
├── figures/             # Experimental graphs and diagrams
├── prompts/             # Role-specific agent prompts
├── results/             # Saved experimental results
├── scripts/             # Experiment reproduction scripts
│
├── src/
│   ├── data.py          # Dataset preparation
│   ├── llm.py           # Ollama client and response validation
│   ├── schemas.py       # Structured outputs and case file
│   ├── agents.py        # Individual agent implementations
│   ├── orchestrator.py  # Multi-agent control flow
│   ├── baselines.py     # Five comparison systems
│   ├── evaluate.py      # Evaluation metrics
│   ├── stats.py         # Statistical analysis
│   ├── debate.py        # Agent disagreement analysis
│   ├── compare.py       # System performance comparisons
│   ├── experiments.py   # Experimental execution
│   └── figures.py       # Experimental visualization
│
├── tests/               # Automated unit tests
├── app.py               # Local Streamlit demonstration
├── config.yaml          # System and experiment settings
├── requirements.txt     # Python dependencies
├── report.pdf           # Final research report and references
└── README.md            # Project documentation
```

### Research Resources

| Resource | Description |
|---|---|
| [Final Research Report (PDF)](report.pdf) | Detailed design, methodology and experimental findings |
| [Dataset Card](data/DATA_CARD.md) | Dataset preparation and limitations |
| [Experimental Results](results/) | Recorded evaluation outputs |
| [Figures](figures/) | Experimental graphs and visualizations |
| [Agent Prompts](prompts/) | Editable instructions for individual agents |
| [Unit Tests](tests/) | Automated software testing |

---

## Lessons Learned

### 1. More Agents Do Not Guarantee Better Performance

The original architecture consumed substantially more
resources than the single-call baseline without
improving the primary classification metric.

Architectural complexity must be justified through
measurable benefits.

### 2. Routing Can Become a Bottleneck

Selective routing reduces computational requirements
but can prevent relevant specialists from examining
important categories.

This creates a trade-off between efficiency and coverage.

### 3. Agent Disagreement Can Introduce Errors

Collaborative review does not always improve predictions.
A reviewing agent can persuade another agent to withdraw
a correct classification.

The usefulness of disagreement mechanisms must therefore
be evaluated empirically.

### 4. Evidence Verification Matters

A language model can generate plausible quotations
that do not actually appear in the source text.

Programmatic verification provides a stronger safeguard
than relying exclusively on prompt instructions.

### 5. Strong Baselines Are Essential

The single-call and single-prompt baselines demonstrate
that simpler architectures can remain highly competitive.

Without strong baselines, the benefits of a complex
multi-agent system could be overstated.

### 6. Recall and Precision Must Be Considered Together

Version 2 identifies more known legal issues, but
also produces more incorrect positive predictions.

Improving one metric does not necessarily improve
the entire system.

### 7. Negative Results Are Valuable

The original hypothesis was not supported by the
main experimental results.

Investigating the reasons for this outcome led to
a more informed architectural redesign.

The project demonstrates the importance of learning
from experimental failures rather than reporting
only successful outcomes.

---

## Limitations and Future Work

### Current Limitations

- Evaluation samples are relatively small.
- Some dataset category annotations are incomplete.
- Benchmark questions may not represent every
  real-world legal aid setting.
- Most experiments use one underlying model family.
- The improved architecture requires substantially
  more computational resources.
- Higher recall is accompanied by reduced precision.
- The overall F1 improvement is not statistically
  significant.
- Urgency estimates have not been independently
  validated.
- Verified quotations do not guarantee correct
  legal interpretations.

### Future Research

Potential improvements include:

- Adaptive specialist activation.
- More efficient disagreement resolution.
- Combining single-call classification with
  deterministic evidence verification.
- Reducing token usage and inference latency.
- Evaluating different language model families.
- Larger, fully annotated evaluation datasets.
- Improved confidence calibration.
- Independent evaluation by qualified legal experts.

These are proposed future research directions,
not features claimed to have been implemented.

---

## Data, License and Privacy

### Data Attribution

The source posts come from the Learned Hands tasks
of LegalBench (Guha et al., 2023).

The Learned Hands dataset was developed through
the Stanford Legal Design Lab and Suffolk LIT Lab.

See [`data/DATA_CARD.md`](data/DATA_CARD.md)
for detailed attribution and processing information.

### License

The dataset is licensed under:

**Creative Commons Attribution-NonCommercial-ShareAlike
4.0 International (CC BY-NC-SA 4.0).**

Files in `results/` and `figures/` containing short
dataset excerpts are shared under the same license.

### Privacy

LearnedCounsel executes language model inference locally.

For a newly entered story in the demonstration,
LearnedCounsel is configured not to write that story
to its experiment cache or transcript files.

Streamlit usage statistics are disabled.

However, Ollama and the underlying operating system
have not been independently audited.

Local execution should therefore not be interpreted
as an absolute privacy guarantee.

### Responsible Use

LearnedCounsel is intended for academic research
and demonstration purposes.

Its classifications, evidence and referral notes
should not replace professional legal judgment.

---

## Conclusion

LearnedCounsel demonstrates the complete research
cycle of designing, implementing, evaluating and
optimizing a collaborative multi-agent AI system.

The original architecture did not outperform the
single-call baseline on the primary metric.

The improved architecture achieved higher recall
and strong evidence quotation validity on previously
unused data, while requiring more computational
resources and sacrificing some precision.

The central contribution of the project is an
empirical investigation of the trade-offs between:

- Agent collaboration
- Classification performance
- Evidence reliability
- Issue coverage
- Computational efficiency

Rather than assuming that more agents produce better
results, LearnedCounsel evaluates when collaboration
helps, where it fails and what it costs.

---

## Research Team

<div align="center">

### The Pennsylvania State University

**School of Electrical Engineering and Computer Science**

**CMPSC 448 — Machine Learning and Artificial Intelligence**

| Name | Project Role |
| :--- | :--- |
| **Siddharth Pendyala** | **Team Leader** |
| **Palash Doshi** | **Team Member** |

**Fall 2026**

</div>

---

## References

1. Guha et al. (2023).
   *LegalBench: A Collaboratively Built Benchmark
   for Measuring Legal Reasoning in Large Language Models.*
   [Research Paper](https://arxiv.org/abs/2308.11462)

2. Stanford Legal Design Lab and Suffolk LIT Lab.
   *Learned Hands: Legal Issue Classification.*
   [Project Website](https://learnedhands.law.stanford.edu/)

3. Yang et al. (2025).
   *Qwen3 Technical Report.*
   [Research Paper](https://arxiv.org/abs/2505.09388)

4. Wang et al. (2023).
   *Self-Consistency Improves Chain of Thought
   Reasoning in Language Models.*
   [Research Paper](https://arxiv.org/abs/2203.11171)

5. [Ollama](https://ollama.com/) —
   Local language model inference.

6. [Streamlit](https://streamlit.io/) —
   Interactive application framework.

The complete project bibliography is included in the
[final research report (PDF)](report.pdf).

### Project Name

LearnedCounsel is named after the Learned Hands dataset
(Stanford Legal Design Lab and Suffolk LIT Lab), itself
a reference to Judge Learned Hand.

It is unrelated to the commercial products Learned Hand AI
or CoCounsel.

---

<div align="center">

## ⚖️ LearnedCounsel

**Specialized Agents. Collaborative Reasoning. Verified Evidence.**

*Investigating the capabilities, limitations and
trade-offs of multi-agent artificial intelligence.*

**Penn State · CMPSC 448 · Fall 2026**

</div>
