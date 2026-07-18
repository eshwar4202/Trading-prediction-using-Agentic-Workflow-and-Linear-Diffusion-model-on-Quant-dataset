# Trading Prediction using Agentic Workflow and Linear Diffusion Model on Quant Dataset

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange)

> An end-to-end university project that combines a conditional Linear Diffusion Model, Retrieval-Augmented Generation (RAG), and an LLM-based trading agent to generate explainable trading recommendations for AAPL using historical Yahoo Finance data.

---

# Overview

This project explores how generative AI and probabilistic forecasting can be integrated into an automated decision-making pipeline for financial markets.

Instead of relying solely on deterministic price prediction, the system first models **multiple plausible future return trajectories** using a conditional Linear Diffusion Model. These predictions are converted into a probabilistic view of future market behavior and combined with technical indicators through a Retrieval-Augmented Generation (RAG) pipeline. An LLM-powered trading agent then produces structured trading recommendations, which are validated by safety and verification modules before evaluation through a backtesting pipeline.

The implementation is provided as a Jupyter Notebook and demonstrates the complete workflow from data acquisition to trading evaluation.

---

# Motivation

Traditional trading systems often separate prediction, reasoning, and risk management into independent components. This project investigates an integrated agentic workflow where:

- A probabilistic forecasting model estimates future market behavior.
- Retrieved market context improves reasoning.
- An LLM explains and recommends trading actions.
- Safety rules validate decisions before execution.

The objective is to study how generative AI techniques can augment quantitative trading pipelines while maintaining interpretable decision-making.

---

# Features

| Feature | Description |
|----------|-------------|
| Conditional Linear Diffusion Model | Predicts multiple future return trajectories |
| Probabilistic Forecasting | Converts generated trajectories into probability distributions |
| Retrieval-Augmented Generation | Supplies market context using computed indicators |
| Technical Indicators | Uses MACD, Bollinger Bands and market statistics |
| LLM Trading Agent | Generates structured BUY / HOLD / SELL recommendations |
| Safety Module | Validates recommendations against predefined constraints |
| Critic & Verification | Performs consistency and fact validation |
| Backtesting | Evaluates generated trading decisions |
| Yahoo Finance Integration | Downloads historical AAPL market data |
| PyTorch Implementation | End-to-end deep learning implementation |

---

# System Architecture

```mermaid
flowchart LR

A[Yahoo Finance Data]
-->B[Feature Engineering]

B-->C[Conditional Linear Diffusion Model]

C-->D[Future Return Samples]

D-->E[Probability Distribution]

B-->F[RAG Context]

E-->G[Prompt Construction]

F-->G

G-->H[LLM Trading Agent]

H-->I[Critic & Verification]

I-->J[Safety Module]

J-->K[Trade Recommendation]

K-->L[Backtesting & Evaluation]
```

---

# Workflow

```mermaid
sequenceDiagram

participant Data
participant Diffusion
participant RAG
participant LLM
participant Safety
participant Evaluation

Data->>Diffusion: Historical Market Data
Diffusion->>RAG: Forecast Distribution
RAG->>LLM: Technical Context
LLM->>Safety: Trading Recommendation
Safety->>Evaluation: Validated Decision
Evaluation-->>User: Trading Metrics
```

---

# Technology Stack

| Layer | Technology |
|------|------------|
| Programming Language | Python |
| Notebook | Jupyter |
| Deep Learning | PyTorch |
| Financial Data | Yahoo Finance |
| LLM | Groq API (with fallback implementation) |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Visualization | Matplotlib |
| Evaluation | Custom Backtesting |

---

# Repository Structure

```text
.
├── TAD.ipynb
├── README.md
└── LICENSE
```

---

# Installation

```bash
git clone <repository-url>

cd Trading-prediction-using-Agentic-Workflow-and-Linear-Diffusion-model-on-Quant-dataset

pip install torch pandas numpy matplotlib yfinance groq
```

Launch:

```bash
jupyter notebook
```

Open:

```
TAD.ipynb
```

---

# Usage

1. Download historical AAPL market data.
2. Compute technical indicators.
3. Train the conditional diffusion model.
4. Generate multiple future return trajectories.
5. Build market context through RAG.
6. Generate a structured trading recommendation with the LLM.
7. Validate using critic and safety modules.
8. Backtest the resulting strategy.

---

# Trading Pipeline

1. **Market Data Acquisition** – Historical AAPL prices are retrieved from Yahoo Finance.
2. **Feature Engineering** – Technical indicators such as MACD and Bollinger Bands are calculated.
3. **Diffusion Forecasting** – A conditional linear diffusion model generates multiple future return trajectories.
4. **Probability Estimation** – Sampled trajectories form a probabilistic market outlook.
5. **Context Retrieval** – Relevant indicators and statistics are assembled for prompting.
6. **Agentic Reasoning** – The LLM produces structured trade recommendations and execution guidance.
7. **Safety Validation** – Risk constraints and verification modules inspect the recommendation.
8. **Evaluation** – The validated strategy is backtested and summarized.

---

# Design Decisions

- Diffusion modeling is used instead of deterministic forecasting to capture uncertainty.
- Retrieval-Augmented Generation grounds LLM responses using computed market information.
- Safety validation separates reasoning from execution.
- Modular notebook cells isolate data processing, forecasting, reasoning, and evaluation.

---

# Results

The notebook demonstrates an end-to-end backtesting workflow on historical **AAPL** data.

Reported notebook outputs include:

- Final portfolio equity after backtesting
- Annualized Sharpe Ratio
- Maximum Drawdown
- Structured JSON trading reports
- Trading recommendations with safety validation

These values correspond to the experimental notebook configuration and should not be interpreted as production trading performance.

---

# Limitations

- Evaluated only on AAPL historical data.
- Implemented as a notebook rather than a production package.
- Limited hyperparameter exploration.
- No live market execution.
- No transaction cost or slippage modelling beyond the implemented evaluation pipeline.

---

# Future Work

- Multi-asset support
- Reinforcement learning based portfolio optimization
- Real-time market streaming
- Production API deployment
- Comprehensive experiment tracking
- Expanded benchmark comparisons

---

# Contributing

Contributions are welcome through pull requests. Please ensure changes are documented and maintain code readability.

---

# License

This project is licensed under the MIT License.

---

# Acknowledgements

- Yahoo Finance
- PyTorch
- Groq API
- Jupyter Notebook
