# RAG Insight — RAG Evaluation Suite

An AI-powered evaluation platform designed to analyze and benchmark Retrieval-Augmented Generation (RAG) systems.

Developed by **Ahmad Muntaja Zubair** as Internship Project 02 at **AgenticX**.

## Features

- Automated evaluation with a 50-question benchmark dataset
- Answer keyword accuracy
- Retrieval precision, recall and F1 score
- Source citation evaluation
- Abstention and unsupported-answer risk analysis
- Response latency measurement
- Interactive analytics dashboard
- Browser-based live AI evaluation
- Side-by-side evaluation report comparison
- JSON and CSV report export
- Dark and light themes
- Responsive user interface

## Technologies

- Python
- JavaScript
- HTML5 and CSS3
- Ollama
- Qwen 2.5
- Nomic Embed Text
- WebLLM
- Transformers.js
- Chart.js
- GitHub Pages

## Local Evaluation

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the required Ollama models:

```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

Run the evaluation:

```bash
python -m evaluation.evaluate
```

Launch the dashboard:

```bash
python -m http.server 5500 --directory docs
```

Open http://localhost:5500 in your browser.

## Browser Evaluation

The browser-based evaluation engine runs without a Python backend or paid API keys. Live evaluation requires a compatible WebGPU device and an initial model download.

Saved evaluation reports can be viewed without initializing the AI models.

## Evaluation Methodology

The system evaluates answer keywords, source retrieval, citation matching, abstention behavior and response latency.

These metrics are automated indicators rather than definitive measures of factual correctness. Comparisons between different RAG engines may be influenced by their models, retrieval configurations and hardware.

## Developer

**Ahmad Muntaja Zubair**

Bachelor's in Artificial Intelligence

AI Internship — AgenticX

## Acknowledgments

Grateful to AgenticX for providing the opportunity to explore practical AI engineering and RAG evaluation.