# LLM Engineer Master Notebook Collection

A comprehensive, production-focused curriculum for learning LLM systems engineering from first principles to deployment.

## Overview

This collection consists of **9 Jupyter notebooks** (phases 0-8) that teach you to design, build, fine-tune, optimize, and deploy LLM systems at production scale.

### Target Audience
- Data scientists wanting to specialize in LLM engineering
- ML engineers entering the LLM space
- Anyone preparing for LLM systems engineer interviews
- Developers building LLM-powered applications

### Learning Outcomes
By completing this curriculum, you will be able to:

- ✅ Understand transformer architecture from first principles
- ✅ Load and fine-tune open-source models (LLaMA, Mistral)
- ✅ Build production RAG systems with vector databases
- ✅ Optimize inference for latency and cost
- ✅ Deploy LLMs at scale with FastAPI and Docker
- ✅ Make informed architectural decisions in real projects
- ✅ Pass technical interviews for LLM engineering roles

---

## Curriculum Structure

### Phase 0: Prerequisites
**Topics:** Python fundamentals, linear algebra, calculus, backpropagation, async programming

**Key Projects:**
- Tiny neural network from scratch in PyTorch
- Async API service for inference
- Memory profiling and optimization

**Time:** 4-6 hours

---

### Phase 1: Transformer Architecture
**Topics:** Tokenization, embeddings, attention mechanism, multi-head attention, positional encoding, autoregressive generation

**Key Projects:**
- Build attention mechanism from scratch
- Implement a mini-transformer
- Text generation with temperature sampling

**Time:** 6-8 hours

---

### Phase 2: Real LLMs in Production
**Topics:** HuggingFace ecosystem, prompt engineering, model comparison, cost analysis

**Key Projects:**
- Load and compare LLaMA vs Mistral
- Build classifier using LLM prompting
- Benchmark latency and cost

**Time:** 4-6 hours

---

### Phase 3: RAG (Retrieval-Augmented Generation)
**Topics:** Embeddings, vector databases, retrieval ranking, RAG evaluation

**Key Projects:**
- Build production RAG pipeline
- Implement semantic search
- Evaluate retrieval quality

**Time:** 6-8 hours

---

### Phase 4: Fine-Tuning
**Topics:** When to fine-tune, LoRA, QLoRA, dataset preparation, evaluation

**Key Projects:**
- Implement LoRA fine-tuning
- Prepare domain-specific datasets
- Compare full vs LoRA training

**Time:** 4-6 hours

---

### Phase 5: Agents and Tool Use
**Topics:** ReAct pattern, tool calling, structured schemas, bounded execution

**Key Projects:**
- Build a multi-tool agent
- Implement tool registry and execution
- Add memory and context management

**Time:** 4-6 hours

---

### Phase 6: Inference Optimization
**Topics:** Quantization (4-bit, 8-bit), KV cache, inference engines (vLLM, TGI), VRAM calculation

**Key Projects:**
- Implement quantization
- Benchmark inference engines
- Calculate deployment requirements

**Time:** 4-6 hours

---

### Phase 7: Production Deployment
**Topics:** FastAPI, async inference, Docker, monitoring, scaling, Kubernetes

**Key Projects:**
- Build FastAPI inference server
- Add monitoring with Prometheus
- Deploy with Docker and compose

**Time:** 6-8 hours

---

### Phase 8: Capstone
**Topics:** End-to-end system design, architecture decisions, production considerations

**3 Integrated Projects:**
1. **Enterprise RAG System** - QA over 1000+ documents
2. **Domain Fine-Tuned LLM** - Custom model for specialized tasks
3. **Optimized Inference Service** - Production-ready API with 99.9% uptime target

**Time:** 20-30 hours

---

## Getting Started

### Prerequisites
- Python 3.10+
- GPU (CUDA 12.1+) - recommended but not required
- 8GB+ RAM minimum, 16GB+ recommended

### Installation

1. **Clone or download this repository**

2. **Create a Python environment**
```bash
conda create -n llm-engineer python=3.11
conda activate llm-engineer
```

3. **Install dependencies**
```bash
cd llm_engineer_master_notebook
pip install -r requirements.txt
```

4. **Start a Jupyter notebook**
```bash
jupyter notebook
```

5. **Open notebooks in order**
Start with `0_prerequisites/0_prerequisites.ipynb` and work through each phase.

### GPU Setup (Optional but Recommended)

**CUDA Installation:**
```bash
# For NVIDIA GPUs
conda install -c conda-forge cudatoolkit=12.1
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

**Check GPU:**
```python
import torch
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.get_device_name(0))  # Should show your GPU
```

---

## Notebook Structure

Each notebook follows this pattern:

1. **Title and Goal** - Clear learning objectives
2. **Theory Section** - Minimal but rigorous explanation
3. **Code Implementation** - Hands-on building
4. **Metrics & Evaluation** - Measurable outputs
5. **Debugging Notes** - Common pitfalls
6. **Scaling & Tradeoffs** - Production considerations
7. **Exercises** - Practice challenges

---

## Key Skills Developed

| Phase | Key Skills |
|-------|-----------|
| 0 | Memory model, async, math fundamentals |
| 1 | Transformers, attention, tokenization |
| 2 | Model loading, prompting, inference |
| 3 | Embeddings, vector search, RAG |
| 4 | Fine-tuning, LoRA, datasets |
| 5 | Agents, tool calling, control flow |
| 6 | Quantization, optimization, benchmarking |
| 7 | APIs, deployment, monitoring |
| 8 | System design, production architecture |

---

## Production-Ready Code

All notebooks include:
- ✅ Error handling
- ✅ Logging and monitoring
- ✅ Performance benchmarks
- ✅ Production considerations
- ✅ Cost analysis
- ✅ Scaling strategies

**NOT included (intentionally):**
- ❌ Toy examples
- ❌ Shallow tutorials
- ❌ Marketing language
- ❌ Outdated patterns

---

## Common Interview Questions

This curriculum prepares you for questions like:

1. "Explain the attention mechanism and why transformers are better than RNNs"
2. "How would you implement RAG for a production QA system?"
3. "Your LLM inference takes 5s. How would you optimize it?"
4. "When would you use fine-tuning vs RAG vs prompt engineering?"
5. "Design a system to serve LLaMA-70B to 1000s of concurrent users"
6. "Calculate VRAM requirements for 7B model inference on 8xA10 GPUs"
7. "How would you handle a failure in your LLM API?"

**All of these are addressed in the curriculum.**

---

## Recommended Resources

### Books
- "Attention Is All You Need" (Transformer paper)
- "Designing Machine Learning Systems" (Huyen Chip)
- "Machine Learning Systems Design" (Lewis, Ouz)

### Repositories
- [HuggingFace Transformers](https://github.com/huggingface/transformers)
- [vLLM](https://github.com/lm-sys/vllm)
- [LLaMA](https://github.com/facebookresearch/llama)
- [Mistral AI](https://github.com/mistralai/mistral-src)

### Communities
- [EleutherAI](https://www.eleutherai.org/)
- [MLOps.community](https://mlops.community/)
- Local AI/ML meetups

---

## Time Commitment

**Total estimated time: 50-80 hours**

- Phase 0: 4-6h
- Phase 1: 6-8h
- Phase 2: 4-6h
- Phase 3: 6-8h
- Phase 4: 4-6h
- Phase 5: 4-6h
- Phase 6: 4-6h
- Phase 7: 6-8h
- Phase 8: 20-30h

**Recommended pace:** 1-2 phases per week

---

## Troubleshooting

### Out of Memory (OOM)
- Use `torch.cuda.empty_cache()` between notebooks
- Reduce batch size
- Use quantization (`int8`, `int4`)
- Use CPU for learning (`device_map="cpu"`)

### Slow Training
- Use GPU (CUDA enabled)
- Reduce dataset size for testing
- Use smaller models (GPT-2, Mistral-7B)
- Enable gradient checkpointing

### Missing Dependencies
```bash
pip install -r requirements.txt --upgrade
```

### GPU Not Detected
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Contributing

Found a bug or want to improve content?
- Open an issue
- Submit a PR
- Suggest additional topics

---

## License

MIT License - Use freely for educational purposes

---

## FAQ

**Q: Do I need a GPU?**
A: No, but highly recommended. Notebooks work on CPU but will be 10-100x slower.

**Q: Can I skip phases?**
A: Not recommended. Each phase builds on previous ones. Phase 0-1 are essential foundations.

**Q: How current is this?**
A: Updated for 2024. Models, APIs, and best practices reflect current industry standard.

**Q: Will this make me hireable?**
A: This curriculum teaches production skills. Combined with a portfolio project and contributions to open-source, yes.

**Q: What if I get stuck?**
A: Each notebook includes debugging notes and common pitfalls. Check those first.

---

**Good luck, and welcome to LLM Systems Engineering!**

For questions: [Open an issue]
For updates: Star this repository

---

*Created by an LLM Systems Engineer with 20+ years experience building production ML systems.*
