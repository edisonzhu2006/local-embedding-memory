# Open-source VLMs in RAVEN robot memory

![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![FAISS](https://img.shields.io/badge/memory-FAISS-4b8bbe)
![Ollama](https://img.shields.io/badge/VLMs-Ollama-black)

An evaluation of locally served, open-source vision-language models (Gemma,
Qwen-VL) as the reasoning agent in RAVEN, a retrieval memory for robots. The
robot's camera frames are embedded and stored with their position and time; a
VLM answers questions about the trajectory by calling retrieval tools over
that memory. The question here is where along a difficulty scale the VLM stops
being optional, compared with plain embedding retrieval.

Princeton ECE independent work by Edison Zhu, advised by Prof. Dhruv Shah and
mentored by Yixun Hu (a RAVEN co-author). The base system is RAVEN
(Hu et al., RSS 2026); this repo holds the evaluation harness, the configs and
question suite added for it, and the write-ups.

- **Report:** [paper/IW_PAPER_FINAL.md](paper/IW_PAPER_FINAL.md) (independent work paper), [paper/299_final_report.pdf](paper/299_final_report.pdf) (ECE 299 report)
- **Poster:** [paper/ece299_poster.pptx](paper/ece299_poster.pptx), LaTeX source in [paper/poster.tex](paper/poster.tex)
- **Base system:** [paper/RAVEN_RSS2026.pdf](paper/RAVEN_RSS2026.pdf)

<p align="center">
  <img src="figures/raven_system.png" alt="RAVEN: frames are embedded with position and time into a memory database; a VLM answers questions by calling time, position and text retrieval tools" width="75%" />
</p>

## What it does

- **Builds a memory** of a Habitat simulator trajectory from the DARPA TIAMAT
  harness: each frame is embedded (QQMM-embed-v2, CLIP, SigLIP or DINOv3) and
  stored in FAISS with its pose and timestamp.
- **Runs open VLMs as the agent** through Ollama: Gemma 3 (1B to 27B),
  Gemma 4 (26B, 31B), Qwen2.5-VL (3B, 32B) and Qwen3-VL 32B. Closed models
  (GPT, Gemini via Google's API) are also supported.
- **Compares against an embedder-only baseline** that answers with the top
  retrieved frame and no VLM.
- **Uses a five-level question suite** written for one scene:
  L1 direct ("Where is the purple chair?"), L2 indirect ("Where can I sit down
  comfortably?"), L3 spatial, L4 multi-step, L5 negation ("Find a chair that is
  NOT in the kitchen"). See [test_questions_smoke.md](test_questions_smoke.md).
- **Diagnoses failures** by reading the agent's tool calls and retrieved frames
  per question, using the codes in [taxonomy/FAILURE_MODES.md](taxonomy/FAILURE_MODES.md).

## Results

19 graded questions, one Habitat trajectory, top-5 retrieval. A question counts
as correct when the right frame is in the retrieved set (retrieval-level
accuracy, as in the paper). From [paper/IW_PAPER_FINAL.md](paper/IW_PAPER_FINAL.md), sections 4.1 to 4.3.

| setup | correct | GPU memory |
|---|---|---|
| QQMM-embed-v2, embedder only | 7 / 19 | |
| Gemma 4 31B + QQMM | 15 / 19 | about 17.4 GB |
| Gemma 3 27B + QQMM | 13 / 19 | 25.0 GB |
| Qwen2.5-VL 32B + QQMM | 13 / 19 | 46.2 GB |
| Qwen3-VL 32B + QQMM | 12 / 19 | 39.6 GB |

- The four embedders tested (768 to 3584 dimensions) all land at 5 to 7 of 19.
  A bigger embedder adds little; the agent adds 42 points on the same retriever.
- The agent's gain is on spatial, multi-step and negation questions (L3 to L5).
  On direct questions (L1) the embedder alone does about as well.
- When the agent must also give the exact position, Gemma 4 31B gets 2 of 17
  within 2 m. Most misses come from the answer step, not from reasoning: the
  agent repeats the same query, answers in prose without coordinates, or
  reports a position offset from the right frame.
- Only 1 of 19 questions led the agent to use the time retriever on its own;
  the position and time tools are rarely used.

<p align="center">
  <img src="figures/chart_lift.png" alt="Per-level accuracy of the QQMM embedder alone and four VLM agents on the same retriever" width="85%" />
</p>

## Quick start

Full environment setup, version pins, Ollama install and cluster notes are in
[SETUP.md](SETUP.md). In short:

```bash
conda create -n remembr_cluster python=3.10 -y
conda activate remembr_cluster
pip install langchain==0.3.27 langchain-core==0.3.83 langgraph==0.3.34 \
  transformers==4.44.2 "tokenizers>=0.19,<0.20" accelerate==0.34.2 \
  langchain-ollama langchain-openai langchain-google-genai langchain-community \
  langchain-huggingface open-clip-torch torch torchvision faiss-cpu \
  qwen-vl-utils "numpy<2.0"
```

The trajectory frames (`extracted_videos/`) are not in the repo. The per-frame
poses are in `position_data_habitat_smoke_v2.csv`. Convert the frames to the
JSON format the harness reads:

```bash
python remembr_static_convertion_vlm.py \
  --data_root ./extracted_videos --out_dir ./extracted_videos/smoke_v2 \
  --splits smoke_full --no-auto-discover --fallback_index_time \
  --position_csv ./position_data_habitat_smoke_v2.csv
```

## Usage

### Embedder-only baseline

```bash
python remembr_static_eval_vlm.py \
  --model "embedder_only+none+hf+youzexue/QQMM-embed-v2+0+3584" \
  --input_folder ./extracted_videos/smoke_v2 \
  --qa_file ./test_questions_smoke_qa.json \
  --caption_file ./extracted_videos/smoke_v2/frames.json \
  --out_dir ./outputs/smoke_v2/embedder_only_results \
  --memory_backend faiss --top_k 5 --device cuda
```

The CLIP and SigLIP baselines run through `run_custom_eval.py`:

```bash
python run_custom_eval.py --models vitl14 vith14 siglip384
```

### RAVEN agent (needs `ollama serve` running)

```bash
python remembr_static_eval_vlm.py \
  --model "remembr+gemma4:31b+hf+youzexue/QQMM-embed-v2+0+3584" \
  --input_folder ./extracted_videos/smoke_v2 \
  --qa_file ./test_questions_smoke_qa.json \
  --caption_file ./extracted_videos/smoke_v2/frames.json \
  --out_dir ./outputs/smoke_v2/raven_results \
  --input_prompt_folder prompts/irs_vlm_prompts \
  --memory_backend faiss --top_k 5 --device cuda:1 \
  --add_score_info --debug
```

With a Hugging Face embedder the `--model` string is
`framework+llm+hf+model_id+layer+dim`. Swap the
LLM for any Ollama tag (`gemma3:27b`, `qwen2.5vl:32b-q4_K_M`,
`qwen3-vl:32b-instruct-q4_K_M`, ...); the tags used are listed in
[`cfgs/vlms/`](cfgs/vlms/). For an OpenCLIP embedder use the `oc` backend,
e.g. `remembr+gemma3:27b+oc+ViT-H-14+laion2b_s32b_b79k+1024`.

| key | used for |
|---|---|
| `OPENAI_API_KEY` | GPT models |
| `GOOGLE_APPLICATION_CREDENTIALS` | Gemini models |
| `SEED_API_KEY` | Seed online embedder |

## Layout

| path | what |
|---|---|
| [`remembr/`](remembr/) | agents, embedders, FAISS and Milvus memory, retrieval tools, prompt sets |
| [`qqmm/`](qqmm/) | QQMM navigation embedder model code |
| [`cfgs/`](cfgs/), [`configs/`](configs/) | agent, embedder, VLM and dataset configs |
| `remembr_static_eval_vlm.py` | main evaluation harness |
| `remembr_static_convertion_vlm.py` | converts frames and poses into `frames.json` / `qa.json` |
| `run_custom_eval.py` | embedder-only baselines for CLIP and SigLIP |
| `generate_trial_frames.py` | copies the frames an eval run retrieved into a folder for review |
| `test_questions_smoke.md`, `test_questions_smoke_qa.json` | the L1 to L5 question suite and its ground-truth positions |
| `position_data_habitat_*.csv` | per-frame poses for the Habitat trajectories |
| [`taxonomy/`](taxonomy/) | failure-mode codes used in the per-question reviews |
| [`figures/`](figures/) | paper and poster figures with the scripts that draw them |
| [`paper/`](paper/) | independent work paper, ECE 299 report and poster, RAVEN paper |

## Citation

The base system:

```bibtex
@inproceedings{hu2026raven,
  title     = {RAVEN: Long-Horizon Reasoning and Navigation with a Visuo-Spatial-Temporal Memory},
  author    = {Hu, Yixun and Zheng, Zifeng and Zha, Lehong and Xing, Chuan and Singh, Rajat and Hossain, Owais and Loquercio, Antonio and Shah, Dhruv},
  booktitle = {Robotics: Science and Systems},
  year      = {2026}
}
```
