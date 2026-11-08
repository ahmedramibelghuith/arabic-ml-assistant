# Arabic ML Assistant

A local Arabic QA baseline with traceable data preparation, BM25 retrieval, an Ollama backend, a local REST API, optional training, and held-out evaluation.

The original experiments are retained as historical data. **No model winner or validated chatbot accuracy is currently established.** Imported translations and synthetic answers need Arabic-speaking human review.

## Run the offline baseline

Python 3.10+ is required. The baseline uses only the standard library; it does not download models or call paid services.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m arabic_ml prepare
python -m unittest discover -s tests -v
python -m arabic_ml ask --allow-unreviewed --extractive 'ما هو التعلم الآلي؟'
```

`--extractive` returns a retrieved passage directly. This verifies the pipeline; it is not generative-model evaluation. `--allow-unreviewed` is an explicit experimental override. Without it, only records with `review_status: approved` are eligible.

## Generate answers with Ollama

Install Ollama, start its service, and pull a base model:

```bash
ollama pull llama3.2
python -m arabic_ml ask --allow-unreviewed --model llama3.2 'ما هو التعلم الآلي؟'
```

To compare the historical Mistral configuration, use `ollama pull mistral:7b` and `--model mistral:7b`. Hardware requirements depend on the model. Set `OLLAMA_BASE_URL` to override `http://localhost:11434`.

Only a few retrieved passages are supplied to the model. Answers include numbered source passages and source URLs. Citation numbering is not proof of factual support; inspect the passages. No lexical match produces an explicit abstention. A lexical match alone does not guarantee relevance.

The small files under `Models_ollama/ModelFiles/` configure inference; they do not fine-tune weights. They are optional:

```bash
ollama create arabic-ml-llama -f 'Models_ollama/ModelFiles/Modelfile llama3.2/Modelfile'
```

## Local API

```bash
python -m arabic_ml serve --allow-unreviewed --extractive
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"ما هو التعلم الآلي؟"}'
```

Remove `--extractive` for Ollama generation. The development server binds to localhost. It is not a public production deployment.

## Data and review

```bash
python -m arabic_ml prepare --output data/processed
```

Preparation preserves the original inputs and creates:

- `corpus.jsonl`: generative records with source URL, original row, group, split, and review status.
- `train.jsonl`, `validation.jsonl`, `test.jsonl`: deterministic source-question splits; variants never cross splits.
- `quarantine.jsonl`: empty or unmatched examples.
- `audit.json`: counts and historical SQuAD span failures.
- `review.jsonl`: a review template for original translations.

The current import has 145 original groups, 632 nonempty records, and 74 quarantined empty generated answers. These are counts, not quality claims. Existing translations may already be incomplete; preparation cannot recover missing information.

Read [the data review guide](docs/DATA_REVIEW.md) before training or interpreting scores. Re-running preparation regenerates unreviewed files: keep approved copies in a separate directory. Existing JSON files that resemble SQuAD are **generative historical artifacts**, not valid extractive training sets.

## Evaluation

Start with an offline pipeline check:

```bash
python -m arabic_ml evaluate --allow-unreviewed --extractive --output runs/smoke
```

For a meaningful benchmark, supply reviewed, independent references and approved retrieval data:

```bash
python -m arabic_ml evaluate --corpus data/reviewed/train.jsonl \
  --test data/reviewed/test.jsonl --model llama3.2 --output runs/llama
python -m arabic_ml evaluate --corpus data/reviewed/train.jsonl \
  --test data/reviewed/test.jsonl --model mistral:7b --output runs/mistral
```

The evaluator rejects overlapping source groups and writes predictions, passages, latency, model runtime details, decoding settings, input hashes, Arabic-aware token F1 and ROUGE-L. Review prediction fields for factuality, clarity, terminology and unsupported claims. Lexical overlap is not factual correctness. There is no custom weighted score or automatic best-model claim.

## Training: from setup to a saved model

Run commands from the repository root. Training downloads Hugging Face weights and can take substantial time. The offline baseline above does not require training.

### 1. Install the ML environment

Use a separate Python 3.11 virtual environment. The baseline also supports Python 3.10, but the ML dependency set is documented for 3.11.

```bash
python3.11 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ml.txt
python -c "import torch, transformers; print('PyTorch:', torch.__version__); print('Transformers:', transformers.__version__); print('CUDA:', torch.cuda.is_available())"
```

On Windows PowerShell, activate with `.venv-ml\Scripts\Activate.ps1`. Install Python's venv/pip components first if environment creation fails. CPU training is possible but slow; GPU availability and model memory must be checked on your machine. These pinned dependencies and full model training have not yet been validated end to end in this workspace.

### 2. Prepare and review the data

```bash
python -m arabic_ml prepare --output data/processed
python -c "from pathlib import Path; import shutil; p=Path('data/reviewed'); assert not p.exists(), 'Reviewed directory exists; do not overwrite it'; shutil.copytree('data/processed', p)"
```

Follow [the review procedure](docs/DATA_REVIEW.md). Edit the copied `train.jsonl`, `validation.jsonl`, and `test.jsonl`, correct mistranslations/incomplete answers, and set `review_status` to `approved` on each reviewed record. Do not simply approve the entire dataset. Keep `group_id` and `split` unchanged so variants cannot leak across splits. Hold test questions out of training, augmentation and retrieval sources.

A generative record has this shape (example only):

```json
{"id":"example-translation","group_id":"example","split":"train","question":"ما هو التعلم الخاضع للإشراف؟","answer":"هو تدريب نموذج باستخدام بيانات معلّمة.","context":"هو تدريب نموذج باستخدام بيانات معلّمة.","kind":"translation","review_status":"approved","source":"https://www.mygreatlearning.com/blog/machine-learning-interview-questions/"}
```

The train/validation files must both be nonempty, approved, and have disjoint groups. `--allow-unreviewed` permits exploratory training on `data/processed`; resulting outputs are not validated model results.

### 3. Train Arabic T5

```bash
python -m arabic_ml.training --kind seq2seq \
  --directory data/reviewed --output artifacts/t5 --epochs 3
```

Defaults: `bakrianoo/t5-arabic-small`, seed 42, learning rate `3e-5`, batch size 1, gradient accumulation 4, maximum input/target length 512 tokens. Inputs use the prefix `سؤال: `. Padding is ignored in the loss. Examples exceeding the token budget fail explicitly; shorten or chunk them while keeping their source group/split.

The trainer evaluates validation loss each epoch, keeps up to two checkpoints, reloads the best by validation loss, and saves model weights, tokenizer, and `training_metadata.json` in `artifacts/t5`. Lower validation loss alone does not establish factual answer quality.

### 4. Generate with the saved T5 checkpoint

```bash
python - <<'PYCODE'
from arabic_ml.training import generate
print(generate("ما هو التعلم الآلي؟", checkpoint="artifacts/t5", kind="seq2seq"))
PYCODE
```

This loads your saved directory and applies the same training prefix. Do not reload the original Hugging Face model when testing fine-tuning. The helper currently runs on CPU; training uses hardware selected by Transformers.

### 5. Optional AraGPT2 training

```bash
python -m arabic_ml.training --kind causal \
  --directory data/reviewed --output artifacts/aragpt2 --epochs 3
python - <<'PYCODE'
from arabic_ml.training import generate
print(generate("ما الفرق بين السببية والارتباط؟", checkpoint="artifacts/aragpt2", kind="causal"))
PYCODE
```

The default checkpoint is `aubmindlab/aragpt2-medium`. Training includes the answer plus EOS; prompt and padding labels are masked. The combined prompt/answer must fit 512 tokens. `--model-name` selects another compatible base checkpoint, but does not automatically apply that checkpoint's conversational template or guarantee it fits memory. Large-model experiments should use a separate output directory.

### 6. Optional AraBERT extractive QA

AraBERT selects an answer from supplied context; it cannot answer without a relevant context. Create separate `data/extractive/train.jsonl` and `validation.jsonl` with reviewed, disjoint source groups. Each row must contain a genuine exact answer span:

```json
{"id":"extractive-example","group_id":"extractive-example","question":"ما نوع البيانات المستخدمة؟","context":"بيانات معلّمة","answers":{"text":["بيانات معلّمة"],"answer_start":[0]},"review_status":"approved"}
```

Annotate independent examples in each split. Character offsets are converted to token positions with overflow windows. The historical generated SQuAD-like files cannot be used for this training task.

```bash
python -m arabic_ml.training --kind qa \
  --directory data/extractive --output artifacts/arabert --epochs 3
python - <<'PYCODE'
from transformers import pipeline
qa = pipeline("question-answering", model="artifacts/arabert", tokenizer="artifacts/arabert")
print(qa(question="ما نوع البيانات المستخدمة؟", context="التعلم الخاضع للإشراف يستخدم بيانات معلّمة."))
PYCODE
```

### 7. Evaluate after training

Training monitors validation loss. For model quality, generate answers to the untouched reviewed test questions, save the question/reference/prediction together, and review factuality, clarity, terminology, unsupported claims and abstention. The provided `token_f1` and `rouge_l` functions are Arabic-aware lexical diagnostics only.

A saved-checkpoint check on one held-out example:

```bash
python - <<'PYCODE'
from arabic_ml.data import read_jsonl
from arabic_ml.training import generate
from arabic_ml.text import token_f1, rouge_l
case = read_jsonl("data/reviewed/test.jsonl")[0]
answer = generate(case["question"], checkpoint="artifacts/t5", kind="seq2seq")
print({"question": case["question"], "reference": case["answer"], "prediction": answer,
       "token_f1": token_f1(answer, case["answer"]), "rouge_l": rouge_l(answer, case["answer"])})
PYCODE
```

This single example is a smoke check, not a benchmark. The `python -m arabic_ml evaluate` command described above evaluates the retrieval/Ollama backend; it does **not** load Hugging Face training checkpoints. Saved Hugging Face weights cannot be used by `ollama create` directly without a separate compatible export workflow.

### Common training problems

| Symptom | Action |
| --- | --- |
| `No module named ...` | Activate `.venv-ml` and install `requirements-ml.txt` with that environment's Python. |
| Review gate rejects data | Review records in the actual split files; editing `review.jsonl` alone does not approve training data. |
| Groups overlap | Correct the grouping/splits before training; do not bypass the leakage check. |
| Example exceeds token budget | Shorten/chunk the example without moving its variants into another split. |
| Invalid extractive span | Annotate an exact substring and its character offset; rewritten answers are generative data. |
| CUDA out of memory | Use the small T5 baseline, close other GPU jobs, or train on a machine with more memory. Batch size is already 1. |
| Missing model directory | Finish training and pass the saved output directory to `generate`. |

## Optional fresh scraping, translation and augmentation

Existing data can be used without scraping or paid API calls. To collect new source material:

```bash
python -m pip install -r requirements-scraping.txt
python -m arabic_ml.scrape artifacts/greatlearning_ml_questions.csv
```

The cleaning notebook reads `Scraping/greatlearning_ml_questions.csv` by default. Point its `source` at `artifacts/greatlearning_ml_questions.csv` to clean a new scrape. It preserves technical punctuation and writes `artifacts/cleaned_ml_questions.csv`. Run it in a Jupyter environment with this repository accessible; Jupyter itself is not installed by the ML requirements file. Then translate and import:

```bash
python -m arabic_ml.translate artifacts/cleaned_ml_questions.csv artifacts/translated.csv
python -m arabic_ml prepare --translations artifacts/translated.csv \
  --originals artifacts/cleaned_ml_questions.csv --output data/new-translations
```

Translation chunks long input and rejects output without EOS instead of silently capping answers at 50 tokens. Custom imports skip historical generated variants and verify alignment when the CSV includes original questions. Review new translations before training.

For Gemini augmentation, export a **new, unexposed** `GEMINI_API_KEY` and your accessible `GEMINI_MODEL` externally, then run the augmentation notebook or:

```bash
python - <<'PYCODE'
from arabic_ml.augment import augment
augment("data/reviewed/train.jsonl", "artifacts/gemini_variants.jsonl")
PYCODE
```

Only training records are accepted. Outputs remain unreviewed, inherit their source group/split, and are not merged into training automatically. Review each variant before adding it to the reviewed training file. Calls may incur API charges. This generates data; it does not fine-tune Gemini.

## Security and limitations

Embedded credentials and saved notebook outputs were removed from working files. **Previously committed credentials must still be revoked by their owner.** Local Git history has been rewritten and scanned. Cached GitHub copies, other clones and revocation still require separate verification; see [security cleanup](docs/SECURITY.md). Never commit `.env` files or notebook outputs containing secrets.

The baseline has offline regression tests and CI. Real model quality, dialect coverage, source correctness, and training performance require separate validation on suitable hardware. The small source dataset is insufficient to establish broad Arabic ML expertise.

## Project origins

Source collection used Turing and MyGreatLearning; original datasets, screenshots and media remain in their existing folders. This repository does not establish redistribution permission for scraped source material. See [implementation notes](docs/IMPLEMENTATION.md) for the corrected experiment design.
