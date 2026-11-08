# Implementation and validation

The repository now has a standard-library baseline in `arabic_ml`, optional pinned ML/scraping environments, notebook wrappers around shared code, and offline CI. Original data files are preserved for provenance. Historic scores are withdrawn as a model selection basis; the README's original three WSAA values actually favored LLaMA on every question.

## Corrections

- Secret-free environment configuration; cleared notebook outputs and widget state.
- Generative JSONL with deterministic source-question grouping, split inheritance, explicit unreviewed status and empty-answer quarantine.
- Auditing of invalid historical SQuAD spans instead of fabricated repairs.
- Arabic-aware token/phrase matching and ROUGE-L, without the broken stemmer or unsupported weighted factuality metric.
- Bounded BM25 retrieval, numbered passages, source metadata, lexical abstention and Ollama requests with fixed decoding settings.
- Held-out evaluation with overlap rejection, input hashes, error records and human-review fields.
- Answer-supervised causal labels, saved-checkpoint seq2seq inference, and extractive token offsets with overflow handling.
- Translation chunking with explicit truncation failures; conservative cleaning and fuller Great Learning extraction.

## Boundaries

BM25 is a transparent initial baseline; Arabic morphology and paraphrases can reduce recall. Evaluate retrieval before adding multilingual embeddings. Source quality and answer correctness remain review tasks. Citation numbering checks do not establish support. The local API is a development interface. Generic large-model training may still exceed memory; quantized adapters require a separate measured hardware configuration. No training, paid API calls, new scraping, deployment, or model downloads occur during preparation/tests.

The Turing scraper remains a legacy source-specific collector with timeouts and empty-result protection. Its live CSS selectors are not validated by offline tests. The committed generic-T5 translation CSV is retained solely as failed historical output; current notebooks use a translation-specific checkpoint.

Reference implementations consulted: [Ollama chat API](https://docs.ollama.com/api/chat), [Hugging Face extractive QA](https://huggingface.co/docs/transformers/tasks/question_answering), and [Hugging Face translation](https://huggingface.co/docs/transformers/tasks/translation).
