# Data review procedure

1. Run preparation once. Copy its output to `data/reviewed/` before editing; another preparation run overwrites generated files.
2. Compare each translation with the original full source, not just the cleaned CSV. Check equations, lists, examples, missing text, and terms such as supervised learning. Existing cleaning/translation losses cannot be reconstructed automatically.
3. Correct `question`, `answer`, and `context` in the reviewed split files. Preserve `group_id`, `source_row`, `source`, and `split`. Approve individual records by setting `review_status` to `approved` only after review. Approval of a source translation does not approve its synthetic variants.
4. Remove rejected records. Keep all paraphrases from an original question in its original group/split. New near-duplicate questions must be grouped manually before splitting; normalized exact matching does not detect semantic duplicates.
5. For an initial benchmark, retain one independently reviewed reference per test question. Do not count synthetic variants as independent test cases. Add genuinely new expert-authored questions, out-of-domain questions, misleading questions, and unanswerable questions. Keep their groups separate from retrieval/training sources.
6. Score predictions blind to model identity: factuality, clarity and terminology on 1–5 scales; list unsupported claims and whether the model should abstain. Check that cited passages support the answer. Use at least two Arabic-speaking reviewers where possible and resolve disagreements.

`review.jsonl` is a worksheet, not an automatically applied approval file. The CLI consumes the split files supplied with `--corpus`, `--test`, or training `--directory`. `--allow-unreviewed` is only for smoke checks; its scores must not be published as model quality.

For extractive QA, annotate `answers = {"text": ["exact substring"], "answer_start": [character_offset]}` against an actual context. Use that separate dataset with QA training. Do not convert rewritten generated answers into spans by guessing offsets or replacing context with the answer.
