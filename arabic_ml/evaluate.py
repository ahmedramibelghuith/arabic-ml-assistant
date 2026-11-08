"""Held-out evaluation: lexical scores are diagnostics, never factuality scores."""
import hashlib
import json
import platform
import re
import time
from pathlib import Path
from .data import read_jsonl, write_jsonl
from .rag import Retriever, answer_question
from .text import token_f1, rouge_l


def evaluate(corpus, test, output, model='llama3.2', base_url='http://localhost:11434', extractive=False, allow_unreviewed=False):
    rows, all_tests = read_jsonl(corpus), read_jsonl(test)
    # Synthetic variations are not independent benchmark questions.
    tests = [row for row in all_tests if row.get('kind') != 'generated']
    if len({row['group_id'] for row in tests}) != len(tests):
        raise ValueError('Use one reference record per test group; combine acceptable references explicitly')
    if not tests:
        raise ValueError('Test set is empty')
    if not allow_unreviewed and any(r.get('review_status') != 'approved' for r in tests):
        raise ValueError('Test references require human approval; use --allow-unreviewed only for pipeline smoke checks')
    test_groups = {r['group_id'] for r in tests}
    # Reject leakage, including generated variants sharing the original source.
    overlap = test_groups & {r['group_id'] for r in rows}
    if overlap:
        raise ValueError(f'Retrieval corpus overlaps {len(overlap)} test groups; pass train.jsonl as corpus')
    retriever = Retriever(rows, allow_unreviewed)
    if not retriever.documents:
        raise ValueError("No eligible retrieval passages; review the corpus before evaluation")
    predictions, errors = [], 0
    for row in tests:
        started = time.monotonic()
        try:
            result = answer_question(row['question'], retriever, model, base_url, extractive)
            citations = [int(x) for x in re.findall(r'\[(\d+)\]', result['answer'])]
            predictions.append(dict(id=row['id'], group_id=row['group_id'], question=row['question'], reference=row['answer'],
                **result, seconds=time.monotonic()-started,
                token_f1=token_f1(result['answer'],row['answer']), rouge_l=rouge_l(result['answer'],row['answer']),
                citation_ids_valid=bool(citations) and all(1 <= c <= len(result['sources']) for c in citations),
                factuality=None, clarity=None, terminology=None, unsupported_claims=None, reviewer_notes=''))
        except RuntimeError as exc:
            errors += 1
            predictions.append(dict(id=row['id'], error=str(exc)))
    successful = [r for r in predictions if 'error' not in r]
    summary = dict(model=model, backend='extractive' if extractive else 'ollama', seed=42, temperature=0,
        num_ctx=8192, num_predict=512, python=platform.python_version(), cases=len(tests), errors=errors,
        unreviewed_smoke_check=allow_unreviewed,
        input_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [corpus,test]},
        means={key:sum(r[key] for r in successful)/len(successful) if successful else None for key in ['token_f1','rouge_l','seconds']},
        note='Citation validity checks numbering only. Human review is required for support and factual correctness.')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    write_jsonl(output/'predictions.jsonl',predictions)
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary
