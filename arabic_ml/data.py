"""Convert historical experiments into grouped, traceable generative records."""
import csv
import hashlib
import json
from pathlib import Path
from .text import normalize, tokens

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def group_id(question):
    # Question variants generated from one original must inherit this ID.
    key = ' '.join(tokens(question))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def split_for(identifier):
    bucket = int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16) % 100
    return 'test' if bucket < 15 else 'validation' if bucket < 30 else 'train'


def squad_audit(path):
    result = dict(answers=0, empty=0, absent_from_context=0, invalid_spans=0)
    for item in json.loads(Path(path).read_text(encoding='utf-8'))['data']:
        for paragraph in item['paragraphs']:
            for qa in paragraph['qas']:
                for answer in qa['answers']:
                    text, start = answer['text'], answer.get('answer_start')
                    result['answers'] += 1
                    result['empty'] += not bool(text.strip())
                    result['absent_from_context'] += bool(text.strip()) and text not in paragraph['context']
                    result['invalid_spans'] += not text.strip() or not isinstance(start, int) or start < 0 or paragraph['context'][start:start + len(text)] != text
    return result


def prepare(output, translations=None, originals=None):
    """Preserve legacy inputs; quarantine failed answers instead of inventing spans."""
    output = Path(output)
    source = Path(translations) if translations else ROOT / 'traduction/questions_translated.csv'
    with source.open(encoding='utf-8-sig', newline='') as handle:
        translated = list(csv.DictReader(handle))
    with (Path(originals) if originals else ROOT / 'data cleaning/cleaned_ml_questions.csv').open(encoding='utf-8-sig', newline='') as handle:
        originals = list(csv.DictReader(handle))
    if len(translated) != len(originals):
        raise ValueError('Translation/source row counts differ; align rows before proceeding')
    rows, quarantine, seen = [], [], set()
    for index, (row, original) in enumerate(zip(translated, originals)):
        if row.get('question') is not None and row['question'].strip() != original['question'].strip():
            raise ValueError(f'Translation/source alignment mismatch at row {index}')
        question, answer = row['question_translated'].strip(), row['answer_translated'].strip()
        identifier = group_id(original['question'])
        record = dict(id=f'{identifier}-translation', group_id=identifier, question=question,
                      answer=answer, context=answer, source='https://www.mygreatlearning.com/blog/machine-learning-interview-questions/',
                      source_row=index, original_question=original['question'], review_status='unreviewed',
                      split=split_for(identifier), kind='translation')
        if not question or not answer or identifier in seen:
            quarantine.append(dict(record, reason='empty or duplicate original question'))
        else:
            rows.append(record)
            seen.add(identifier)
    by_index = {row['source_row']: row for row in rows}
    historical = ROOT / 'Improving Squad Files (Api Gemini)'
    for path in ([] if translations else sorted(historical.glob('*.json'))):
        for item in json.loads(path.read_text(encoding='utf-8'))['data']:
            for paragraph in item['paragraphs']:
                for qa in paragraph['qas']:
                    try:
                        index = int(qa['id'].rsplit('-', 1)[1])
                        parent = by_index[index]
                    except (KeyError, ValueError):
                        quarantine.append(dict(legacy_id=qa.get('id'), file=path.name, reason='unmatched source row'))
                        continue
                    # Never attach generated variants to an ambiguous source.
                    if normalize(qa['question']).strip() != normalize(parent['question']).strip():
                        quarantine.append(dict(legacy_id=qa['id'], file=path.name, reason='source question mismatch'))
                        continue
                    for number, answer in enumerate(qa['answers']):
                        text = answer['text'].strip()
                        record = dict(parent, id=f"{parent['group_id']}-{path.stem}-{number}",
                                      answer=text, context=paragraph['context'], kind='generated', legacy_file=path.name)
                        if text:
                            rows.append(record)
                        else:
                            quarantine.append(dict(record, reason='empty generated answer'))
    write_jsonl(output / 'corpus.jsonl', rows)
    for split in ['train', 'validation', 'test']:
        write_jsonl(output / f'{split}.jsonl', [row for row in rows if row['split'] == split])
    write_jsonl(output / 'quarantine.jsonl', quarantine)
    # Human review template: one original per held-out group, independent of model output.
    write_jsonl(output / 'review.jsonl', [dict(row, factuality=None, clarity=None, terminology=None,
                 unsupported_claims=None, reviewer_notes='') for row in rows if row['kind'] == 'translation'])
    report = dict(records=len(rows), groups=len(seen), quarantined=len(quarantine),
                  splits={split: sum(r['split'] == split for r in rows) for split in ['train','validation','test']},
                  legacy_squad={p.name: squad_audit(p) for p in sorted(historical.glob('*.json'))},
                  warning='All imported answers are unreviewed; do not treat them as gold references.')
    (output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report
