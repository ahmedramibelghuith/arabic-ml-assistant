"""Token-budgeted English→Arabic translation with explicit failure on output caps."""
import argparse
import csv
import json
from pathlib import Path


def translate_file(source,output,model_name='marefa-nlp/marefa-mt-en-ar'):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    model=AutoModelForSeq2SeqLM.from_pretrained(model_name);model.eval()
    device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device)
    declared=getattr(tokenizer,'model_max_length',512)
    budget=min(384,declared-8) if declared<100000 else 384
    if budget<16:raise ValueError('Tokenizer context is too small')
    def translate(text):
        if not text.strip():raise ValueError('Empty source text')
        ids=tokenizer(text,add_special_tokens=False)['input_ids']
        chunks=[]
        for start in range(0,len(ids),budget):
            chunk=tokenizer.decode(ids[start:start+budget],skip_special_tokens=True)
            inputs=tokenizer(chunk,return_tensors='pt').to(device)
            with torch.inference_mode():generated=model.generate(**inputs,max_new_tokens=512,num_beams=4,do_sample=False)
            sequence=generated[0].tolist()
            eos=model.generation_config.eos_token_id
            eos_ids=[eos] if isinstance(eos,int) else eos or []
            if not any(token in eos_ids for token in sequence[1:]):raise RuntimeError('Translation reached output cap without EOS; no output file was written')
            translated=tokenizer.decode(sequence,skip_special_tokens=True).strip()
            if not translated:raise RuntimeError('Model returned an empty translation')
            chunks.append(translated)
        return '\n'.join(chunks)
    with Path(source).open(encoding='utf-8-sig',newline='') as handle:rows=list(csv.DictReader(handle))
    for row in rows:
        row['question_translated']=translate(row['question']);row['answer_translated']=translate(row['answer'])
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]) if rows else ['question','answer','question_translated','answer_translated'])
        writer.writeheader();writer.writerows(rows)
    path.with_suffix('.metadata.json').write_text(json.dumps(dict(model=model_name,rows=len(rows),input_token_budget=budget,review_status='unreviewed'),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('output');parser.add_argument('--model-name',default='marefa-nlp/marefa-mt-en-ar')
    translate_file(**vars(parser.parse_args()))
