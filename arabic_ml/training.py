"""Optional Transformers training. Import heavy dependencies only when requested."""
from pathlib import Path
from .data import read_jsonl

PREFIX = 'سؤال: '


def qa_features(examples, tokenizer):
    encoded = tokenizer(examples['question'], examples['context'], max_length=512,
        truncation='only_second', stride=128, return_overflowing_tokens=True,
        return_offsets_mapping=True, padding='max_length')
    mapping = encoded.pop('overflow_to_sample_mapping')
    offsets = encoded.pop('offset_mapping')
    starts, ends = [], []
    for feature, sample in enumerate(mapping):
        answer = examples['answers'][sample]
        ids = encoded['input_ids'][feature]
        cls = ids.index(tokenizer.cls_token_id)
        sequence = encoded.sequence_ids(feature)
        context_positions = [i for i, sequence_id in enumerate(sequence) if sequence_id == 1]
        if not answer['text'] or not context_positions:
            starts.append(cls); ends.append(cls); continue
        start = answer['answer_start'][0]
        end = start + len(answer['text'][0])
        left, right = context_positions[0], context_positions[-1]
        if offsets[feature][left][0] > start or offsets[feature][right][1] < end:
            starts.append(cls); ends.append(cls); continue
        while left <= right and offsets[feature][left][0] <= start:
            left += 1
        while right >= context_positions[0] and offsets[feature][right][1] >= end:
            right -= 1
        starts.append(left-1); ends.append(right+1)
    encoded['start_positions'], encoded['end_positions'] = starts, ends
    return encoded


def causal_features(example, tokenizer, max_length=512):
    prompt = tokenizer(f"السؤال: {example['question']}\nالجواب: ", add_special_tokens=False)['input_ids']
    answer = tokenizer(example['answer'], add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
    if len(prompt) + len(answer) > max_length:
        raise ValueError('Causal example exceeds token budget; shorten/chunk it before training')
    ids = prompt + answer
    padding = max_length - len(ids)
    return dict(input_ids=ids + [tokenizer.pad_token_id]*padding,
                attention_mask=[1]*len(ids)+[0]*padding,
                labels=[-100]*len(prompt)+answer+[-100]*padding)


def load_splits(directory, allow_unreviewed=False):
    splits={name:read_jsonl(Path(directory)/f'{name}.jsonl') for name in ['train','validation']}
    if any(not rows for rows in splits.values()):raise ValueError('Both train and validation must contain examples')
    if {r['group_id'] for r in splits['train']} & {r['group_id'] for r in splits['validation']}:
        raise ValueError('Training and validation groups overlap')
    if not allow_unreviewed and any(r.get('review_status')!='approved' for rows in splits.values() for r in rows):
        raise ValueError('Training data needs review; --allow-unreviewed enables experiments only')
    return splits


def train(kind, directory='data/processed', output='artifacts/model', model_name=None, epochs=3, allow_unreviewed=False):
    import random
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM,
                              AutoModelForQuestionAnswering, Trainer, TrainingArguments, default_data_collator)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    defaults={'seq2seq':'bakrianoo/t5-arabic-small','causal':'aubmindlab/aragpt2-medium','qa':'aubmindlab/bert-base-arabertv2'}
    name=model_name or defaults[kind]
    tokenizer=AutoTokenizer.from_pretrained(name,use_fast=True)
    model_class={'seq2seq':AutoModelForSeq2SeqLM,'causal':AutoModelForCausalLM,'qa':AutoModelForQuestionAnswering}[kind]
    model=model_class.from_pretrained(name)
    if kind=='causal':
        tokenizer.pad_token=tokenizer.eos_token;model.config.pad_token_id=tokenizer.pad_token_id
    splits=load_splits(directory,allow_unreviewed)
    prepared={}
    for split,rows in splits.items():
        if kind=='qa':
            for row in rows:
                # Require genuine extractive annotations, never invent spans from generated answers.
                answers=row.get('answers')
                if not answers or not answers.get('text'):raise ValueError('QA training requires reviewed extractive answers with answer_start; generative corpus is incompatible')
                if len(answers['text']) != len(answers.get('answer_start', [])):
                    raise ValueError('Answer text and offset counts differ')
                for text,start in zip(answers['text'],answers['answer_start']):
                    if not text or not isinstance(start, int) or start<0 or row['context'][start:start+len(text)]!=text:raise ValueError('Invalid extractive span')
        dataset=Dataset.from_list(rows)
        if kind=='qa':prepared[split]=dataset.map(lambda batch:qa_features(batch,tokenizer),batched=True,remove_columns=dataset.column_names)
        elif kind=='causal':prepared[split]=dataset.map(lambda row:causal_features(row,tokenizer),remove_columns=dataset.column_names)
        else:
            def preprocess(batch):
                inputs=[PREFIX+q for q in batch['question']]
                # Reject truncation instead of silently teaching incomplete answers.
                for text in inputs+batch['answer']:
                    if len(tokenizer(text)['input_ids'])>512:raise ValueError('Seq2seq example exceeds 512 tokens; chunk before training')
                encoded=tokenizer(inputs,max_length=512,padding='max_length')
                targets=tokenizer(text_target=batch['answer'],max_length=512,padding='max_length')['input_ids']
                encoded['labels']=[[-100 if t==tokenizer.pad_token_id else t for t in row] for row in targets]
                return encoded
            prepared[split]=dataset.map(preprocess,batched=True,remove_columns=dataset.column_names)
    args=TrainingArguments(output_dir=output,eval_strategy='epoch',save_strategy='epoch',
        learning_rate=3e-5,per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,num_train_epochs=epochs,weight_decay=.01,
        load_best_model_at_end=True,metric_for_best_model='eval_loss',save_total_limit=2,
        seed=42,data_seed=42,report_to='none')
    trainer=Trainer(model=model,args=args,train_dataset=prepared['train'],eval_dataset=prepared['validation'],
                    data_collator=default_data_collator)
    trainer.train();trainer.save_model(output);tokenizer.save_pretrained(output)
    import json
    Path(output,'training_metadata.json').write_text(json.dumps(dict(kind=kind,model=name,seed=42,epochs=epochs),indent=2))


def generate(question, checkpoint='artifacts/model', kind='seq2seq'):
    if kind not in ['seq2seq','causal']:raise ValueError('Generation kind must be seq2seq or causal')
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
    if not Path(checkpoint).is_dir():raise ValueError('Saved checkpoint directory does not exist')
    tokenizer=AutoTokenizer.from_pretrained(checkpoint)
    cls=AutoModelForSeq2SeqLM if kind=='seq2seq' else AutoModelForCausalLM
    model=cls.from_pretrained(checkpoint);model.eval()
    prompt=PREFIX+question if kind=='seq2seq' else f'السؤال: {question}\nالجواب: '
    inputs=tokenizer(prompt,return_tensors='pt')
    import torch
    with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=256,do_sample=False)
    ids=output[0] if kind=='seq2seq' else output[0][inputs['input_ids'].shape[1]:]
    return tokenizer.decode(ids,skip_special_tokens=True)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--kind',choices=['seq2seq','causal','qa'],required=True)
    parser.add_argument('--directory',default='data/processed');parser.add_argument('--output',default='artifacts/model')
    parser.add_argument('--model-name');parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--allow-unreviewed',action='store_true')
    train(**vars(parser.parse_args()))

if __name__=='__main__':main()
