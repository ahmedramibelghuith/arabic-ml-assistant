import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from arabic_ml.data import prepare, read_jsonl, group_id, split_for
from arabic_ml.text import tokens, rouge_l, token_f1, domain_coverage
from arabic_ml.rag import Retriever, answer_question, ollama
from arabic_ml.evaluate import evaluate
from arabic_ml.training import causal_features, qa_features, load_splits


def record(group='a', approved=True, **kwargs):
    return dict(id=group,group_id=group,question='ما هو التعلم الآلي؟',answer='التعلم الآلي يستخدم البيانات.',
                source='https://example.org',kind='translation',review_status='approved' if approved else 'unreviewed',**kwargs)


def write(path, rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')


class TextTests(unittest.TestCase):
    def test_arabic_and_english_words(self):
        self.assertEqual(tokens('Supervised Learning تعلّم'),['supervised','learning','تعلم'])
        self.assertEqual(rouge_l('التعلم الآلي','التعلم الآلي'),1)
        self.assertEqual(rouge_l('نعم','لا'),0)
        self.assertEqual(token_f1('بيانات بيانات','بيانات'),2/3)

    def test_phrase_coverage(self):
        self.assertEqual(domain_coverage('التعلّم الخاضع للإشراف',['التعلم الخاضع للإشراف']),1)
        self.assertEqual(domain_coverage('غير ارتباطي',['ارتباط']),0)


class DataTests(unittest.TestCase):
    def test_preparation_quarantine_and_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            report=prepare(directory);base=Path(directory)
            rows=read_jsonl(base/'corpus.jsonl')
            self.assertEqual(report['quarantined'],74)
            self.assertTrue(all(r['answer'].strip() for r in rows))
            groups={}
            for row in rows:groups.setdefault(row['group_id'],set()).add(row['split'])
            self.assertTrue(all(len(splits)==1 for splits in groups.values()))
            self.assertEqual(len(groups),145)
            self.assertEqual(len({r['id'] for r in rows}),len(rows))
            self.assertEqual({r['review_status'] for r in rows},{'unreviewed'})

    def test_normalized_group_and_deterministic_split(self):
        self.assertEqual(group_id('What is ML?'),group_id('what is ml'))
        self.assertEqual(split_for('example'),split_for('example'))

    def test_leakage_and_review_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);write(base/'train.jsonl',[record()]);write(base/'test.jsonl',[record()])
            with self.assertRaisesRegex(ValueError,'overlaps'):evaluate(base/'train.jsonl',base/'test.jsonl',base/'out')
            write(base/'validation.jsonl',[record()])
            with self.assertRaisesRegex(ValueError,'overlap'):load_splits(base)


class RetrievalTests(unittest.TestCase):
    def test_review_gate_and_no_evidence(self):
        self.assertFalse(Retriever([record(approved=False)]).documents)
        retriever=Retriever([record()])
        result=answer_question('الكواكب والمجرات',retriever,extractive=True)
        self.assertTrue(result['abstained']);self.assertFalse(result['sources'])
        self.assertIn('[1]',answer_question('التعلم الآلي',retriever,extractive=True)['answer'])
        with self.assertRaises(ValueError):answer_question('',retriever)

    def test_chunking_keeps_tail_and_bounds(self):
        row=record();row['answer']='أ'*4000+' نهاية'
        retrieved=Retriever([row])
        self.assertEqual(''.join(d['passage'] for d in retrieved.documents),row['answer'])
        self.assertTrue(all(len(d['passage'])<=1600 for d in retrieved.documents))

    def test_ollama_request_contract(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps({'message':{'content':'إجابة [1]'},'model':'test'}).encode()
        with patch('urllib.request.urlopen',return_value=Response()) as request:
            answer,metadata=ollama('سؤال',[dict(question='س',passage='نص')],model='test')
            payload=json.loads(request.call_args.args[0].data)
            self.assertFalse(payload['stream']);self.assertEqual(payload['options']['temperature'],0)
            self.assertEqual(answer,'إجابة [1]')

    def test_evaluate_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);write(base/'train.jsonl',[record('train')]);write(base/'test.jsonl',[record('test')])
            result=evaluate(base/'train.jsonl',base/'test.jsonl',base/'out',extractive=True)
            self.assertEqual(result['errors'],0)
            prediction=read_jsonl(base/'out/predictions.jsonl')[0]
            self.assertTrue(prediction['citation_ids_valid']);self.assertIsNone(prediction['factuality'])


class TrainingTests(unittest.TestCase):
    def test_causal_answers_and_masks(self):
        class Tokenizer:
            eos_token_id=9;pad_token_id=0
            def __call__(self,text,**kwargs):return {'input_ids':[1,2] if text.startswith('السؤال') else [3,4]}
        result=causal_features(dict(question='س',answer='ج'),Tokenizer(),max_length=8)
        self.assertEqual(result['labels'],[-100,-100,3,4,9,-100,-100,-100])
        self.assertEqual(result['attention_mask'],[1,1,1,1,1,0,0,0])
        with self.assertRaises(ValueError):causal_features(dict(question='س',answer='ج'),Tokenizer(),max_length=4)

    def test_qa_character_to_token_and_overflow(self):
        class Encoded(dict):
            def sequence_ids(self,index):return [None,0,None,1,1,None]
        class Tokenizer:
            cls_token_id=101
            def __call__(self,*args,**kwargs):
                return Encoded(input_ids=[[101,20,102,30,31,102]]*2,
                    attention_mask=[[1]*6]*2,overflow_to_sample_mapping=[0,0],
                    offset_mapping=[[(0,0),(0,1),(0,0),(0,5),(6,10),(0,0)],
                                    [(0,0),(0,1),(0,0),(12,16),(17,20),(0,0)]])
        result=qa_features(dict(question=['q'],context=['hello data and more'],answers=[{'text':['data'],'answer_start':[6]}]),Tokenizer())
        self.assertEqual(result['start_positions'],[4,0]);self.assertEqual(result['end_positions'],[4,0])


if __name__=='__main__':unittest.main()
