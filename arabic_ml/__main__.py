import argparse
import json
import os
from .data import prepare, read_jsonl
from .evaluate import evaluate
from .rag import Retriever, answer_question


def main():
    parser=argparse.ArgumentParser(description='Arabic ML QA baseline')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output',default='data/processed')
    p.add_argument('--translations');p.add_argument('--originals')
    for name in ['ask','evaluate','serve']:
        p=sub.add_parser(name)
        p.add_argument('--corpus',default='data/processed/train.jsonl')
        p.add_argument('--model',default=os.getenv('OLLAMA_MODEL','llama3.2'))
        p.add_argument('--base-url',default=os.getenv('OLLAMA_BASE_URL','http://localhost:11434'))
        p.add_argument('--allow-unreviewed',action='store_true')
        p.add_argument('--extractive',action='store_true')
        if name=='ask':p.add_argument('question')
        if name=='evaluate':
            p.add_argument('--test',default='data/processed/test.jsonl');p.add_argument('--output',default='runs/baseline')
        if name=='serve':p.add_argument('--port',type=int,default=8000)
    args=vars(parser.parse_args());command=args.pop('command')
    try:
        if command=='prepare':result=prepare(**args)
        elif command=='evaluate':result=evaluate(**args)
        else:
            rows=read_jsonl(args.pop('corpus'));retriever=Retriever(rows,args.pop('allow_unreviewed'))
            if not retriever.documents:raise ValueError('No approved passages; review data or explicitly enable --allow-unreviewed for experiments')
            if command=='serve':
                from .server import serve
                serve(retriever,**args);return
            result=answer_question(retriever=retriever,**args)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (ValueError,RuntimeError,OSError) as exc:
        parser.exit(1,f'Error: {exc}\n')

if __name__=='__main__':main()
