"""Conservative Great Learning extraction; fails loudly when the layout changes."""
import argparse
import csv
import re
from pathlib import Path


def clean(text):
    # Preserve equations, operators, code and Arabic. Only normalize whitespace.
    return ' '.join(text.split()).strip()


def parse(html):
    from bs4 import BeautifulSoup
    soup=BeautifulSoup(html,'html.parser');rows=[];seen=set()
    for heading in soup.select('h3.wp-block-heading'):
        question=re.sub(r'^\d+[.)]\s*','',clean(heading.get_text(' ',strip=True)))
        if '?' not in question:continue
        answer=[]
        for sibling in heading.next_siblings:
            if getattr(sibling,'name',None) in ['h1','h2','h3']:break
            if getattr(sibling,'name',None) in ['p','ul','ol','table','pre','figure']:
                answer.append(sibling.get_text(' ',strip=True))
                for image in sibling.find_all('img'):
                    answer.append('[Image: '+str(image.get('alt') or image.get('src') or 'unlabelled')+']')
        text=clean(' '.join(answer))
        if text and question not in seen:
            rows.append(dict(question=question,answer=text));seen.add(question)
    if not rows:raise ValueError('No Q&A found; source layout may have changed. Existing CSV was not overwritten.')
    return rows


def scrape(output):
    import requests
    response=requests.get('https://www.mygreatlearning.com/blog/machine-learning-interview-questions/',
                          headers={'User-Agent':'ArabicMLQA research scraper'},timeout=30)
    response.raise_for_status();rows=parse(response.text)
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['question','answer']);writer.writeheader();writer.writerows(rows)
    return len(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output');args=parser.parse_args();print(scrape(args.output))
