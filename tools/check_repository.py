"""Check tracked text for credential patterns and notebook syntax without exposing values."""
import ast
import json
import re
import subprocess
from pathlib import Path

errors=[]
for filename in subprocess.check_output(['git','ls-files','-z']).decode().split('\0'):
    if not filename:continue
    path=Path(filename)
    if not path.exists():continue
    try:text=path.read_text(encoding='utf-8')
    except UnicodeError:continue
    if re.search(r'AIza[\w-]{20,}|hf_[A-Za-z0-9]{20,}',text):errors.append(f'Credential-like string: {filename}')
    if path.suffix=='.ipynb':
        for index,cell in enumerate(json.loads(text)['cells']):
            if cell['cell_type']!='code':continue
            source=''.join(cell['source'])
            if any(line.lstrip().startswith(('!','%')) for line in source.splitlines()):continue
            try:ast.parse(source)
            except SyntaxError as exc:errors.append(f'{filename} cell {index}: {exc.msg}')
if errors:raise SystemExit('\n'.join(errors))
print('Credential-pattern and notebook syntax checks passed')
