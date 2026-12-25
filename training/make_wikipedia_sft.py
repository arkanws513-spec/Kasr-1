import json, re
from pathlib import Path
text=Path('data/corpus.txt').read_text(encoding='utf-8')
parts=re.split(r'(?m)^### (.+)$',text)
rows=[]
for i in range(1,len(parts),2):
    title=' '.join(parts[i].split())
    body=parts[i+1].strip() if i+1<len(parts) else ''
    body=re.sub(r'\s+',' ',body)
    if len(title)<2 or len(body)<40: continue
    sentences=re.split(r'(?<=[.!؟])\s+',body)
    response=' '.join(sentences[:2]).strip()[:280]
    prompt=f'أنت كاسر-1، مساعد عربي واضح. أجب اعتمادًا على النص، وإذا لم تعرف فقل لا أعلم.\n<|user|>اشرح موضوع مقال «{title}» بإيجاز.\n<|assistant|>'
    rows.append({'prompt':prompt,'response':response})
with Path('data/conversations.jsonl').open('w',encoding='utf-8') as f:
    for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
print(f'wrote {len(rows)} article-summary examples')
