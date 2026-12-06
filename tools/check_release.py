"""Check that the distributable contains code, not weights, data or secrets."""
from pathlib import Path
import ast,json,re
ROOT=Path(__file__).resolve().parents[1]
blocked={"assets","models","runs","exports","downloads","validation",".container_cache"}
secrets=re.compile(r"(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)")
count=0;total=0
for p in ROOT.rglob('*'):
    rel=p.relative_to(ROOT)
    if '.git' in rel.parts or 'dist' in rel.parts or '__pycache__' in rel.parts or not p.is_file():continue
    if rel.parts[0] in blocked or (len(rel.parts)>1 and rel.parts[0]=='project' and rel.parts[1] in blocked):raise SystemExit(f'Runtime directory included: {rel}')
    if p.stat().st_size>50*1024*1024:raise SystemExit(f'Oversized file: {rel}')
    if p.suffix.lower() in {'.pt','.pth','.safetensors','.ckpt'}:raise SystemExit(f'Weight included: {rel}')
    if p.suffix in {'.py','.json','.ipynb','.yml','.yaml','.sh','.md','.txt'} or p.name=='Dockerfile':
        content=p.read_text(encoding='utf-8-sig')
        if secrets.search(content):raise SystemExit(f'Credential-shaped content: {rel}')
        if p.suffix=='.py' and not any(part in {'upstream','vendor'} for part in rel.parts):ast.parse(content,filename=str(rel))
        if p.suffix in {'.json','.ipynb'}:json.loads(content)
    count+=1;total+=p.stat().st_size
assert len(list((ROOT/'notebooks').glob('*.ipynb')))==5
print(json.dumps({'release_check':'PASS','files':count,'bytes':total,'weights_bundled':False,'ASR_computed':False},indent=2))
