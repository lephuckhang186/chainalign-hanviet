import sys, types, importlib.util, json
from pathlib import Path
import numpy as np
import sentencepiece
from encoders.laser_worker import tokenize
from encoders.laser import prepare_spans
package = types.ModuleType('laser_encoders')
package.__path__ = ['/tmp/LASER/laser_encoders']
sys.modules['laser_encoders'] = package
spec = importlib.util.spec_from_file_location('official_tokenizer', '/tmp/LASER/laser_encoders/laser_tokenizer.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = '/tmp/models/laser2.spm'
lines = ['  Hello, WORLD!  ', '“Trời đất” — 123.', '國之有史尙矣', 'a\x00b', '‚Hi‘ &amp; 42']
official = module.LaserTokenizer(spm_model=Path(model))
tokenizer = sentencepiece.SentencePieceProcessor(model_file=model)
expected = [official.tokenize(line.strip()) for line in lines]
actual = tokenize(lines, tokenizer)
print('token_match', actual == expected, flush=True)
assert actual == expected, list(zip(actual, expected))
source=[json.loads(x)['text'] for x in Path('/tmp/p0/data/test/dvsktt_source.jsonl').read_text().splitlines()]
target=[json.loads(x)['text'] for x in Path('/tmp/p0/data/test/dvsktt_target.jsonl').read_text().splitlines()]
options=dict(laser_root='/tmp/LASER', checkpoint='/tmp/models/laser2.pt', tokenizer=model,
 checkpoint_sha256='4f82476d54ff92ea13ca74858a741b9ef17d52f0905615ce45ea9621ea7f7cc2',
 tokenizer_sha256='1f7ef5da4408b94a096ff72d31d90f8ba438b4ab772764eb50c3db5e201fb384',
 backend='laserembeddings', max_span=2)
for side, texts in [('source',source),('target',target)]:
 v=prepare_spans(texts,**options)
 print(side, {k:list(x.shape) for k,x in v.items()}, all(np.isfinite(x).all() for x in v.values()), flush=True)
 assert v[1].shape==(6,1024) and v[2].shape==(5,1024)
