"""Run SentAlign from precomputed vectors in its isolated environment."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aligners.sentalign.aligner import align_from_embeddings


def align_isolated(source, target, source_embeddings, target_embeddings, *, python_executable, **options):
    """Send prepared embeddings to a pinned, separate SentAlign process."""
    with TemporaryDirectory() as directory:
        root=Path(directory)
        request=root/'request.json'; vectors=root/'vectors.npz'; result=root/'result.json'
        request.write_text(json.dumps({'source':source,'target':target,'parameters':options},
                                      ensure_ascii=False),encoding='utf-8')
        np.savez(vectors, **{f's_{k}':v for k,v in source_embeddings.items()},
                 **{f't_{k}':v for k,v in target_embeddings.items()})
        process=subprocess.run([python_executable,'-m','paper_experiments.sentalign_worker',
                                str(request),str(vectors),str(result)],capture_output=True,text=True)
        if process.returncode:
            raise RuntimeError(process.stderr.strip() or process.stdout.strip())
        return [(tuple(a),tuple(b)) for a,b in json.loads(result.read_text(encoding='utf-8'))]


def main():
    request=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    with np.load(sys.argv[2], allow_pickle=False) as vectors:
        left={int(k[2:]):vectors[k].copy() for k in vectors.files if k.startswith('s_')}
        right={int(k[2:]):vectors[k].copy() for k in vectors.files if k.startswith('t_')}
    pairs=align_from_embeddings(request['source'],request['target'],left,right,**request['parameters'])
    Path(sys.argv[3]).write_text(json.dumps(pairs,ensure_ascii=False),encoding='utf-8')


if __name__ == '__main__':
    main()
