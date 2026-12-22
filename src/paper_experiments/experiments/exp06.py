"""Experiment 06: runtime measurements."""

from functools import partial
from hashlib import sha256
from pathlib import Path
import platform
import tomllib

from ..datasets import Document
from ..runtime import measure
from ..transforms import reorder_documents


def materialize(root, add, load_documents):
    inputs = tomllib.loads((root / "exp06/inputs.toml").read_text())
    documents_by_id = {
        doc.id: doc for doc in load_documents(Path("data/benchmarks/manifest.toml"), inputs["corpus"])
    }
    selected = [documents_by_id[doc_id] for doc_id in inputs["documents"]]
    for field in ("source", "target"):
        if [len(getattr(doc, field)) for doc in selected] != inputs[f"{field}_counts"]:
            raise ValueError(f"runtime {field} lengths differ from inputs.toml")
    for system in ("chainalign", "bertalign", "sentalign", "vecalign"):
        for source_count, target_count in inputs["prefixes"]:
            add("exp06", f"{system}-{source_count}", root / "exp06" / f"{system}.toml",
                {"corpus": inputs["corpus"], "documents": inputs["documents"],
                 "input_prefix": [source_count, target_count]}, {"corpus", "documents", "input_prefix"})


def run_timing(docs, condition, config, manifest, output, prepare_runtime, runtime_resources):
    if 'input_prefix' in condition:
        doc = reorder_documents(docs, tuple(doc.id for doc in docs))
        n, m = condition['input_prefix']
        if n > len(doc.source) or m > len(doc.target):
            raise ValueError('runtime prefix exceeds the selected input')
        docs = [Document(doc.id, doc.source[:n], doc.target[:m], (),
                         doc.source_ids[:n], doc.target_ids[:m])]
    if len(docs) != 1:
        raise ValueError('EXP-06 requires exactly one document')
    doc = docs[0]
    settings = condition['runtime']
    result = measure(partial(prepare_runtime, doc, condition, config), output,
                     preparation_timeout=settings['preparation_timeout'],
                     sample_timeout=settings['sample_timeout'])
    return {**result, 'document': doc.id, 'source_count': len(doc.source),
            'target_count': len(doc.target), 'platform': platform.platform(),
            'resources': runtime_resources(), 'threads': settings['threads'],
            'manifest_sha256': sha256(manifest.read_bytes()).hexdigest()}
