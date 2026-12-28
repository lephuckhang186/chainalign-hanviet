"""Shared entry point for alignment with already prepared embeddings."""
from dataclasses import dataclass
from aligners.chainalign.models import Sentence


@dataclass(frozen=True)
class PreparedResult:
    pairs: list
    metadata: dict


def align_prepared(system, source, target, config, left, right, *, parameters=None,
                   padding_embedding=None, sentalign_python=None):
    options = parameters or {}
    if system == 'chainalign':
        from aligners.chainalign.aligner import align_from_embeddings
        src=tuple(Sentence(text,i) for i,text in enumerate(source))
        tgt=tuple(Sentence(text,i) for i,text in enumerate(target))
        outcome=align_from_embeddings(src,tgt,config,left,right)
        pairs=[(tuple(range(p.source.start,p.source.end)),tuple(range(p.target.start,p.target.end)))
               for p in outcome.result.pairs]
        return PreparedResult(pairs,outcome.metadata)
    if system == 'bertalign':
        from aligners.bertalign.aligner import align
        return PreparedResult(align(None,source,target,left,right,**options),{})
    if system == 'vecalign':
        from aligners.vecalign.aligner import align
        return PreparedResult(align(source,target,left,right,padding_embedding=padding_embedding,**options),{})
    if system == 'sentalign':
        from aligners.sentalign.aligner import align_from_embeddings

        if sentalign_python:
            from .sentalign_worker import align_isolated

            pairs=align_isolated(source,target,left,right,python_executable=sentalign_python,**options)
        else:
            pairs=align_from_embeddings(source,target,left,right,**options)
        return PreparedResult(pairs,{})
    raise ValueError(f'unsupported prepared system: {system}')
