"""End-to-end manual retrieval, or offline finalization of a saved dense result."""
import argparse
import json
from pathlib import Path
from planrag.schemas.retrieval import DenseQuery,ScreeningPolicy,DenseRerankPolicy,SelectionPolicy,DenseRerankResult
from planrag.services.embedding import EmbeddingClient
from planrag.services.vector_store import initialize_store
from planrag.services.retrieval_selection import retrieve,finalize_retrieval,load_source_catalog


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('query',type=Path,nargs='?')
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--rerank-result',type=Path)
    parser.add_argument('--contexts-dir',type=Path)
    parser.add_argument('--screening-policy',type=Path)
    parser.add_argument('--rerank-policy',type=Path)
    parser.add_argument('--policy',type=Path)
    args=parser.parse_args(argv)
    try:
        if not args.db.is_file():raise ValueError('Database must already exist')
        def load(cls,path):return cls.model_validate_json(path.read_text(encoding='utf-8')) if path else cls()
        policy=load(SelectionPolicy,args.policy)
        catalog=load_source_catalog(args.contexts_dir) if args.contexts_dir else None
        with initialize_store(args.db) as store:
            if args.rerank_result:
                if args.query or args.screening_policy or args.rerank_policy:
                    raise ValueError('Saved dense result already contains its previous-stage settings')
                dense=DenseRerankResult.model_validate_json(args.rerank_result.read_text(encoding='utf-8'))
                result=finalize_retrieval(dense,store,policy,source_catalog=catalog)
            else:
                if args.query is None:raise ValueError('Query is required')
                query=DenseQuery.model_validate_json(args.query.read_text(encoding='utf-8'))
                result=retrieve(query,store,EmbeddingClient(),screening_policy=load(ScreeningPolicy,args.screening_policy),
                    rerank_policy=load(DenseRerankPolicy,args.rerank_policy),selection_policy=policy,source_catalog=catalog)
        print(result.model_dump_json(indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status':'failed','error_code':getattr(exc,'code',type(exc).__name__)}))
        return 1


if __name__=='__main__':raise SystemExit(main())
