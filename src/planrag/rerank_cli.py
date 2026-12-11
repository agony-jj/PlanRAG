"""Manual stage-four/five online query; emits JSON, does not persist query vectors."""
import argparse
import json
from pathlib import Path
from planrag.schemas.retrieval import DenseQuery,ScreeningPolicy,DenseRerankPolicy,ScreeningResult
from planrag.services.embedding import EmbeddingClient
from planrag.services.vector_store import initialize_store
from planrag.services.content_reranking import screen_and_rerank,rerank_screened_units


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('query',type=Path)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--screening-result',type=Path)
    parser.add_argument('--screening-policy',type=Path)
    parser.add_argument('--policy',type=Path)
    args=parser.parse_args(argv)
    try:
        if not args.db.is_file():raise ValueError('Database must already exist')
        query=DenseQuery.model_validate_json(args.query.read_text(encoding='utf-8'))
        dense=DenseRerankPolicy.model_validate_json(args.policy.read_text(encoding='utf-8')) if args.policy else DenseRerankPolicy()
        if args.screening_result and args.screening_policy:
            raise ValueError('A saved screening result already has its policy')
        with initialize_store(args.db) as store:
            embedder=EmbeddingClient()
            if args.screening_result:
                screening=ScreeningResult.model_validate_json(args.screening_result.read_text(encoding='utf-8'))
                result=rerank_screened_units(query.semantic_query,screening,store,embedder,dense)
            else:
                policy=ScreeningPolicy.model_validate_json(args.screening_policy.read_text(encoding='utf-8')) if args.screening_policy else ScreeningPolicy()
                result=screen_and_rerank(query,store,embedder,screening_policy=policy,rerank_policy=dense)
        print(result.model_dump_json(indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status':'failed','error_code':getattr(exc,'code',type(exc).__name__)}))
        return 1


if __name__=='__main__':raise SystemExit(main())
