"""Manual online screening: query vectors are never stored in SQLite."""
import argparse
import json
from pathlib import Path
from planrag.schemas.retrieval import ScreeningQuery,ScreeningPolicy
from planrag.services.embedding import EmbeddingClient
from planrag.services.vector_store import initialize_store
from planrag.services.metadata_screening import rank_units_by_metadata


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('query',type=Path)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--policy',type=Path)
    args=parser.parse_args(argv)
    try:
        if not args.db.is_file(): raise ValueError('Database must already exist')
        query=ScreeningQuery.model_validate_json(args.query.read_text(encoding='utf-8'))
        policy=ScreeningPolicy.model_validate_json(args.policy.read_text(encoding='utf-8')) if args.policy else ScreeningPolicy()
        with initialize_store(args.db) as store:
            result=rank_units_by_metadata(query,store,EmbeddingClient(),policy)
        print(result.model_dump_json(indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'status':'failed','error_code':getattr(exc,'code',type(exc).__name__)}))
        return 1


if __name__=='__main__':raise SystemExit(main())
