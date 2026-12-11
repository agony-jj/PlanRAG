"""Manual API ingestion of a successful Document export manifest."""
import argparse
import json
from pathlib import Path
from planrag.services.document_export import load_documents
from planrag.services.embedding import EmbeddingClient
from planrag.services.vector_store import initialize_store, embed_and_store_documents


def main(argv=None):
    parser = argparse.ArgumentParser(description='API embedding and SQLite ingestion; input replaces complete snapshots of represented resources')
    parser.add_argument('documents', type=Path)
    parser.add_argument('--db', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        docs = load_documents(args.documents)
        with initialize_store(args.db) as store:
            result = embed_and_store_documents(docs, store, EmbeddingClient())
        print(json.dumps(result))
        return 0
    except Exception as exc:
        # Never echo raw network errors or input text.
        print(json.dumps({'status':'failed', 'error_code':getattr(exc,'code',type(exc).__name__)}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
