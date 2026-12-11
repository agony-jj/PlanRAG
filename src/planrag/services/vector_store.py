"""SQLite resource snapshots. Readers only see fully published generations."""
import json
import sqlite3
from functools import wraps
from pathlib import Path
from uuid import uuid4
import numpy as np
from planrag.schemas.ingestion import ChunkPolicy, MetadataTextPolicy
from planrag.schemas.annotation import TeachingDocument
from planrag.services.embedding import validate_embeddings
from planrag.services.ingestion_text import (as_teaching_document, split_document,
    flatten_metadata, build_metadata_texts, digest)


def read_snapshot(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        owned = not self.db.in_transaction
        if owned:
            self.db.execute('BEGIN')
        try:
            return method(self, *args, **kwargs)
        finally:
            if owned:
                self.db.rollback()  # Read-only snapshot, never writes.
    return wrapped


class SQLiteStore:
    def __init__(self, path, *, read_only=False):
        self.path = Path(path)
        if read_only:
            self.db = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)
            self.db.row_factory = sqlite3.Row
            self.db.execute('PRAGMA query_only=ON')
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS store_schema(version INTEGER NOT NULL);
        INSERT INTO store_schema SELECT 1 WHERE NOT EXISTS(SELECT 1 FROM store_schema);
        CREATE TABLE IF NOT EXISTS resources(resource_id TEXT PRIMARY KEY, generation TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS units(
          generation TEXT NOT NULL, unit_id TEXT NOT NULL, resource_id TEXT NOT NULL,
          signature TEXT NOT NULL, document_json TEXT NOT NULL, profile_json TEXT NOT NULL,
          PRIMARY KEY(generation,unit_id));
        CREATE INDEX IF NOT EXISTS units_resource ON units(resource_id);
        CREATE TABLE IF NOT EXISTS chunks(
          generation TEXT NOT NULL, chunk_id TEXT NOT NULL, unit_id TEXT NOT NULL,
          chunk_json TEXT NOT NULL, PRIMARY KEY(generation,chunk_id),
          FOREIGN KEY(generation,unit_id) REFERENCES units ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS unit_field_embeddings(
          generation TEXT NOT NULL, unit_id TEXT NOT NULL, field_name TEXT NOT NULL,
          text TEXT NOT NULL, vector BLOB NOT NULL, dimensions INTEGER NOT NULL,
          PRIMARY KEY(generation,unit_id,field_name),
          FOREIGN KEY(generation,unit_id) REFERENCES units ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS chunk_embeddings(
          generation TEXT NOT NULL, chunk_id TEXT NOT NULL, vector BLOB NOT NULL,
          dimensions INTEGER NOT NULL, PRIMARY KEY(generation,chunk_id),
          FOREIGN KEY(generation,chunk_id) REFERENCES chunks ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS ingestion_runs(
          run_id TEXT PRIMARY KEY, status TEXT NOT NULL, error_code TEXT,
          created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        ''')
        if self.db.execute('SELECT version FROM store_schema').fetchone()[0] != 1:
            raise ValueError('Unsupported store schema')

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _active_units(self, filters=None):
        filters = filters or {}
        allowed = {'resource_id', 'subject', 'grade', 'resource_type', 'teaching_role', 'teaching_method'}
        if not set(filters) <= allowed or any(not isinstance(v,str) or not v.strip() for v in filters.values()):
            raise ValueError('Unsupported hard filter or empty filter value')
        clauses, values = [], []
        for key, value in filters.items():
            clauses.append('json_extract(u.document_json, ?) = ?')
            values.extend(['$.metadata.' + key, value])
        sql = '''SELECT u.* FROM units u JOIN resources r
          ON u.resource_id=r.resource_id AND u.generation=r.generation'''
        if clauses:
            sql += ' WHERE ' + ' AND '.join(clauses)
        return self.db.execute(sql + ' ORDER BY u.unit_id',values).fetchall()

    @read_snapshot
    def get_unit(self, unit_id):
        rows = [r for r in self._active_units() if r['unit_id'] == unit_id]
        if len(rows) > 1:
            raise ValueError('Ambiguous unit identity')
        return TeachingDocument.model_validate_json(rows[0]['document_json']) if rows else None

    def _vector(self, blob, dimensions):
        try:
            vector = np.frombuffer(blob, dtype='<f4').copy()
            return validate_embeddings([vector], 1, dimensions)[0]
        except ValueError:
            raise ValueError('Corrupt stored vector') from None

    @read_snapshot
    def load_unit_field_vectors(self, filters=None, *, profile=None):
        filters = filters or {}
        if not set(filters) <= {'resource_id', 'subject', 'grade', 'resource_type', 'teaching_role', 'teaching_method'}:
            raise ValueError('Unsupported filter')
        result = []
        for row in self._active_units(filters):
            doc = TeachingDocument.model_validate_json(row['document_json'])
            if any(doc.metadata.model_dump().get(k) != v for k,v in filters.items()):
                continue
            actual = json.loads(row['profile_json'])
            if profile is not None and actual != profile:
                continue
            fields = self.db.execute('SELECT * FROM unit_field_embeddings WHERE generation=? AND unit_id=?',
                                     (row['generation'], row['unit_id'])).fetchall()
            if any(f['dimensions'] != actual['dimensions'] for f in fields):
                raise ValueError('Stored field vector dimension mismatch')
            result.append({'unit_id': row['unit_id'], 'resource_id': row['resource_id'],
                           'generation': row['generation'], 'signature': row['signature'],
                           'metadata': doc.metadata.model_dump(), 'profile': actual,
                           'field_vectors': {f['field_name']: self._vector(f['vector'], f['dimensions']) for f in fields}})
        self._check_profiles(result)
        return result

    @staticmethod
    def _check_profiles(records):
        if len({digest(r['profile']) for r in records}) > 1:
            raise ValueError('Mixed embedding profiles; specify a compatible profile')

    @read_snapshot
    def load_candidate_chunks(self, unit_ids, *, profile=None):
        wanted = set(unit_ids)
        result = []
        for unit in self._active_units():
            if unit['unit_id'] not in wanted:
                continue
            actual = json.loads(unit['profile_json'])
            if profile is not None and actual != profile:
                raise ValueError('Candidate embedding profile mismatch')
            rows = self.db.execute('''SELECT c.chunk_json,e.vector,e.dimensions FROM chunks c
              JOIN chunk_embeddings e USING(generation,chunk_id) WHERE c.generation=? AND c.unit_id=?''',
              (unit['generation'], unit['unit_id'])).fetchall()
            for row in rows:
                if row['dimensions'] != actual['dimensions']:
                    raise ValueError('Stored content vector dimension mismatch')
                result.append({**json.loads(row['chunk_json']), 'profile': actual,
                               'vector': self._vector(row['vector'], row['dimensions'])})
        self._check_profiles(result)
        return sorted(result, key=lambda r:(r['unit_id'], r['chunk_index']))

    def delete_resource(self, resource_id):
        with self.db:
            self.db.execute('DELETE FROM resources WHERE resource_id=?', (resource_id,))
            self.db.execute('DELETE FROM units WHERE resource_id=?', (resource_id,))


def initialize_store(db_path):
    return SQLiteStore(db_path)


def embed_and_store_documents(documents, store, embedder, *, chunk_policy=None, metadata_policy=None):
    """Input is the COMPLETE snapshot of every resource represented in documents.

    Atomic publication for the whole call; removed units of those resources are deleted.
    Other resources remain untouched. Empty input is a no-op; use delete_resource to delete.
    """
    docs = [as_teaching_document(d) for d in documents]
    if len({d.metadata.unit_id for d in docs}) != len(docs):
        raise ValueError('Duplicate unit_id in input')
    cp, mp = chunk_policy or ChunkPolicy(), metadata_policy or MetadataTextPolicy()
    profile = embedder.profile
    dimensions = profile['dimensions']
    snapshot_ids = {d.metadata.resource_id for d in docs}
    # A unit ID is globally unique, even across resources.
    old = {r['unit_id']: r for r in store._active_units()}
    if any(d.metadata.unit_id in old and old[d.metadata.unit_id]['resource_id'] != d.metadata.resource_id for d in docs):
        raise ValueError('Unit ID belongs to another resource')
    if not docs:
        return {'units': 0, 'reused_units': 0, 'encoded_texts': 0}
    run_id = uuid4().hex
    with store.db:
        store.db.execute('INSERT INTO ingestion_runs(run_id,status) VALUES(?,?)', (run_id,'running'))
    prepared, encoded, reused = [], 0, 0
    try:
        for doc in docs:
            sig = digest([doc.model_dump(), cp.model_dump(), mp.model_dump(), profile])
            previous = old.get(doc.metadata.unit_id)
            if previous is not None and previous['signature'] == sig:
                # Read/validate vectors before reuse; corrupt data cannot be republished.
                fields = store.db.execute('SELECT * FROM unit_field_embeddings WHERE generation=? AND unit_id=?',
                    (previous['generation'], doc.metadata.unit_id)).fetchall()
                chunks = store.load_candidate_chunks([doc.metadata.unit_id], profile=profile)
                texts = build_metadata_texts(flatten_metadata(doc.metadata), mp)
                expected_chunks = split_document(doc, cp)
                if set(texts) != {f['field_name'] for f in fields} or [c['chunk_id'] for c in chunks] != [c.chunk_id for c in expected_chunks]:
                    raise ValueError('Incomplete stored snapshot')
                fv = {f['field_name']:store._vector(f['vector'], f['dimensions']) for f in fields}
                validate_embeddings(list(fv.values()), len(fv), dimensions)
                cv = [c['vector'] for c in chunks]
                reused += 1
            else:
                texts = build_metadata_texts(flatten_metadata(doc.metadata), mp)
                expected_chunks = split_document(doc, cp)
                values = list(texts.values()) + [c.page_content for c in expected_chunks]
                vectors = validate_embeddings(embedder.embed_texts(values, purpose='document'), len(values), dimensions)
                fv, cv = dict(zip(texts, vectors[:len(texts)])), vectors[len(texts):]
                encoded += len(values)
            prepared.append((doc, sig, texts, fv, expected_chunks, cv))
        if reused == len(docs) and {uid for uid, row in old.items() if row['resource_id'] in snapshot_ids} == {d.metadata.unit_id for d in docs}:
            with store.db:
                store.db.execute('UPDATE ingestion_runs SET status=? WHERE run_id=?', ('success', run_id))
            return {'run_id': run_id, 'units': len(docs), 'reused_units': reused,
                    'encoded_texts': encoded, 'reconciled': True}
        generation = uuid4().hex
        with store.db:
            for doc, sig, texts, fv, chunks, cv in prepared:
                uid = doc.metadata.unit_id
                store.db.execute('INSERT INTO units VALUES(?,?,?,?,?,?)', (generation, uid,
                    doc.metadata.resource_id, sig, doc.model_dump_json(), json.dumps(profile, sort_keys=True)))
                for field, vector in fv.items():
                    vector = validate_embeddings([vector], 1, dimensions)[0]
                    store.db.execute('INSERT INTO unit_field_embeddings VALUES(?,?,?,?,?,?)',
                        (generation, uid, field, texts[field], vector.tobytes(), dimensions))
                for chunk, vector in zip(chunks, cv):
                    vector = validate_embeddings([vector], 1, dimensions)[0]
                    store.db.execute('INSERT INTO chunks VALUES(?,?,?,?)',
                        (generation, chunk.chunk_id, uid, chunk.model_dump_json()))
                    store.db.execute('INSERT INTO chunk_embeddings VALUES(?,?,?,?)',
                        (generation, chunk.chunk_id, vector.tobytes(), dimensions))
            for rid in snapshot_ids:
                store.db.execute('INSERT INTO resources VALUES(?,?) ON CONFLICT(resource_id) DO UPDATE SET generation=excluded.generation', (rid,generation))
                store.db.execute('DELETE FROM units WHERE resource_id=? AND generation<>?', (rid,generation))
            store.db.execute('UPDATE ingestion_runs SET status=? WHERE run_id=?', ('success',run_id))
    except BaseException as exc:
        with store.db:
            store.db.execute('UPDATE ingestion_runs SET status=?,error_code=? WHERE run_id=?',
                             ('failed',type(exc).__name__,run_id))
        raise
    return {'run_id':run_id, 'units':len(docs), 'reused_units':reused, 'encoded_texts':encoded}


def load_unit_field_vectors(store, filters=None, **kwargs):
    return store.load_unit_field_vectors(filters, **kwargs)


def load_candidate_chunks(store, unit_ids, **kwargs):
    return store.load_candidate_chunks(unit_ids, **kwargs)


def get_unit(store, unit_id):
    return store.get_unit(unit_id)


def delete_resource(store, resource_id):
    return store.delete_resource(resource_id)
