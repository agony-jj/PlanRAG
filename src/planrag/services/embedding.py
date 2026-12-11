"""DashScope native dense embedding; no persistence or query logging."""
import time
from typing import Literal
from urllib.parse import urlsplit
import httpx
import numpy as np
from planrag.config import Settings
from planrag.services.ingestion_text import digest, flatten_metadata, build_metadata_texts


class EmbeddingError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(f'Embedding failed: {code}')


def validate_embeddings(vectors, expected_count, dimensions=1024):
    try:
        array = np.asarray(vectors, dtype='<f4')
    except (ValueError, TypeError, OverflowError):
        raise EmbeddingError('invalid_vectors') from None
    if expected_count == 0 and array.size == 0:
        return np.empty((0, dimensions), dtype='<f4')
    if (array.shape != (expected_count, dimensions) or not np.isfinite(array).all()
            or np.any(np.linalg.norm(array.astype('float64'), axis=1) == 0)):
        raise EmbeddingError('invalid_vectors')
    return array


class EmbeddingClient:
    def __init__(self, settings=None, *, transport=None, sleep=time.sleep):
        self.settings = settings or Settings()
        self.transport, self.sleep = transport, sleep
        self.calls = []  # Safe summaries only, never input text, headers or credentials.

    @property
    def profile(self):
        return {'provider': 'dashscope-native', 'model': self.settings.embedding_model,
                'dimensions': self.settings.embedding_dimensions,
                'endpoint': self.settings.embedding_base_url.rstrip('/'),
                'encoding_version': 'dense-native-1'}

    def embed_texts(self, texts, purpose: Literal['document', 'query'] = 'document'):
        texts = list(texts)
        if purpose not in ('document', 'query'):
            raise ValueError('Invalid embedding purpose')
        if any(not isinstance(t, str) or not t.strip() or
               len(t.encode('utf-8')) > self.settings.embedding_max_input_bytes for t in texts):
            raise EmbeddingError('invalid_or_oversized_input')
        if not texts:
            return validate_embeddings([], 0, self.settings.embedding_dimensions)
        url = self.settings.embedding_base_url.rstrip('/')
        parts = urlsplit(url)
        if (parts.scheme != 'https' or not parts.hostname or parts.username or parts.password
                or parts.query or parts.fragment or not parts.path.endswith('/api/v1')):
            raise ValueError('Embedding base URL must be an HTTPS native /api/v1 endpoint')
        key = self.settings.require_api_key('dashscope').get_secret_value()
        vectors = []
        with httpx.Client(transport=self.transport, follow_redirects=False,
                          timeout=self.settings.request_timeout_seconds) as client:
            for start in range(0, len(texts), self.settings.embedding_batch_size):
                batch = texts[start:start + self.settings.embedding_batch_size]
                for attempt in range(self.settings.max_retries + 1):
                    code, retryable = None, False
                    try:
                        response = client.post(url + '/services/embeddings/text-embedding/text-embedding',
                            headers={'Authorization': 'Bearer ' + key}, json={
                            'model': self.settings.embedding_model, 'input': {'texts': batch},
                            'parameters': {'text_type': purpose,
                                'dimension': self.settings.embedding_dimensions, 'output_type': 'dense'}})
                        if response.status_code != 200:
                            code = 'http_' + str(response.status_code)
                            retryable = response.status_code in (408, 429) or response.status_code >= 500
                        else:
                            try:
                                payload = response.json()
                                items = payload['output']['embeddings']
                                indices = [i['text_index'] for i in items]
                                if any(type(i) is not int for i in indices) or sorted(indices) != list(range(len(batch))):
                                    raise ValueError('Invalid indices')
                                array = validate_embeddings([i['embedding'] for i in sorted(items, key=lambda x:x['text_index'])],
                                                            len(batch), self.settings.embedding_dimensions)
                            except (KeyError, TypeError, ValueError, EmbeddingError):
                                code = 'invalid_response'
                            else:
                                vectors.extend(array.tolist())
                    except httpx.TimeoutException:
                        code, retryable = 'timeout', True
                    except httpx.TransportError:
                        code, retryable = 'transport', True
                    self.calls.append({'count': len(batch), 'purpose': purpose, 'attempt': attempt + 1,
                                       'error_code': code})
                    if code is None:
                        break
                    if not retryable or attempt == self.settings.max_retries:
                        raise EmbeddingError(code) from None
                    self.sleep(min(2 ** attempt, 4))
        return validate_embeddings(vectors, len(texts), self.settings.embedding_dimensions)

    def embed_query(self, query):
        return self.embed_texts([query], purpose='query')[0]

    def embed_query_metadata(self, query_metadata, policy=None):
        texts = build_metadata_texts(flatten_metadata(query_metadata), policy)
        vectors = self.embed_texts(list(texts.values()), purpose='query')
        return dict(zip(texts, vectors))


def embed_texts(texts, *, client=None, purpose='document'):
    return (client or EmbeddingClient()).embed_texts(texts, purpose)


def embed_query(query, *, client=None):
    return (client or EmbeddingClient()).embed_query(query)


def embed_query_metadata(metadata, *, client=None, policy=None):
    return (client or EmbeddingClient()).embed_query_metadata(metadata, policy)
