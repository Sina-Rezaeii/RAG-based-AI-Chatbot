from openai import OpenAI
from config import OPENAI_API_KEY, EMBEDDING_MODEL

_client = None

def get_client():
    global _client
    if _client is None:
        if not OPENAI_API_KEY:
            raise ValueError('OPENAI_API_KEY not set')
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client

def embed_texts(texts):
    if not texts:
        return []
    client = get_client()
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    # keep order
    by_idx = {e.index: e.embedding for e in resp.data}
    return [by_idx[i] for i in range(len(texts))]
