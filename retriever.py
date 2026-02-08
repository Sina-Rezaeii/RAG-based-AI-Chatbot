import chromadb
from chromadb.config import Settings
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME, DEFAULT_TOP_K, MAX_TOP_K
from embedding import embed_texts

def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings(anonymized_telemetry=False))
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as e:
        if 'does not exist' in str(e).lower():
            raise RuntimeError("Collection not found - run python index_corpus.py first") from e
        raise

def retrieve(query, top_k=DEFAULT_TOP_K, where=None):
    k = min(max(1, top_k), MAX_TOP_K)
    [qv] = embed_texts([query])
    coll = get_collection()
    opts = dict(query_embeddings=[qv], n_results=k, include=['documents', 'metadatas', 'distances'])
    if where:
        opts['where'] = where
    res = coll.query(**opts)
    docs = res['documents'][0]
    metas = res['metadatas'][0]
    dists = res['distances'][0]
    out = []
    for i in range(len(docs)):
        out.append({
            'content': docs[i],
            'source': metas[i].get('source', ''),
            'chunk_index': metas[i].get('chunk_index', 0),
            'distance': dists[i],
        })
    return out
