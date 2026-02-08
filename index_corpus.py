import chromadb
from chromadb.config import Settings
from pathlib import Path
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME, DOCUMENTS_DIR
from chunking import chunk_text, load_documents_from_dir
from embedding import embed_texts

def index_corpus(force_recreate=False):
    doc_dir = Path(DOCUMENTS_DIR)
    docs = load_documents_from_dir(doc_dir)
    if not docs:
        print('No .txt in', doc_dir)
        return

    all_chunks = []
    metadatas = []
    ids = []
    for content, src in docs:
        chks = chunk_text(content)
        for i, chk in enumerate(chks):
            ids.append(f'{src}__{i}')
            all_chunks.append(chk)
            metadatas.append({'source': src, 'chunk_index': i})

    if not all_chunks:
        print('No chunks')
        return

    # embed in batches
    all_embs = []
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        all_embs.extend(embed_texts(batch))

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=Settings(anonymized_telemetry=False))
    if force_recreate:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    coll = client.get_or_create_collection(name=COLLECTION_NAME, metadata={'description': 'driving rules'})
    coll.upsert(ids=ids, documents=all_chunks, metadatas=metadatas, embeddings=all_embs)
    print('Indexed', len(all_chunks), 'chunks from', len(docs), 'doc(s)')

if __name__ == '__main__':
    index_corpus(force_recreate=True)
