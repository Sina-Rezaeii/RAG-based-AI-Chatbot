import os
from flask import Flask, request, jsonify, send_from_directory
from openai import OpenAI
from config import OPENAI_API_KEY, DEFAULT_TOP_K, CHAT_MODEL
from retriever import retrieve

app = Flask(__name__, static_folder='static', static_url_path='')
openai_client = None

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

def get_openai():
    global openai_client
    if openai_client is None:
        if not OPENAI_API_KEY:
            raise ValueError('OPENAI_API_KEY is not set')
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return openai_client

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about driving rules in England.
Use only the provided context from the official driving rules corpus. If the context does not contain enough information, say so.
Keep answers clear and accurate. When relevant, mention that rules may change and advise checking gov.uk for the latest."""

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json() or {}
    message = (data.get('message') or '').strip()
    if not message:
        return jsonify({'error': 'message is required'}), 400

    top_k = data.get('top_k')
    if top_k is not None:
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            top_k = DEFAULT_TOP_K
    else:
        top_k = DEFAULT_TOP_K

    where = None
    if data.get('source'):
        where = {'source': data['source']}

    try:
        chunks = retrieve(query=message, top_k=top_k, where=where)
    except Exception as e:
        return jsonify({'error': 'Retrieval failed: ' + str(e)}), 500

    context = '\n\n---\n\n'.join(c['content'] for c in chunks)
    if not context.strip():
        context = '(No relevant passages found.)'

    try:
        client = get_openai()
        r = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {'role': 'system', 'content': SYSTEM_PROMPT + '\n\nContext:\n' + context},
                {'role': 'user', 'content': message},
            ],
        )
        answer = r.choices[0].message.content
    except Exception as e:
        return jsonify({'error': 'OpenAI API failed: ' + str(e)}), 500

    sources = [{'source': c['source'], 'chunk_index': c['chunk_index']} for c in chunks]
    return jsonify({'answer': answer, 'sources': sources})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
