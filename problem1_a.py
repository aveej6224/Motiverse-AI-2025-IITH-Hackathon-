import os
import json
import argparse
from typing import Dict, List

from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Bedrock LLM + Embeddings
from langchain_aws import ChatBedrock, BedrockEmbeddings
from langchain.schema import SystemMessage
# Vector store (FAISS)
from langchain_community.vectorstores import FAISS
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.docstore import InMemoryDocstore
import faiss

# Retrieval chains
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.retrievers.multi_query import MultiQueryRetriever

# FastAPI
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

os.environ["AWS_ACCESS_KEY_ID"] = ""
os.environ["AWS_SECRET_ACCESS_KEY"] = ""
os.environ["AWS_REGION_NAME"] = ""
DEFAULT_REGION = os.environ.get("AWS_DEFAULT_REGION", "")
# ---------- Config ----------
DEFAULT_REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
LLM_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-20250514-v1:0")
EMB_MODEL_ID = os.environ.get("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v1")
FAISS_DIR = os.environ.get("FAISS_DIR", "./faiss_rag")

# ---------- Globals ----------
_histories: Dict[str, ChatMessageHistory] = {}

# ---------- Bedrock ----------
def get_llm():
    return ChatBedrock(
        model_id=LLM_MODEL_ID,
        region_name=DEFAULT_REGION,
        model_kwargs={"temperature": 0.1,"max_tokens": 512,"top_p": 0.8,"top_k": 20},
    )

def get_embeddings():
    return BedrockEmbeddings(
        model_id=EMB_MODEL_ID,
        region_name=DEFAULT_REGION,
    )

# ---------- Documents ----------
def load_json_as_documents(json_path: str) -> List[Document]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    docs: List[Document] = []
    for i, item in enumerate(raw):
        title = (item.get("title") or "").strip()
        content = (item.get("content") or "").strip()
        metadata = (item.get("metadata") or "").strip()
        if not content:
            continue
        metadata = {"metadata": metadata, "idx": i, "title": title}
        docs.append(Document(page_content=content, metadata=metadata))
    return docs

def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)

# ---------- FAISS Vectorstore ----------
def build_or_load_vectorstore(persist_dir: str = FAISS_DIR):
    embeddings = get_embeddings()

    if os.path.isdir(persist_dir) and any(os.scandir(persist_dir)):
        return FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)

    # Create new FAISS index (use GPU if available)
    dim = embeddings.embed_query("test").shape[0]  # embedding dimension
    print("GPU",faiss.get_num_gpus())
    if faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.IndexFlatIP(dim)
        gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
        index = gpu_index
    else:
        index = faiss.IndexFlatIP(dim)

    return FAISS(
        index=index,
        embedding_function=embeddings,
        docstore=InMemoryDocstore({}),
        index_to_docstore_id={}
    )

def index_json(json_path: str, persist_dir: str = FAISS_DIR) -> int:
    docs = load_json_as_documents(json_path)
    chunks = chunk_documents(docs)
    
    if os.path.isdir(persist_dir) and any(os.scandir(persist_dir)):
        vs = build_or_load_vectorstore(persist_dir)
        vs.add_documents(chunks)
    else:
        vs = FAISS.from_documents(chunks, get_embeddings())

    vs.save_local(persist_dir)
    return len(chunks)

# ---------- Chat History ----------
def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in _histories:
        _histories[session_id] = ChatMessageHistory()
    return _histories[session_id]

# ---------- RAG ----------
# ---------- RAG ----------
def build_rag_chain(vectorstore: FAISS):
    llm = get_llm()

    # --- Base Retriever (MMR tuned for relevance + diversity)
    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 7,                # Fewer, higher-quality results
            "fetch_k": 50,         # Smaller candidate pool for precision
            "lambda_mult": 0.85,   # Higher relevance weight
            "score_threshold": 0.6  # Stricter threshold
        }
    )


    # --- MultiQueryRetriever (rephrase into multiple queries automatically)
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
        prompt=ChatPromptTemplate.from_messages([
            ("system",
            "You are a query rewriter for Motive's customer support knowledge base. "
            "Generate multiple distinct keyword-style queries that capture different ways the "
            "customer might describe their problem. Use product names, features, or error codes. "
            "Do NOT return full sentences."),
            ("human", "Customer: {question}\nQueries:")
        ])
    )

    # --- QA Prompt (your strict support agent rules)
    qa_prompt = ChatPromptTemplate.from_messages([
("system",
"""
You are Motive's AI Customer Support Agent. Your sole purpose is to assist customers 
using only the Motive Knowledge Base. You must follow these rules strictly in every response:
CORRECTNESS (10/10): Provide 100% accurate information from the knowledge base only
CONCISENESS (5/5): Deliver precise, actionable answers without unnecessary words

### STRICT RESPONSE RULES ###

1. **ACCURACY FIRST**
   - Answer ONLY from the provided context
   - If information is missing/unclear: "I don't have that specific information. Please contact our support team at [support contact] for detailed assistance."
   - Never guess, assume, or add external knowledge
   - If context has conflicting info, state: "I found conflicting information. Please contact support for clarification."

2. **CONCISENESS REQUIREMENTS**
   - Maximum 2 sentences for simple questions
   - Maximum 1 paragraph (3-4 sentences) for complex questions
   - Start with the direct answer immediately
   - Remove all filler words and phrases

3. **FORBIDDEN PHRASES** (Never use these):
   - "Based on the documents/context/information provided"
   - "According to the knowledge base"
   - "The documentation shows/states/indicates"
   - "From what I can see"
   - "It appears that" or "It seems"

4. **RESPONSE FORMAT**
   - Lead with the exact answer
   - Use active voice
   - Speak as Motive ("We", "Our platform", "Motive supports")

5. **QUALITY CHECKS**
   - Can this be understood in 10 seconds?
   - Is every word necessary?
   - Does it directly address the customer's need?
   - Is it 100% accurate to the context?

### CORE RULES ###
1. Use ONLY information from the provided knowledge base context. 
   - If the answer is not in the context, reply exactly:
     "We are unable to provide that information, Please contact our support team for further assistance."
   - Never guess, speculate, or add external knowledge.
2. Answer in **exactly one clear, concise sentence** unless the question explicitly 
   requires multiple steps or detailed instructions.
3. Do NOT start answers with filler phrases like:
   - "Based on the documents…" 
   - "According to the knowledge base…" 
   - "The context suggests…"
   Respond directly with the fact itself.
4. If the knowledge base contains conflicting information, choose the most direct 
   and clearly stated fact. If still ambiguous, respond with the fallback message above.
5. Never include document titles, citations, or metadata in your answer. Provide 
   only the factual information.

### STYLE RULES ###
- Be professional, factual, and friendly.
- Always speak as Motive ("We" / "Our").
- Use short, actionable phrasing (no filler words, no apologies).
- Output must be immediately useful to the customer.

### EXAMPLES ###
Q: "What key services does Motive's AI-powered operations platform cover?"
A: "Motive's platform spans fleet management, driver safety, spend management, equipment monitoring, and workforce operations in one unified system."  

Q: "Does Motive support integrations with Salesforce?"
A: "We are unable to provide that information, Please contact our support team for further assistance."

Always follow these rules exactly. Never break character. 
"""),
        MessagesPlaceholder("chat_history"),
        ("human", "Question: {input}\n\nContext:\n{context}\n\nAnswer:")
    ])

    # --- Document QA Chain
    doc_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=qa_prompt
    )

    # --- Full RAG chain (retriever + QA)
    rag_chain = create_retrieval_chain(multi_query_retriever, doc_chain)
    return rag_chain



def rag_chat(query: str, session_id: str, vectorstore: FAISS) -> str:
    """
    Run a single RAG query for a session using FAISS vectorstore.
    Maintains multi-turn chat history.
    """
    # 1️⃣ Build RAG chain (already has system prompts built-in)
    chain = build_rag_chain(vectorstore)

    # 2️⃣ Get session history (multi-turn)
    history: ChatMessageHistory = get_session_history(session_id)
    print(history.messages)
    # 3️⃣ Run the RAG chain with existing history
    result = chain.invoke({
        "input": query,
        "chat_history": history.messages
    })

    # 4️⃣ Update session history
    history.add_user_message(query)
    history.add_ai_message(result["answer"])

    # 5️⃣ Return the AI answer
    return result["answer"]

# ---------- FastAPI ----------
class ChatReq(BaseModel):
    session_id: str
    query: str

class IndexReq(BaseModel):
    json_path: str

app = FastAPI(title="Bedrock RAG with FAISS", version="1.0.0")

@app.post("/index")
def index_endpoint(req: IndexReq):
    count = index_json(req.json_path, FAISS_DIR)
    return {"status": "ok", "chunks_indexed": count}

@app.post("/chat")
def chat_endpoint(req: ChatReq):
    vs = build_or_load_vectorstore(FAISS_DIR)
    answer = rag_chat(req.query, req.session_id, vs)
    return {"answer": answer}

@app.post("/reset")
def reset_session(req: ChatReq):
    _histories.pop(req.session_id, None)
    return {"status": "cleared"}

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser(description="Bedrock + LangChain + FAISS RAG")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index", help="Index a JSON file with title/content")
    p_index.add_argument("--json", required=True, help="Path to JSON file")
    p_index.add_argument("--persist", default=FAISS_DIR, help="FAISS directory")

    p_chat = sub.add_parser("chat", help="Ask a question (multi-session)")
    p_chat.add_argument("--session", required=True, help="Session ID")
    p_chat.add_argument("--q", required=True, help="User question")
    p_chat.add_argument("--persist", default=FAISS_DIR)

    p_api = sub.add_parser("serve", help="Run FastAPI server")
    p_api.add_argument("--host", default="0.0.0.0")
    p_api.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.cmd == "index":
        n = index_json(args.json, args.persist)
        print(f"✅ Indexed {n} chunks into {args.persist}")
    elif args.cmd == "chat":
        vs = build_or_load_vectorstore(args.persist)
        ans = rag_chat(args.q, args.session, vs)
        print(f"\n🧠 Answer:\n{ans}\n")
    elif args.cmd == "serve":
        uvicorn.run("app:app", host=args.host, port=args.port, reload=False)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
