"""Plataforma de visualização do RAG da Xperiun (Streamlit).

Execute com:  .venv\\Scripts\\streamlit run app.py
"""
import logging

import pandas as pd
import streamlit as st

from rag import config
from rag.generation import SYSTEM_PROMPT, build_user_message, stream_answer
from rag.ingest import list_source_files, load_documents, split_documents
from rag.retriever import build_vectorstore, search

st.set_page_config(page_title="Xperiun · RAG interno", layout="wide")
logger = logging.getLogger("rag.app")


# ---------------------------------------------------------------- cache / estado
@st.cache_data(show_spinner="Lendo documentos de docs/...")
def get_pages():
    return load_documents()


@st.cache_data(show_spinner="Gerando chunks...")
def get_chunks(chunk_size: int, chunk_overlap: int):
    return split_documents(get_pages(), chunk_size, chunk_overlap)


@st.cache_resource(show_spinner="Gerando embeddings e carregando o Chroma em memória...")
def get_store(chunk_size: int, chunk_overlap: int, embedding_model: str):
    return build_vectorstore(get_chunks(chunk_size, chunk_overlap))


def chunks():
    return get_chunks(config.CHUNK_SIZE, config.CHUNK_OVERLAP)


def store_ready() -> bool:
    return st.session_state.get("store_ready", False)


def store():
    return get_store(config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.EMBEDDING_MODEL)


def overlap_with(prev_text: str, text: str) -> str:
    """Maior sufixo do chunk anterior que também é prefixo do chunk atual."""
    for size in range(min(len(prev_text), len(text)), 0, -1):
        if prev_text.endswith(text[:size]):
            return text[:size]
    return ""


def render_chunk_cards(results):
    for rank, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**#{rank} · {meta['source']}** · pág. {meta['page']} · `{meta['chunk_id']}`")
            c2.metric("Similaridade", f"{score:.3f}")
            st.text(doc.page_content)


def require_store() -> bool:
    if not config.OPENAI_API_KEY:
        st.error("OPENAI_API_KEY não configurada no .env. Ela é necessária para gerar os embeddings.")
        return False
    if not store_ready():
        st.info("Os embeddings ainda não foram gerados nesta sessão.")
        if st.button("Gerar embeddings agora", type="primary"):
            store()
            st.session_state.store_ready = True
            st.rerun()
        return False
    return True


# ---------------------------------------------------------------- telas
def page_overview():
    st.title("Etapa 0 · Visão geral")
    st.caption("Chat interno da Xperiun em arquitetura RAG. Cada etapa do pipeline tem sua própria tela.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chunk size", config.CHUNK_SIZE)
    c2.metric("Overlap", config.CHUNK_OVERLAP)
    c3.metric("Top-K", config.TOP_K)
    c4.metric("Documentos em docs/", len(list_source_files()))

    st.subheader("Configuração")
    st.table(pd.DataFrame(
        [
            ("Embeddings", config.EMBEDDING_MODEL),
            ("Banco vetorial", f"Chroma em memória · coleção `{config.CHROMA_COLLECTION}` · cosseno"),
            ("LLM", config.CLAUDE_MODEL),
            ("Effort do Claude", config.CLAUDE_EFFORT),
            ("OPENAI_API_KEY", "configurada" if config.OPENAI_API_KEY else "ausente"),
            ("ANTHROPIC_API_KEY", "configurada" if config.ANTHROPIC_API_KEY else "ausente"),
            ("Embeddings nesta sessão", "gerados" if store_ready() else "ainda não gerados"),
        ],
        columns=["Item", "Valor"],
    ).set_index("Item"))

    st.subheader("Pipeline")
    st.markdown(
        "1. **Documentos**: leitura dos arquivos de `docs/`\n"
        "2. **Chunks**: quebra em pedaços de 350 caracteres com overlap de 40 e embeddings\n"
        "3. **Busca semântica (Augmented)**: pergunta → 3 chunks mais similares, sem IA\n"
        "4. **Chat (Generation)**: chunks recuperados + pergunta → Claude"
    )


def page_documents():
    st.title("Etapa 1 · Documentos")
    pages = get_pages()
    df = pd.DataFrame([
        {"Documento": p.metadata["source"], "Página": p.metadata["page"], "Caracteres": len(p.page_content)}
        for p in pages
    ])
    st.metric("Páginas lidas", len(pages))
    st.dataframe(
        df.groupby("Documento").agg(Páginas=("Página", "count"), Caracteres=("Caracteres", "sum")),
        width="stretch",
    )

    options = [f"{p.metadata['source']} · pág. {p.metadata['page']}" for p in pages]
    choice = st.selectbox("Ver texto extraído de", options)
    st.text_area("Texto extraído", pages[options.index(choice)].page_content, height=400)


def page_chunks():
    st.title("Etapa 2 · Chunks")
    all_chunks = chunks()

    df = pd.DataFrame([
        {
            "chunk_id": c.metadata["chunk_id"],
            "Documento": c.metadata["source"],
            "Página": c.metadata["page"],
            "Caracteres": c.metadata["n_chars"],
            "Início do texto": c.page_content[:90].replace("\n", " ") + "...",
        }
        for c in all_chunks
    ])

    c1, c2, c3 = st.columns(3)
    c1.metric("Total de chunks", len(all_chunks))
    c2.metric("Média de caracteres", f"{df['Caracteres'].mean():.0f}")
    c3.metric("Maior chunk", int(df["Caracteres"].max()))

    st.subheader("Chunks por documento")
    st.bar_chart(df.groupby("Documento").size().rename("chunks"), horizontal=True)

    st.subheader("Todos os chunks")
    docs = ["Todos"] + sorted(df["Documento"].unique())
    doc_filter = st.selectbox("Filtrar por documento", docs)
    view = df if doc_filter == "Todos" else df[df["Documento"] == doc_filter]
    event = st.dataframe(
        view, width="stretch", hide_index=True,
        on_select="rerun", selection_mode="single-row", height=350,
    )

    selected_rows = event.selection.rows
    if not selected_rows:
        st.caption("Selecione uma linha da tabela para ver o chunk completo.")
        return

    idx = int(view.index[selected_rows[0]])
    chunk = all_chunks[idx]
    st.subheader(f"Chunk `{chunk.metadata['chunk_id']}`")
    left, right = st.columns([3, 2])
    with left:
        st.text_area("Conteúdo", chunk.page_content, height=220)
        prev = all_chunks[idx - 1] if idx > 0 else None
        if prev and prev.metadata["source"] == chunk.metadata["source"] and prev.metadata["page"] == chunk.metadata["page"]:
            shared = overlap_with(prev.page_content, chunk.page_content)
            st.markdown(f"**Overlap com o chunk anterior** ({len(shared)} caracteres):")
            st.code(shared or "(sem sobreposição: o corte caiu num separador natural)", language=None)
    with right:
        st.json(chunk.metadata)
        st.markdown("**Embedding**")
        if store_ready():
            emb = store().get(ids=[chunk.metadata["chunk_id"]], include=["embeddings"])["embeddings"][0]
            st.write(f"Dimensão: {len(emb)}")
            st.code(", ".join(f"{v:.5f}" for v in emb[:10]) + ", ...", language=None)
        else:
            require_store()


def page_search():
    st.title("Etapa 3 · Busca semântica (Augmented)")
    st.caption(f"Sem IA: a pergunta vira embedding e o Chroma devolve os {config.TOP_K} chunks mais similares.")
    if not require_store():
        return

    question = st.text_input("Pergunta", placeholder="Ex.: Qual índice pode ser usado no reajuste de fornecedores?")
    if question:
        results = search(store(), question, k=config.TOP_K)
        st.subheader(f"Top {len(results)} chunks")
        render_chunk_cards(results)
        with st.expander("Mensagem que seria enviada ao Claude na etapa de Generation"):
            st.markdown("**System prompt**")
            st.code(SYSTEM_PROMPT, language=None)
            st.markdown("**Mensagem do usuário**")
            st.code(build_user_message(question, results), language="xml")


def page_chat():
    st.title("Etapa 4 · Chat (Generation)")
    st.caption(f"Pergunta → {config.TOP_K} chunks (mostrados primeiro) → {config.CLAUDE_MODEL}.")
    if not require_store():
        return
    if not config.ANTHROPIC_API_KEY:
        st.error("ANTHROPIC_API_KEY não configurada no .env.")
        return

    history = st.session_state.setdefault("chat", [])
    if history and st.button("Limpar conversa"):
        history.clear()
        st.rerun()

    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            with st.expander(f"{len(turn['chunks'])} chunks recuperados", expanded=False):
                render_chunk_cards(turn["chunks"])
            st.markdown(turn["answer"])

    question = st.chat_input("Pergunte sobre contratos, preços, comissões, fornecedores...")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        results = search(store(), question, k=config.TOP_K)
        with st.expander(f"{len(results)} chunks recuperados", expanded=True):
            render_chunk_cards(results)
        try:
            answer = st.write_stream(stream_answer(question, results))
        except Exception:
            # Detalhes técnicos vão só para o log do servidor, não para a tela
            logger.exception("Falha ao chamar o Claude")
            st.error("Não foi possível gerar a resposta agora. Tente novamente; se persistir, verifique o log do servidor.")
            return
    history.append({"question": question, "chunks": results, "answer": answer})


PAGES = {
    "0 · Visão geral": page_overview,
    "1 · Documentos": page_documents,
    "2 · Chunks": page_chunks,
    "3 · Busca semântica": page_search,
    "4 · Chat (Generation)": page_chat,
}

with st.sidebar:
    st.header("RAG Xperiun")
    page = st.radio("Etapa", list(PAGES))
    st.divider()
    st.caption("O Chroma vive só em memória: ao parar o app, os embeddings são descartados.")

PAGES[page]()
