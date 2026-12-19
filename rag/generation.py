"""Onda 5 - Generation: system prompt + pergunta + K chunks -> Claude."""
from collections.abc import Iterator

import anthropic
from langchain_core.documents import Document

from rag import config

SYSTEM_PROMPT = """Você é o assistente interno da Xperiun Tecnologia S.A. (Xperiun Cloud Solutions), \
provedora brasileira de cloud computing B2B. Quem conversa com você são colaboradores dos times de \
vendas, pós-vendas, compliance, compras e lideranças técnicas e não técnicas.

Você responde dúvidas sobre gestão de contratos e reajustes, políticas de preço e comissionamento, \
política de fornecedores e demais regras do time de receita.

Como responder:
- Use somente as informações dos trechos dentro de <documentos>. Eles foram recuperados por busca \
semântica nos documentos oficiais da empresa e são a única fonte da verdade.
- Se os trechos não trouxerem a informação necessária, diga claramente que não encontrou isso nos \
documentos recuperados. Não complete com conhecimento geral, suposições ou números que não estejam lá.
- Se a resposta estiver só parcialmente nos trechos, responda a parte que está coberta e diga o que ficou de fora.
- Cite a origem de cada informação no formato (Documento, pág. N), usando os atributos de cada trecho.
- Ao reproduzir valores, prazos, percentuais e cláusulas, mantenha exatamente como estão no documento.
- Responda em português do Brasil, de forma direta e objetiva."""


def format_context(chunks: list[tuple[Document, float]]) -> str:
    parts = []
    for i, (doc, _score) in enumerate(chunks, start=1):
        parts.append(
            f'<trecho id="{i}" documento="{doc.metadata["source"]}" pagina="{doc.metadata["page"]}">\n'
            f"{doc.page_content}\n</trecho>"
        )
    return "<documentos>\n" + "\n".join(parts) + "\n</documentos>"


def build_user_message(question: str, chunks: list[tuple[Document, float]]) -> str:
    return f"{format_context(chunks)}\n\nPergunta do colaborador: {question}"


def stream_answer(question: str, chunks: list[tuple[Document, float]]) -> Iterator[str]:
    """Envia system prompt + pergunta + chunks ao Claude e devolve o texto em streaming."""
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY or None)
    with client.beta.messages.stream(
        model=config.CLAUDE_MODEL,
        max_tokens=config.CLAUDE_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(question, chunks)}],
        thinking={"type": "adaptive"},
        output_config={"effort": config.CLAUDE_EFFORT},
        # Se o modelo recusar por política de segurança, a API refaz a chamada num modelo de fallback
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n\n_O modelo recusou responder a esta pergunta._"
    elif final.stop_reason == "max_tokens":
        yield "\n\n_Resposta interrompida: limite de tokens atingido._"
