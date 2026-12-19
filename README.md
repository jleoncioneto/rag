# RAG interno da Xperiun

Chat interno em arquitetura RAG sobre os documentos de `docs/`, com uma plataforma Streamlit que mostra cada etapa do pipeline.

## Stack
- Python 3.12 em ambiente isolado (`.venv`)
- LangChain (loaders, splitter, integração com Chroma e OpenAI)
- Streamlit (visualização)
- OpenAI `text-embedding-3-small` (embeddings)
- Chroma em memória (sem servidor e sem persistência)
- Claude Opus 5.5 (`claude-opus-5-5`) pela API da Anthropic (geração)

## Como rodar
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # preencha OPENAI_API_KEY e ANTHROPIC_API_KEY
.venv\Scripts\streamlit run app.py
```

## Telas (uma por etapa)
| Tela | Onda | O que mostra |
|---|---|---|
| 0 · Visão geral | 1 | Configuração, status das chaves, pipeline |
| 1 · Documentos | 2 | Páginas lidas de `docs/` e o texto extraído |
| 2 · Chunks | 2 e 3 | Total de chunks, chunks por documento, tabela selecionável, overlap e vetor de embedding |
| 3 · Busca semântica | 4 | Pergunta → os 3 chunks mais similares (sem IA) e a mensagem que iria para o Claude |
| 4 · Chat (Generation) | 5 | Os K chunks aparecem primeiro, depois a resposta do Claude em streaming |

## Estrutura
```
app.py              # interface Streamlit
rag/config.py       # parâmetros (lidos do .env)
rag/ingest.py       # leitura dos documentos e chunking (350 / 40)
rag/retriever.py    # embeddings + Chroma em memória + busca
rag/generation.py   # system prompt + chamada ao Claude
```

O Chroma vive só enquanto o app estiver rodando: ao reiniciar, é preciso gerar os embeddings de novo (botão "Gerar embeddings agora").
