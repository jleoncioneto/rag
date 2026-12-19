# Documentação do projeto RAG

## Objetivo e escopo

Chat interno da Xperiun para consultar contratos, reajustes, políticas de preços e fornecedores e regras do time de receita. O público inclui vendas, pós-vendas, compliance, compras e lideranças. Os trechos recuperados devem aparecer antes da resposta para permitir conferir sua origem.

Os requisitos estão em `PRD.md` e `SPEC.md` no projeto local. `docs/` contém a fonte documental do RAG; `contexto/` contém o contexto institucional. O conteúdo dessas pastas não acompanha esta publicação de documentação.

## Implementação existente

O projeto local contém uma interface Streamlit em `app.py` e módulos em `rag/`. Esta documentação descreve o código inspecionado; não representa uma validação das chamadas às APIs.

| Módulo | Responsabilidade |
|---|---|
| `rag/config.py` | Carregar `.env` e parâmetros |
| `rag/ingest.py` | Ler PDF, TXT e Markdown e dividir o texto |
| `rag/retriever.py` | Gerar embeddings, criar Chroma em memória e consultar similaridade |
| `rag/generation.py` | Montar contexto, instruções e resposta via Anthropic |
| `app.py` | Exibir documentos, chunks, busca e chat |

## Fluxo

```mermaid
flowchart TD
    A[Documentos locais] --> B[Extração de texto por página]
    B --> C[Chunks de 350 caracteres com overlap de 40]
    C --> D[Embeddings OpenAI]
    D --> E[Chroma em memória]
    F[Pergunta] --> E
    E --> G[Exibição dos 3 trechos recuperados]
    G --> H[Pergunta e trechos enviados ao Claude]
    H --> I[Resposta com referências]
```

O splitter usa separadores naturais; o tamanho e a sobreposição efetivos podem variar. Os chunks incluem metadados de documento, página e identificador. O índice não persiste após encerrar o processo. O contexto institucional não é automaticamente indexado: a ingestão usa a pasta configurada em `DOCS_DIR`.

## Execução local

Estes comandos pressupõem acesso ao código e ao arquivo `requirements.txt` do projeto local. Esta publicação contém somente documentação.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Preencha as chaves no .env antes de iniciar.
.venv\Scripts\streamlit run app.py
```

Coloque documentos autorizados em `docs/`. Na interface, confira os documentos e chunks, clique em **Gerar embeddings agora**, faça uma busca e confira os três resultados. Depois use o chat para gerar a resposta.

## Configuração

| Variável | Padrão no código / finalidade |
|---|---|
| `OPENAI_API_KEY` | Chave para embeddings; sem padrão preenchido |
| `ANTHROPIC_API_KEY` | Chave para geração; sem padrão preenchido |
| `DOCS_DIR` | `docs` |
| `CHUNK_SIZE` | `350` caracteres |
| `CHUNK_OVERLAP` | `40` caracteres |
| `EMBEDDING_MODEL` | `text-embedding-3-small` |
| `CHROMA_COLLECTION` | `xperiun_docs` |
| `TOP_K` | `3` |
| `CLAUDE_MODEL` | `claude-opus-5-5` |
| `CLAUDE_MAX_TOKENS` | `16000` |
| `CLAUDE_EFFORT` | `medium` |

O identificador Claude acima é o valor solicitado na SPEC e presente no código. Sua disponibilidade na API não foi verificada nesta entrega.

## Ondas e critérios de conferência

1. Plataforma: abrir a visão geral e conferir configuração e status das chaves.
2. Ingestão: visualizar texto extraído e chunks dos documentos locais.
3. Inspeção: selecionar chunks e conferir conteúdo, origem e sobreposição.
4. Recuperação: enviar uma pergunta e visualizar até três chunks, sem chamar o modelo de geração.
5. Geração: exibir os chunks primeiro e então a resposta fundamentada com referências de documento e página.

O prompt orienta a informar quando os trechos não contêm a resposta e a preservar valores e cláusulas. Essa instrução precisa ser avaliada com perguntas e documentos reais; não garante ausência de erros do modelo.

## Operação e limites

- A geração de embeddings envia texto à OpenAI; a geração de respostas envia pergunta e trechos à Anthropic.
- Mantenha credenciais em `.env`, fora do Git. Use apenas documentos autorizados para processamento externo.
- Após alterar documentos, reinicie o processo para descartar caches e gere novamente o índice.
- PDFs sem texto extraível podem exigir OCR; não há etapa de OCR documentada no pipeline atual.
- Chaves ausentes impedem a respectiva etapa. Falhas de autenticação, limite ou modelo devem ser conferidas na mensagem da API.
- Esta entrega não validou autenticação de usuários, isolamento entre sessões ou implantação em produção.
