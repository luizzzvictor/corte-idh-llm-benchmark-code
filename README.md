# Corte IDH LLM Benchmark

Código e artefatos mínimos para reproduzir um benchmark jurídico em português sobre casos brasileiros julgados pela Corte Interamericana de Direitos Humanos.

Este repositório contém o dataset do benchmark, runners de avaliação, scoring automático, UI simples de auditoria e ferramentas locais usadas na condição document-first. Os dados brutos, dados processados e outputs completos ficam em pacote separado no Zenodo.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `benchmark/v1/` | Itens do benchmark, gabaritos estruturados e scripts de construção |
| `scripts/eval/` | Runners, scoring, auditoria e tools document-first |
| `scripts/data/` | Utilitários para preparar dados restaurados localmente |
| `tests/` | Testes mínimos do scoring |
| `data/README.md` | Como restaurar os dados completos do pacote Zenodo |

## Instalação

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Preencha `.env` apenas se for executar runners com APIs comerciais.

## Dados

Este repo não versiona o corpus bruto, PDFs, outputs completos ou auditorias completas. Para reproduzir as leituras document-first ou reprocessar resultados completos, baixe o pacote de dados:

`[DOI/URL Zenodo a preencher]`

Depois restaure, no root deste repo:

```txt
corpus/metadata/
corpus/text/
corpus/sections/
outputs/evals/      # opcional, para inspecionar runs arquivados
outputs/audit/      # opcional, para auditorias consolidadas
```

Para habilitar busca FTS local da Leitura 4:

```powershell
python scripts/data/build_fts_index.py
```

## Rodar Avaliação Closed-Book

OpenAI:

```powershell
python scripts/eval/run_openai_closed_book.py --model gpt-5.2 --limit 1
```

Anthropic:

```powershell
python scripts/eval/run_anthropic_closed_book.py --model claude-opus-4-6 --limit 1
```

Gemini:

```powershell
python scripts/eval/run_gemini_closed_book.py --model gemini-3.1-pro-preview --limit 1
```

## Scoring

```powershell
python scripts/eval/score_closed_book.py `
  --benchmark benchmark/v1/items_closed_book.jsonl `
  --predictions outputs/evals/<run_id>/predictions.jsonl `
  --out-dir outputs/evals/<run_id>/scored
```

## Auditoria

Gerar planilha:

```powershell
python scripts/eval/make_audit_sheet.py `
  --benchmark benchmark/v1/items_closed_book.jsonl `
  --out outputs/audit/closed_book_audit_sheet.csv
```

Abrir UI local:

```powershell
streamlit run scripts/eval/streamlit_app.py
```

## Leitura 3: Product-Like

```powershell
python scripts/eval/run_openai_product_like.py `
  --model gpt-5.2 `
  --benchmark benchmark/v1/items_closed_book.jsonl `
  --limit 1
```

Essa condição usa web search e não deve acessar o corpus local.

## Leitura 4: Document-First

Restaure `corpus/metadata`, `corpus/text` e `corpus/sections` a partir do pacote de dados. Opcionalmente gere `data/corpus.db` com `scripts/data/build_fts_index.py`.

```powershell
python scripts/eval/run_openai_document_first.py `
  --model gpt-5.2 `
  --benchmark benchmark/v1/items_closed_book.jsonl `
  --limit 1
```

## Testes

```powershell
python -m py_compile scripts/eval/*.py scripts/data/*.py benchmark/v1/*.py
pytest
```

## Licença

O código é distribuído sob licença MIT. Os dados e documentos de terceiros devem ser tratados conforme indicado no pacote Zenodo.
