# Dados Externos

Este diretório não versiona o corpus completo nem os outputs completos do estudo.

Baixe o pacote de dados arquivado no Zenodo:

`[DOI/URL Zenodo a preencher]`

Restaure no root deste repositório, quando necessário:

```txt
corpus/metadata/
corpus/text/
corpus/sections/
outputs/evals/
outputs/audit/
```

Para a Leitura 4 document-first, os arquivos mínimos são:

```txt
corpus/metadata/casos.json
corpus/metadata/reparacoes.jsonl
corpus/metadata/cadh_articles.json
corpus/metadata/section_spans.json
corpus/text/seriec_*/paragraphs.jsonl
corpus/sections/seriec_*/paragraphs_full.jsonl
```

Depois gere o índice FTS opcional:

```powershell
python scripts/data/build_fts_index.py
```

Isso criará `data/corpus.db`, ignorado pelo Git.

