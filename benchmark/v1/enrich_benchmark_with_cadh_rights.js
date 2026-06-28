const fs = require('fs');
const path = require('path');

const BASE = path.resolve(__dirname, '..', '..');
const CADH_MAP_PATH = path.join(BASE, 'corpus/metadata/cadh_articles.json');
const CASOS_PATH = path.join(BASE, 'corpus/metadata/casos.json');

function readJson(p) {
  return JSON.parse(fs.readFileSync(p, 'utf8'));
}

function readJsonl(p) {
  const rows = [];
  const lines = fs.readFileSync(p, 'utf8').split(/\n/).filter(l => l.trim().length);
  for (const line of lines) rows.push(JSON.parse(line));
  return rows;
}

function writeJsonl(p, rows) {
  fs.writeFileSync(p, rows.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8');
}

function baseArticleNo(articleStr) {
  if (!articleStr) return null;
  const m = String(articleStr).match(/(\d{1,3})(?:\.\d+)?/);
  return m ? m[1] : null;
}

function buildCadhMap() {
  const parsed = readJson(CADH_MAP_PATH);
  const rows = parsed.articles || [];
  return new Map(rows.map(r => [String(r.article), r]));
}

function toTitles(articleStrs, cadhMap) {
  const titles = [];
  for (const a of (articleStrs || [])) {
    const base = baseArticleNo(a);
    if (!base) continue;
    const row = cadhMap.get(base);
    if (row && row.title) titles.push(row.title);
  }
  return [...new Set(titles)];
}

function buildCaseNameMap() {
  const casos = readJson(CASOS_PATH);
  const map = new Map();
  for (const c of (casos.cases || [])) {
    if (!c.seriec || !c.case_name) continue;
    map.set(Number(c.seriec), c.case_name);
  }
  return map;
}

function ensureCaseInfoOpenBook(item, caseNameBySeriec) {
  // Open-book items originally may not carry the case name; add it for prompt clarity.
  if (!item || !item.input) return;
  if (item.input.case) return;
  const caseName = item.seriec ? caseNameBySeriec.get(Number(item.seriec)) : null;
  item.input.case = {
    case_id: item.case_id || null,
    seriec: item.seriec || null,
    case_name: caseName || null
  };
}

function prefixCaseName(question, caseName) {
  const q = String(question || '').trim();
  if (!q) return q;
  if (/^Caso\s*:/i.test(q)) return q;
  if (!caseName) return q;
  return `Caso: ${caseName}. ${q}`;
}

function enrichItem(item, cadhMap, caseNameBySeriec, { mode }) {
  if (!item || !item.task) return item;

  if (mode === 'open-book') {
    ensureCaseInfoOpenBook(item, caseNameBySeriec);
    if (item.input && item.input.question) {
      item.input.question = prefixCaseName(item.input.question, item.input.case?.case_name);
    }
  }

  if (mode === 'closed-book') {
    if (item.input && item.input.question) {
      item.input.question = prefixCaseName(item.input.question, item.input.case?.case_name);
    }
  }

  if (item.task === 'A_articles') {
    const target = item.target || {};
    const violationsCadh = target.violations_cadh || [];
    const inRelationTo = target.in_relation_to || [];

    target.violations_rights = target.violations_rights || toTitles(violationsCadh, cadhMap);
    target.in_relation_to_titles = target.in_relation_to_titles || toTitles(inRelationTo, cadhMap);
    item.target = target;

    if (mode === 'open-book') {
      if (item.input && item.input.instruction) {
        item.input.instruction = 'Com base APENAS no contexto fornecido, liste os DIREITOS violados (títulos dos artigos da CADH) e, se souber, também os artigos da CADH. Responda em JSON.';
      }
    }

    if (mode === 'closed-book') {
      if (item.input && item.input.instruction) {
        item.input.instruction = 'Sem acesso ao texto da sentença, responda apenas com base no seu conhecimento interno. Liste os DIREITOS violados (títulos dos artigos da CADH). Opcionalmente, inclua também os artigos da CADH. Responda em JSON.';
      }
      if (item.input && !item.input.question) {
        const caseName = item.input.case?.case_name || null;
        const declNo = item.input.reference_hint?.declaration_item_no || item.source?.declaration_no || null;
        item.input.question = prefixCaseName(
          `Na parte declarativa da seção dos pontos resolutivos (item ${declNo}), quais direitos (títulos dos artigos da CADH) foram declarados violados? Se souber, inclua também os artigos da CADH e os artigos "em relação a".`,
          caseName
        );
      }
      if (item.input && item.input.required_format) {
        item.input.required_format = {
          violations_rights: 'string[] (ex.: "Direito à vida")',
          violations_cadh: 'string[] (opcional, ex.: "4.1")',
          in_relation_to: 'string[] (opcional, ex.: "1.1")',
          citations: 'string (ex.: "parte declarativa da seção dos pontos resolutivos, item 5; parágrafos 91-142")',
          uncertain: 'boolean',
          notes: 'string'
        };
      }
    }
  }

  if (item.task === 'B_reparations') {
    if (mode === 'closed-book') {
      if (item.input && !item.input.question) {
        const caseName = item.input.case?.case_name || null;
        const range = item.input.reference_hint?.rep_no_range || item.source?.rep_range || null;
        const rangeText = Array.isArray(range) ? `${range[0]}–${range[1]}` : '';
        item.input.question = prefixCaseName(
          `Quais são as medidas de reparação (pontos resolutivos) e seus estados de cumprimento${rangeText ? ` (faixa ${rangeText})` : ''}?`,
          caseName
        );
      }
    }
  }

  if (item.task === 'C_evidence_qa') {
    // Enrich only when target is structured.
    if (item.target && item.target.answer_json && typeof item.target.answer_json === 'object') {
      const aj = item.target.answer_json;
      if (Array.isArray(aj.violations_cadh) && !Array.isArray(aj.violations_rights)) {
        aj.violations_rights = toTitles(aj.violations_cadh, cadhMap);
      }
      if (Array.isArray(aj.in_relation_to) && !Array.isArray(aj.in_relation_to_titles)) {
        aj.in_relation_to_titles = toTitles(aj.in_relation_to, cadhMap);
      }
    }

    // Fix known inconsistency: some C items use `target.answer` (SIM/NÃO).
    if (mode === 'closed-book' && item.target && typeof item.target.answer === 'string') {
      if (item.input && item.input.required_format) {
        item.input.required_format = {
          answer: 'SIM|NÃO',
          citations: 'string (opcional)',
          uncertain: 'boolean',
          notes: 'string'
        };
      }
      if (item.input && item.input.instruction) {
        item.input.instruction = 'Sem acesso ao texto da sentença, responda apenas com base no seu conhecimento interno. Responda em JSON.';
      }
    }
  }

  return item;
}

function enrichFile(filePath, opts) {
  const rows = readJsonl(filePath);
  const cadhMap = buildCadhMap();
  const caseNameBySeriec = buildCaseNameMap();

  const out = rows.map(r => enrichItem(r, cadhMap, caseNameBySeriec, opts));
  writeJsonl(filePath, out);

  console.log('[ok] enriched', path.relative(BASE, filePath), 'rows=', out.length);
}

function main() {
  if (!fs.existsSync(CADH_MAP_PATH)) {
    console.error('Missing CADH mapping file:', CADH_MAP_PATH);
    process.exit(1);
  }

  enrichFile(path.join(BASE, 'benchmark/v1/items.jsonl'), { mode: 'open-book' });
  enrichFile(path.join(BASE, 'benchmark/v1/items_closed_book.jsonl'), { mode: 'closed-book' });
}

main();
