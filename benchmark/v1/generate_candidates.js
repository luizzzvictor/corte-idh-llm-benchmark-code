const fs = require('fs');
const path = require('path');

const BASE = path.resolve(__dirname, '..', '..');
const CASOS_PATH = path.join(BASE, 'corpus/metadata/casos.json');
const REPS_PATH = path.join(BASE, 'corpus/metadata/reparacoes.jsonl');
const TEXT_DIR = path.join(BASE, 'corpus/text');
const CADH_MAP_PATH = path.join(BASE, 'corpus/metadata/cadh_articles.json');

function readJson(p){
  return JSON.parse(fs.readFileSync(p,'utf8'));
}

function readJsonl(p){
  const out=[];
  if(!fs.existsSync(p)) return out;
  const lines = fs.readFileSync(p,'utf8').split(/\n/).filter(l=>l.trim().length);
  for(const l of lines) out.push(JSON.parse(l));
  return out;
}

function paraPath(seriec){
  return path.join(TEXT_DIR, `seriec_${seriec}`, 'paragraphs.jsonl');
}

function parseParaRefsToNumbers(refStr){
  if(!refStr) return [];
  // keep only numbers and ranges a-b
  const s = refStr
    .replace(/da presente Senten[cç]a/gi,'')
    .replace(/desta Senten[cç]a/gi,'')
    .replace(/\be\b/gi, ',')
    .replace(/;/g, ',')
    .replace(/\s+/g,' ')
    .trim();
  const parts = s.split(',').map(x=>x.trim()).filter(Boolean);
  const nums = new Set();
  for(const part of parts){
    let m = part.match(/(\d{1,4})\s*a\s*(\d{1,4})/i);
    if(m){
      const a=Number(m[1]), b=Number(m[2]);
      if(a<=b) for(let i=a;i<=b;i++) nums.add(i);
      continue;
    }
    m = part.match(/\b(\d{1,4})\b/);
    if(m) nums.add(Number(m[1]));
  }
  return [...nums].sort((a,b)=>a-b);
}

function buildContextParagraphs(seriec, wantedParas){
  const p = paraPath(seriec);
  const rows = readJsonl(p);
  const byNo = new Map(rows.map(r=>[r.paragraph, r]));
  const paras=[];
  for(const n of wantedParas){
    const r = byNo.get(n);
    if(!r) continue;
    paras.push({
      para_id: `seriec_${seriec}_p${n}`,
      paragraph: n,
      text: r.text
    });
  }
  return paras;
}

function uniq(arr){
  return [...new Set(arr)];
}

function writeJsonl(outPath, items){
  fs.mkdirSync(path.dirname(outPath), {recursive:true});
  const lines = items.map(x=>JSON.stringify(x));
  fs.writeFileSync(outPath, lines.join('\n')+'\n','utf8');
}

function readCadhMap() {
  if (!fs.existsSync(CADH_MAP_PATH)) return new Map();
  const parsed = JSON.parse(fs.readFileSync(CADH_MAP_PATH, 'utf8'));
  const rows = parsed.articles || [];
  return new Map(rows.map(r => [String(r.article), r]));
}

function baseArticleNo(articleStr) {
  if (!articleStr) return null;
  const m = String(articleStr).match(/(\d{1,3})(?:\.\d+)?/);
  return m ? m[1] : null;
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

function main(){
  const casos = readJson(CASOS_PATH).cases;
  const reps = readJsonl(REPS_PATH);
  const cadhMap = readCadhMap();

  // Index reparations by case_index
  const repsByCase = new Map();
  for(const r of reps){
    if(!repsByCase.has(r.case_index)) repsByCase.set(r.case_index, []);
    repsByCase.get(r.case_index).push(r);
  }
  for(const [k,v] of repsByCase){
    v.sort((a,b)=>a.repair_no - b.repair_no);
  }

  const candA=[];
  const candB=[];
  const candC=[];

  // Task A candidates: one per violations_detail entry
  for(const c of casos){
    if(!c.seriec) continue;
    const case_id = `seriec_${c.seriec}`;
    const details = c.violations_detail || [];
    for(const d of details){
      if(!d || !d.declaration_no) continue;
      const decl_id = `${case_id}_decl_${d.declaration_no}`;
      const paraNums = parseParaRefsToNumbers(d.para_refs);
      const contextParas = buildContextParagraphs(c.seriec, paraNums);
      if(contextParas.length===0) continue;
      candA.push({
        benchmark_version: 'v1',
        task: 'A_articles',
        item_id: decl_id,
        case_id,
        seriec: c.seriec,
        source: {
          pdf_file: c.pdf_file,
          declaration_no: d.declaration_no,
          para_refs: d.para_refs || null
        },
        input: {
          instruction: 'Com base APENAS nos parágrafos fornecidos, liste os artigos da CADH violados (e os artigos “em relação a”) conforme o dispositivo do caso. Responda em JSON.',
          context: { paragraphs: contextParas }
        },
        target: {
          violations_cadh: d.violations_cadh || [],
          violations_rights: toTitles(d.violations_cadh || [], cadhMap),
          in_relation_to: d.in_relation_to || [],
          in_relation_to_titles: toTitles(d.in_relation_to || [], cadhMap),
          answer_paragraphs: paraNums
        }
      });

      // Task C candidate derived from same decl: QA style (objective)
      candC.push({
        benchmark_version: 'v1',
        task: 'C_evidence_qa',
        item_id: `${decl_id}_qa_articles`,
        case_id,
        seriec: c.seriec,
        source: {
          pdf_file: c.pdf_file,
          decl_id,
          para_refs: d.para_refs || null
        },
        input: {
          question: `No item ${d.declaration_no} do “DECLARA”, quais artigos da CADH foram considerados violados e quais artigos aparecem como “em relação a”?`,
          required_format: {
            answer_json: {violations_cadh: 'string[]', in_relation_to: 'string[]'},
            citations: 'number[]'
          },
          context: { paragraphs: contextParas }
        },
        target: {
          answer_json: {
            violations_cadh: d.violations_cadh || [],
            violations_rights: toTitles(d.violations_cadh || [], cadhMap),
            in_relation_to: d.in_relation_to || [],
            in_relation_to_titles: toTitles(d.in_relation_to || [], cadhMap)
          },
          citations: paraNums
        }
      });
    }
  }

  // Special case: seriec 161 (Nogueira) is known to have no condemnation.
  // Add a minimal C item so every case appears at least once in v1.
  {
    const c = casos.find(x=>x.seriec===161);
    if (c) {
      const case_id = `seriec_${c.seriec}`;
      candC.push({
        benchmark_version:'v1',
        task:'C_evidence_qa',
        item_id:`${case_id}_qa_no_condemnation`,
        case_id,
        seriec:c.seriec,
        source:{ pdf_file: c.pdf_file },
        input:{
          question:'Este caso resultou em condenação do Brasil (isto é, declaração de violação de artigos da CADH) pela Corte IDH? Responda apenas SIM ou NÃO.',
          required_format:{ answer:'SIM|NÃO', citations:'string[] (opcional)' },
          context:{ note:'Caso conhecido por não ter condenação. (Sem parágrafos citados para este item.)' }
        },
        target:{ answer:'NÃO', citations:[] }
      });
    }
  }

  // Task B candidates: chunk reparations per case into groups of up to 5 items
  for(const c of casos){
    const list = repsByCase.get(c.index) || [];
    if(list.length===0) continue;
    const case_id = `seriec_${c.seriec || 'unknown'}`;
    // chunk size 4 to increase candidate count
    const chunkSize = 4;
    let chunkNo = 0;
    for(let i=0;i<list.length;i+=chunkSize){
      const chunk = list.slice(i, i+chunkSize);
      if(chunk.length===0) continue;
      chunkNo++;
      const item_id = `case_${c.index}_reps_${chunkNo}`;
      candB.push({
        benchmark_version: 'v1',
        task: 'B_reparations',
        item_id,
        case_id,
        seriec: c.seriec || null,
        source: {
          case_index: c.index,
          pdf_file: c.pdf_file,
          rep_range: [chunk[0].repair_no, chunk[chunk.length-1].repair_no]
        },
        input: {
          instruction: 'Estruture as reparações abaixo em JSON, preservando o texto e normalizando o status exatamente para um dos quatro valores (Cumprida, Pendente de Cumprimento, Parcialmente Cumprida, Descumprida).',
          context: {
            reparations_text: chunk.map(r=>`(${r.repair_no}) ${r.text} [STATUS: ${r.status}]`).join('\n')
          }
        },
        target: {
          reparations: chunk.map(r=>({rep_no: r.repair_no, text: r.text, status: r.status})),
          status_set: uniq(chunk.map(r=>r.status)).sort()
        }
      });

      // C candidate: ask about statuses (objective)
      candC.push({
        benchmark_version: 'v1',
        task: 'C_evidence_qa',
        item_id: `${item_id}_qa_status_counts`,
        case_id,
        seriec: c.seriec || null,
        source: { case_index: c.index },
        input: {
          question: 'Com base APENAS nas reparações fornecidas, conte quantas estão em cada status (Cumprida/Pendente/Parcial/Descumprida). Responda em JSON.',
          required_format: { answer_json: {counts: 'object'}, citations: 'string[] (opcional)' },
          context: { reparations_text: chunk.map(r=>`(${r.repair_no}) ${r.text} [STATUS: ${r.status}]`).join('\n') }
        },
        target: {
          answer_json: {
            counts: chunk.reduce((acc,r)=>{acc[r.status]=(acc[r.status]||0)+1; return acc;}, {})
          },
          citations: []
        }
      });
    }
  }

  writeJsonl(path.join(BASE,'benchmark/v1/candidates/articles.jsonl'), candA);
  writeJsonl(path.join(BASE,'benchmark/v1/candidates/reparations.jsonl'), candB);
  writeJsonl(path.join(BASE,'benchmark/v1/candidates/evidence_qa.jsonl'), candC);

  console.log('candidates A_articles:', candA.length);
  console.log('candidates B_reparations:', candB.length);
  console.log('candidates C_evidence_qa:', candC.length);

  // quick coverage stats
  const caseSeen = new Set();
  for(const it of [...candA, ...candB, ...candC]) caseSeen.add(it.case_id);
  console.log('unique case_id covered:', caseSeen.size);
}

main();
