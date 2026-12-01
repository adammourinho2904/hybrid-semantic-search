'use strict';
const $ = id => document.getElementById(id);
const modelNames = {qwen3: 'Qwen3', specter2: 'SPECTER2'};
const modeInfo = {
  research: {label: 'Research query', placeholder: 'Describe a research topic or ask a question', hint: 'Search titles and abstracts by meaning and keywords.'},
  lookup: {label: 'Paper title or author name', placeholder: 'Enter a paper title or an author’s name…', hint: 'Enter a complete title or an author name.'},
};
const methodInfo = {
  assisted: {title: 'AI-assisted hybrid results', short: 'AI-assisted', description: 'Original keywords combined with semantic results for the reformulated question.'},
  hybrid: {title: 'Hybrid results', short: 'Hybrid', description: 'Combines keyword matches with semantic similarity.'},
  dense: {title: 'Semantic results', short: 'Semantic', description: 'Papers with a related meaning, using the selected model.'},
  bm25: {title: 'Keyword results', short: 'Keyword', description: 'Papers ranked by the terms in your research question.'},
};
let mode = 'research', method = 'hybrid', compare = false, busy = false, current = null;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function status(text = '', error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}
function duration(ms) { return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`; }
function setMode(next, focus = false) {
  if (busy) return;
  mode = next; current = null;
  document.querySelectorAll('[data-mode]').forEach(button => {
    const active = button.dataset.mode === mode;
    button.setAttribute('aria-selected', String(active)); button.tabIndex = active ? 0 : -1;
  });
  $('query-panel').setAttribute('aria-labelledby', `mode-${mode}`);
  $('query-label').textContent = modeInfo[mode].label;
  $('query').placeholder = modeInfo[mode].placeholder;
  $('mode-hint').textContent = modeInfo[mode].hint;
  $('model-control').hidden = mode !== 'research';
  $('research-refinements').hidden = mode !== 'research';
  $('rewrite-note').hidden = true; $('assisted-tab').hidden = true;
  if (method === 'assisted') method = 'hybrid';
  $('matches').hidden = true; $('result-area').hidden = true;
  document.body.classList.remove('has-results'); status();
  if (focus) $('query').focus();
}
function setBusy(value) {
  busy = value;
  $('search-button').disabled = value; $('search-button').classList.toggle('loading', value);
  $('button-label').textContent = value ? 'Searching' : 'Search papers';
  document.querySelectorAll('[data-mode], #model, #top-k, .refine-options input, .refine-options select, [data-example]').forEach(node => node.disabled = value);
  $('result-area').setAttribute('aria-busy', String(value));
  if (!value) { $('ai-reformulate').disabled = $('ai-reformulate').dataset.available !== 'true'; $('recency-boost').disabled = $('sort-order').value !== 'relevance'; }
}
async function api(path, payload) {
  const response = await fetch(path, payload ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)} : {});
  let data;
  try { data = await response.json(); } catch (_) { throw new Error('The library returned an unreadable response. Please try again.'); }
  if (!response.ok) {
    if (response.status === 409) throw new Error('Another search is running. Please try again in a moment.');
    if (response.status === 503) throw new Error(typeof data.detail === 'string' ? data.detail : 'The library is preparing. Please try again shortly.');
    throw new Error(typeof data.detail === 'string' ? data.detail : 'This search could not finish. Please try again.');
  }
  return data;
}
function paperCard(hit, data) {
  const paper = data.papers[hit.doc_id] || {};
  const card = el('article', undefined, 'paper-card');
  const top = el('div', undefined, 'paper-topline');
  const year = (paper.submitted_date || paper.update_date || '').match(/\b(?:19|20)\d{2}\b/)?.[0];
  top.append(el('span', `arXiv:${hit.doc_id}`));
  if (year) top.append(el('span', `· ${year}`));
  if (paper.categories?.length) top.append(el('span', paper.categories[0], 'category'));
  const title = el('h3', undefined, 'paper-title');
  const link = el('a', paper.title || hit.doc_id);
  link.href = `https://arxiv.org/abs/${hit.doc_id.split('/').map(encodeURIComponent).join('/')}`; link.target = '_blank'; link.rel = 'noopener noreferrer';
  title.append(link); card.append(top, title);
  if (hit.matched_authors?.length) {
    const names = el('div');
    for (const name of hit.matched_authors) names.append(el('span', name, 'matched-name'));
    card.append(names);
  }
  if (paper.authors) card.append(el('p', paper.authors, 'authors'));
  const details = el('details'); details.append(el('summary', 'Read abstract'), el('p', paper.abstract || 'No abstract is available for this paper.'));
  card.append(details); return card;
}
function renderMatches(data) {
  $('matches').replaceChildren();
  const groups = [
    ['Exact title match', data.title_matches || []],
    ['Papers by matching authors', (data.author_matches || []).slice(0, 3)],
  ];
  for (const [label, hits] of groups) {
    if (!hits.length) continue;
    const group = el('div', undefined, 'match-group');
    const heading = el('h2'); heading.append(el('span', '✓'), document.createTextNode(label)); group.append(heading);
    for (const hit of hits) group.append(paperCard(hit, data));
    if (label.includes('authors')) {
      const button = el('button', 'See author results', 'compare-button');
      button.type = 'button'; button.onclick = () => { setMode('lookup'); $('search-form').requestSubmit(); }; group.append(button);
    }
    $('matches').append(group);
  }
  $('matches').hidden = !$('matches').childElementCount;
  if (!$('matches').hidden) document.body.classList.add('has-results');
}
function emptyResults() {
  const empty = el('div', undefined, 'empty-results');
  empty.append(el('h3', 'No papers found'));
  empty.append(el('p', mode === 'lookup' ? 'No matching title or author was found. Try the complete paper title, an author’s full name, or a surname.' : 'Try adjusting your search terms or removing a filter.'));
  if (mode === 'lookup') {
    const button = el('button', 'Search related research'); button.type = 'button';
    button.onclick = () => { setMode('research'); $('search-form').requestSubmit(); }; empty.append(button);
  }
  return empty;
}
function renderResearch() {
  if (!current) return;
  if (!current.rankings[method]) method = 'hybrid';
  const info = methodInfo[method], k = current.config.top_k;
  $('assisted-tab').hidden = !current.rankings.assisted;
  $('results-toolbar').hidden = false; $('result-area').hidden = false;
  $('result-title').textContent = compare ? 'Compare retrieval methods' : info.title;
  $('result-description').textContent = compare ? 'The same question and corpus, ranked three different ways.' : `${info.description} ${modelNames[current.config.dense_model]} powers semantic search.`;
  const hits = current.rankings[method].slice(0, k);
  const ms = current.timings[method === 'assisted' ? 'assisted_pipeline_ms' : method === 'bm25' ? 'bm25_ms' : method === 'dense' ? 'dense_total_ms' : 'hybrid_pipeline_ms'];
  if (current.config.sort !== 'relevance') $('result-description').textContent += ' Ordered by original submission date within retrieved candidates.';
  else if (current.config.recency_boost) $('result-description').textContent += ' Hybrid includes a gentle recency boost.';
  $('result-count').textContent = compare ? `Up to ${k} per method` : `${hits.length} papers · ${duration(ms)}`;
  document.querySelectorAll('[data-method]').forEach(button => button.setAttribute('aria-pressed', String(!compare && button.dataset.method === method)));
  $('compare-button').setAttribute('aria-pressed', String(compare));
  $('results').replaceChildren(); $('results').className = compare ? 'comparison-grid' : 'paper-list';
  if (compare) {
    for (const key of ['bm25', 'dense', 'hybrid']) {
      const column = el('div', undefined, 'method-column');
      column.append(el('h3', `${methodInfo[key].short}${key === 'dense' ? ' · ' + modelNames[current.config.dense_model] : ''}`));
      current.rankings[key].slice(0, k).forEach(hit => column.append(paperCard(hit, current)));
      if (!current.rankings[key].length) column.append(el('p', 'No matching papers.', 'authors'));
      $('results').append(column);
    }
  } else {
    hits.forEach(hit => $('results').append(paperCard(hit, current)));
    if (!hits.length) $('results').append(emptyResults());
  }
  document.body.classList.add('has-results');
}
function renderLookup(data) {
  $('matches').hidden = true; $('results-toolbar').hidden = true; $('result-area').hidden = false;
  const unique = new Map();
  for (const hit of [...data.title_matches, ...data.author_matches]) unique.set(hit.doc_id, {...(unique.get(hit.doc_id) || {}), ...hit});
  const hits = (data.ordered_ids || [...unique.keys()]).map(id => unique.get(id)).filter(Boolean);
  const hasTitles = data.title_matches.length > 0, hasAuthors = data.author_matches.length > 0;
  $('result-title').textContent = hasTitles && hasAuthors ? 'Title & author matches' : hasTitles ? 'Title matches' : hasAuthors ? 'Author matches' : 'Title or author results';
  $('result-description').textContent = hasTitles && hasAuthors ? 'Exact titles first, followed by papers with matching author names.' : hasAuthors ? 'Papers by matching authors, ordered by newest submission year. Names may refer to more than one researcher.' : 'Searches complete titles and author names, allowing differences in case and punctuation.';
  if (data.sort && data.sort !== 'relevance') $('result-description').textContent = `Matching titles and author names, ordered by ${data.sort === 'newest' ? 'newest' : 'oldest'} original submission date.`;
  $('result-count').textContent = `${hits.length} ${hits.length === 1 ? 'paper' : 'papers'} · ${duration(data.latency_ms)}`;
  $('results').className = 'paper-list'; $('results').replaceChildren();
  hits.forEach(hit => $('results').append(paperCard(hit, data)));
  if (!hits.length) $('results').append(emptyResults());
  document.body.classList.add('has-results');
}
$('search-form').addEventListener('submit', async event => {
  event.preventDefault(); if (busy) return;
  const query = $('query').value.trim(); if (!query) { $('query').focus(); return; }
  const limit = Number($('top-k').value), selectedModel = $('model').value;
  const options = {year_min: $('year-min').value ? Number($('year-min').value) : null, year_max: $('year-max').value ? Number($('year-max').value) : null, categories: $('category-filter').value ? [$('category-filter').value] : [], sort: $('sort-order').value, recency_boost: $('recency-boost').checked && $('sort-order').value === 'relevance'};
  if (options.year_min !== null && options.year_max !== null && options.year_min > options.year_max) {
    status('The start year must be earlier than or equal to the end year.', true);
    $('year-min').focus();
    return;
  }
  const params = new URLSearchParams({mode: 'auto', limit, query, sort: options.sort, categories: options.categories.join(',')});
  if (options.year_min !== null) params.set('year_min', options.year_min);
  if (options.year_max !== null) params.set('year_max', options.year_max);
  const useAI = mode === 'research' && $('ai-reformulate').checked;
  $('rewrite-note').hidden = true;
  setBusy(true); status(mode === 'research' ? 'Exploring the library…' : 'Looking through the library…');
  $('result-area').hidden = true; $('matches').hidden = true;
  try {
    if (mode === 'research') {
      try { renderMatches(await api(`/api/lookup?${params}`)); } catch (_) { /* Research search supplies the final readiness/error state. */ }
      current = await api('/api/search', {query, dense_model: selectedModel, corpus: 'all', top_k: limit, title_lookup: true, author_lookup: true, ...options});
      renderMatches(current); renderResearch();
      if (useAI) {
        status('Original results are ready. Trying a reformulated question…');
        try {
          const enhanced = await api('/api/reformulate-search', {run_id: current.id});
          if (enhanced.status === 'rewritten') {
            current = enhanced.run; renderResearch();
            const note = $('rewrite-note'); note.replaceChildren(el('strong', 'AI-reformulated question'), el('p', current.reformulation.reformulated_query), el('p', 'Original results are unchanged. Select AI-assisted hybrid to compare.'));
            const edit = el('button', 'Edit this question', 'compare-button'); edit.type = 'button'; edit.onclick = () => { $('query').value = current.reformulation.reformulated_query; $('query').focus(); }; note.append(edit); note.hidden = false;
          } else { $('rewrite-note').textContent = enhanced.status === 'unchanged' ? 'Your question was already clear. Showing original results.' : enhanced.reason === 'exact_title_match' ? 'Exact title found. Showing original results.' : `AI reformulation unavailable (${enhanced.reason || 'provider unavailable'}). Showing original results.`; $('rewrite-note').hidden = false; }
        } catch (_) { $('rewrite-note').textContent = 'AI reformulation unavailable. Your original results are ready.'; $('rewrite-note').hidden = false; }
      }
    } else {
      renderLookup(await api(`/api/lookup?${params}`));
    }
    status();
  } catch (error) {
    status(error instanceof TypeError ? 'Cannot connect to the local library. Start the search server and try again.' : error.message, true);
  } finally { setBusy(false); }
});
document.querySelectorAll('[data-mode]').forEach(button => {
  button.onclick = () => setMode(button.dataset.mode, true);
  button.onkeydown = event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key) || busy) return;
    event.preventDefault(); const modes = ['research', 'lookup'];
    const index = event.key === 'Home' ? 0 : event.key === 'End' ? modes.length - 1 : (modes.indexOf(mode) + (event.key === 'ArrowRight' ? 1 : modes.length - 1)) % modes.length;
    setMode(modes[index]); $(`mode-${modes[index]}`).focus();
  };
});
document.querySelectorAll('[data-method]').forEach(button => button.onclick = () => { method = button.dataset.method; compare = false; renderResearch(); });
$('compare-button').onclick = () => { compare = !compare; renderResearch(); };
const examples = {research: 'making large language models cheaper to fine-tune', title: 'Attention Is All You Need', author: 'Ashish Vaswani'};
document.querySelectorAll('[data-example]').forEach(button => button.onclick = () => { const next = button.dataset.example; setMode(next === 'research' ? 'research' : 'lookup'); $('query').value = examples[next]; $('search-form').requestSubmit(); });
async function connection() {
  try {
    const data = await api('/api/status');
    const available = !!data.reformulation?.configured;
    $('ai-reformulate').dataset.available = String(available);
    if (!busy) $('ai-reformulate').disabled = !available;
    $('ai-hint').textContent = available ? 'Optional: sends your question to Google Gemini. Free-tier inputs may be used to improve Google products. Original results stay available.' : 'Gemini is not configured. Original search works locally.';
    $('connection').classList.toggle('ready', data.ready);
    $('connection-label').textContent = data.ready ? 'Search ready' : 'Preparing search';
  } catch (_) {
    $('connection').classList.remove('ready'); $('connection-label').textContent = 'Search offline';
  }
}
connection(); setInterval(connection, 15000);

$('sort-order').onchange = () => { const disabled = $('sort-order').value !== 'relevance'; $('recency-boost').disabled = disabled; if (disabled) $('recency-boost').checked = false; };
api('/api/filter-options').then(data => { for (const category of data.categories) { const option = el('option', `${category.id} · ${category.documents.toLocaleString()} papers`); option.value = category.id; $('category-filter').append(option); } }).catch(() => {});
