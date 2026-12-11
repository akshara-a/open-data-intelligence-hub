const $ = (id) => document.getElementById(id);
const textArea = $('contractText');
$('nerTau').addEventListener('input', e => $('nerValue').textContent = Number(e.target.value).toFixed(2));
$('clauseTau').addEventListener('input', e => $('clauseValue').textContent = Number(e.target.value).toFixed(2));
$('fileInput').addEventListener('change', e => { $('fileName').textContent = e.target.files[0]?.name || 'No file selected'; });
$('sampleBtn').addEventListener('click', async () => {
  try { const data = await fetch('/api/samples').then(r => r.json()); textArea.value = data.samples.join('\n\n'); $('fileInput').value = ''; $('fileName').textContent = 'No file selected'; }
  catch { showMessage('Could not load the sample text.'); }
});
function escapeHtml(value) { return String(value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch])); }
function renderItems(items, type) {
  if (!items.length) return '<div class="empty-state" style="height:160px"><strong>No predictions above the selected threshold</strong><p>Try lowering the confidence threshold.</p></div>';
  return items.map(item => `<article class="result-card"><div class="result-top"><span class="tag">${escapeHtml(item.label)}</span><span class="confidence">${(item.confidence*100).toFixed(1)}% confidence</span></div><p class="result-text">${escapeHtml(item.text)}</p><div class="offset">Character offsets: ${item.start}–${item.end}</div></article>`).join('');
}
function showMessage(message) { $('message').hidden = false; $('message').innerHTML = `<strong>${escapeHtml(message)}</strong>`; $('results').hidden = true; }
$('analyzeBtn').addEventListener('click', async () => {
  const file = $('fileInput').files[0];
  if (!file && !textArea.value.trim()) { showMessage('Paste contract text or choose a file first.'); return; }
  const button = $('analyzeBtn'); button.disabled = true; button.textContent = 'Analyzing…';
  try {
    let response;
    if (file) { const body = new FormData(); body.append('file', file); body.append('ner_tau', $('nerTau').value); body.append('clause_tau', $('clauseTau').value); response = await fetch('/api/analyze', {method:'POST', body}); }
    else { response = await fetch('/api/analyze', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:textArea.value, ner_tau:Number($('nerTau').value), clause_tau:Number($('clauseTau').value)})}); }
    const data = await response.json(); if (!response.ok) throw new Error(data.error || 'Analysis failed.');
    $('message').hidden = true; $('results').hidden = false;
    $('clauseResults').innerHTML = renderItems(data.clauses, 'clause'); $('entityResults').innerHTML = renderItems(data.entities, 'entity');
    $('clauseCount').textContent = data.clauses.length; $('entityCount').textContent = data.entities.length; $('resultCount').textContent = `${data.clauses.length + data.entities.length} items`;
    document.querySelectorAll('.tab').forEach(tab => tab.addEventListener('click', () => { document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t === tab)); $('clauseResults').hidden = tab.dataset.tab !== 'clauses'; $('entityResults').hidden = tab.dataset.tab !== 'entities'; }));
  } catch (error) { showMessage(error.message); }
  finally { button.disabled = false; button.innerHTML = 'Analyze contract <span>→</span>'; }
});
async function loadStatus() {
  try { const health = await fetch('/api/health').then(r => r.json()); $('apiStatus').textContent = health.models_ready ? 'API online · Models ready' : 'API online · Models need training'; $('apiStatus').classList.add('online'); }
  catch { $('apiStatus').textContent = 'API unavailable'; }
  try { const data = await fetch('/api/metrics').then(r => r.json()); $('metricsContent').innerHTML = data.available ? `<ul><li>Training examples: ${data.metrics.training_examples}</li><li>Clause answer examples: ${data.metrics.clause_answer_examples}</li><li>NER training sentences: ${data.metrics.ner_training_sentences}</li></ul><p>${escapeHtml(data.metrics.notes)}</p>` : escapeHtml(data.message); }
  catch { $('metricsContent').textContent = 'Model information is not available.'; }
}
loadStatus();
