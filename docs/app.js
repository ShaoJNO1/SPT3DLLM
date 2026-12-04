(() => {
  'use strict';
  const results = window.SPT_RESULTS;
  const specs = {
    scanqa: {name:'ScanQA', key:'qa', columns:['BLEU-4','CIDEr','METEOR','ROUGE-L'], protocol:'Validation split · Higher is better for all metrics', caption:'Question answering results reported in Table 1.', note:'BLEU-4, CIDEr, METEOR, and ROUGE-L evaluate generated answers against reference answers.'},
    sqa3d: {name:'SQA3D', key:'sqa', columns:['EM@1 (%)'], protocol:'Test split · Normalized exact-match accuracy', caption:'Situated question answering results reported in Table 1.', note:'EM@1 measures normalized exact-match accuracy. A dash indicates a result not reported in the paper.'},
    scanrefer: {name:'ScanRefer', key:'scanrefer', columns:['BLEU-4@0.5','CIDEr@0.5','ROUGE-L@0.5','METEOR@0.5'], protocol:'Validation split · Predicted proposals · IoU = 0.5', caption:'Dense-captioning results reported in Table 2.', note:'Predicted proposals are matched to reference objects at a 3D bounding-box IoU threshold of 0.5. Reference objects without a valid match remain in evaluation with empty captions.'},
    nr3d: {name:'Nr3D', key:'nr3d', columns:['BLEU-4@0.5','CIDEr@0.5','ROUGE-L@0.5','METEOR@0.5'], protocol:'Validation split · Predicted proposals · IoU = 0.5', caption:'Dense-captioning results reported in Table 2.', note:'The same IoU threshold is used for dense-captioning evaluation. A dash indicates a result not reported in the paper.'}
  };
  function cell(tag, text) {
    const element = document.createElement(tag);
    element.textContent = text;
    return element;
  }
  function showBenchmark(key, announce = true) {
    const spec = specs[key];
    if (!spec || !results) return;
    const rows = key === 'scanqa' || key === 'sqa3d' ? results.qaRows : results.captionRows;
    const values = rows.map(row => key === 'sqa3d' ? [row.sqa] : row[spec.key]);
    const maxima = spec.columns.map((_, i) => Math.max(...values.map(v => v[i] === null ? -Infinity : v[i])));
    const headRow = document.createElement('tr');
    for (const title of ['Method','Language model',...spec.columns]) {
      const th = cell('th', title); th.scope = 'col'; headRow.append(th);
    }
    const body = document.createDocumentFragment();
    rows.forEach((row, index) => {
      const tr = document.createElement('tr');
      if (row.method === 'SPT3D-LLM') tr.classList.add('ours');
      if (values[index].every((v,i) => v !== null && v === maxima[i])) tr.classList.add('best');
      const name = cell('th', row.method); name.scope = 'row';
      if (row.stage) name.append(cell('small', row.stage));
      tr.append(name, cell('td', row.backbone));
      values[index].forEach((value, i) => {
        const td = document.createElement('td');
        if (value === null) { td.textContent = '—'; td.setAttribute('aria-label','Not reported'); }
        else if (value === maxima[i]) td.append(cell('strong', value.toFixed(2)));
        else td.textContent = value.toFixed(2);
        tr.append(td);
      });
      body.append(tr);
    });
    document.querySelector('#results-table thead').replaceChildren(headRow);
    document.querySelector('#results-table tbody').replaceChildren(body);
    document.getElementById('benchmark-name').textContent = spec.name;
    document.getElementById('benchmark-protocol').textContent = spec.protocol;
    document.getElementById('results-caption').textContent = spec.caption;
    document.getElementById('metric-note').textContent = spec.note;
    document.querySelectorAll('[data-benchmark]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.benchmark === key)));
    if (announce) document.getElementById('results-status').textContent = `${spec.name} results displayed. ${rows.length} model configurations.`;
  }
  document.querySelectorAll('[data-benchmark]').forEach(button => {
    button.addEventListener('click', () => showBenchmark(button.dataset.benchmark));
  });
  document.querySelectorAll('[data-example]').forEach(button => {
    button.addEventListener('click', () => {
      const selected = button.dataset.example;
      document.querySelectorAll('[data-example]').forEach(item => item.setAttribute('aria-pressed', String(item.dataset.example === selected)));
      for (const key of ['qa','caption']) document.getElementById(`example-${key}`).hidden = selected !== key;
    });
  });
  showBenchmark('scanqa', false);
})();
