/* The browser manages uploads and displays forecasts. The server runs inference. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = {files: Array(7).fill(null), previews: Array(7).fill(null), selected: 6,
    result: null, busy: false, job: null, horizon: 1, maxBytes: 10 * 1024 * 1024, timer: null};
  const savedJob = {
    get() {try {return localStorage.getItem('weight-forecast-last-job');} catch {return null;}},
    set(id) {try {localStorage.setItem('weight-forecast-last-job', id);} catch {}},
    clear() {try {localStorage.removeItem('weight-forecast-last-job');} catch {}}
  };
  const localDate = value => `${value.getFullYear()}-${String(value.getMonth()+1).padStart(2,'0')}-${String(value.getDate()).padStart(2,'0')}`;
  const addDays = (iso, amount) => {const value = new Date(`${iso}T12:00:00Z`); value.setUTCDate(value.getUTCDate()+amount); return value.toISOString().slice(0,10);};
  const shortDate = iso => iso ? iso.slice(5).replace('-', '.') : '—';
  const number = value => Number.isFinite(value) ? value.toFixed(2) : '—';
  const make = (tag, className, text) => {const element = document.createElement(tag); if(className) element.className = className; if(text !== undefined) element.textContent = text; return element;};
  $('window-end').value = localDate(new Date());

  function error(message) {
    $('error-message').textContent = message;
    $('error-message').hidden = !message;
    if(message) $('live-announcer').textContent = message;
  }
  function invalidate() {
    if(state.busy) return;
    state.result = null; state.job = null; savedJob.clear();
    $('job-progress').hidden = true;
    renderVisual(); renderForecast(); setStage('idle');
  }
  function dates() {
    try {return Array.from({length:7}, (_,i) => addDays($('window-end').value, i-6));}
    catch {return Array(7).fill('');}
  }
  function countUploads() {
    return state.files.filter(Boolean).length || (state.result ? state.result.uploaded_days : 0);
  }
  function setFile(index, file) {
    if(state.busy) return;
    const extension = (file.name.split('.').pop() || '').toLowerCase();
    if(!['png','jpg','jpeg','webp'].includes(extension)) return error('Choose a JPG, PNG or WebP image.');
    if(file.size > state.maxBytes) return error('Choose an image smaller than 10 MB or compress this one.');
    if(!file.size) return error('The file is empty. Choose another image.');
    invalidate();
    if(state.previews[index]) URL.revokeObjectURL(state.previews[index]);
    state.files[index] = file; state.previews[index] = URL.createObjectURL(file); state.selected = index;
    error(''); renderUploads(); renderVisual();
  }
  function removeFile(index) {
    if(state.busy) return;
    invalidate();
    if(state.previews[index]) URL.revokeObjectURL(state.previews[index]);
    state.files[index] = null; state.previews[index] = null;
    error(''); renderUploads(); renderVisual();
  }
  function renderUploads() {
    const range = dates();
    $('window-range').textContent = range[0] ? `${range[0]} — ${range[6]}` : 'Select an end date';
    $('coverage-badge').textContent = `${countUploads()} / 7 uploaded`;
    const grid = $('upload-grid'); grid.replaceChildren();
    range.forEach((day, index) => {
      const row = state.result?.days?.[index];
      const source = state.previews[index] || row?.original_url;
      const card = make('div', `day-card${state.selected === index ? ' selected' : ''}`);
      const heading = make('div', 'day-heading');
      heading.append(make('strong', '', shortDate(day)), make('small', '', index === 6 ? 'D0' : `D−${6-index}`));
      const zone = make('div', `drop-zone${source ? ' filled' : ''}`);
      zone.tabIndex = 0; zone.setAttribute('role', 'button'); zone.setAttribute('aria-label', `${source ? 'View image' : 'Upload image'} for ${day}`);
      const input = make('input', 'day-input'); input.type = 'file'; input.accept = '.jpg,.jpeg,.png,.webp'; input.disabled = state.busy;
      input.addEventListener('change', () => {if(input.files[0]) setFile(index, input.files[0]);});
      if(source) {
        const image = make('img'); image.src = source; image.alt = `Image for ${day}`;
        const remove = make('button', 'remove-file', '×'); remove.type = 'button'; remove.disabled = state.busy; remove.setAttribute('aria-label', `Remove image for ${day}`);
        remove.addEventListener('click', event => {event.stopPropagation(); removeFile(index);});
        const replace = make('button', 'day-select', 'Replace'); replace.type = 'button'; replace.disabled = state.busy;
        replace.addEventListener('click', event => {event.stopPropagation(); input.click();});
        zone.append(image, remove, replace);
      } else {
        const copy = make('span', 'drop-copy', 'Click or drop'); copy.append(document.createElement('br'), make('small', '', 'Optional'));
        zone.append(make('span', 'plus', '+'), copy);
      }
      zone.append(input);
      const activate = () => {if(source) {state.selected = index; renderUploads(); renderVisual();} else if(!state.busy) input.click();};
      zone.addEventListener('click', event => {if(event.target !== input) activate();});
      zone.addEventListener('keydown', event => {if(event.target === zone && (event.key === 'Enter' || event.key === ' ')) {event.preventDefault(); activate();}});
      zone.addEventListener('dragover', event => {event.preventDefault(); if(!state.busy) zone.classList.add('dragging');});
      zone.addEventListener('dragleave', () => zone.classList.remove('dragging'));
      zone.addEventListener('drop', event => {event.preventDefault(); zone.classList.remove('dragging'); if(state.busy) return;
        if(event.dataTransfer.files.length !== 1) return error('Drop one image at a time on the corresponding date.');
        setFile(index, event.dataTransfer.files[0]);});
      let label = 'No image';
      if(Number.isFinite(row?.weight_kg)) label = `${number(row.weight_kg)} kg`;
      else if(source) label = state.busy ? 'Processing…' : 'Ready';
      if(row?.note) label = 'No contour';
      card.append(heading, zone, make('div', `day-status${source ? ' available' : ''}`, label)); grid.append(card);
    });
  }
  function showImage(container, url, alt, emptyText) {
    const holder = $(container);
    if(url) {const image = make('img'); image.src = url; image.alt = alt; holder.replaceChildren(image);}
    else {
      const placeholder = make('div', 'view-placeholder'); placeholder.append(make('span', '', container === 'original-view' ? '▧' : '◎'), make('p', '', emptyText)); holder.replaceChildren(placeholder);
    }
  }
  function renderVisual() {
    const row = state.result?.days?.[state.selected];
    const day = dates()[state.selected];
    const original = state.previews[state.selected] || row?.original_url;
    $('visual-date').textContent = original ? `${day} · D${state.selected-6}` : 'No image selected';
    $('original-caption').textContent = original ? day : 'No image';
    showImage('original-view', original, 'Original image for the selected day', 'Select an image to preview it.');
    showImage('overlay-view', row?.overlay_url, 'Corrected contour over the selected image', row?.note ? 'No contour detected.' : 'Run a forecast to see the contour.');
    $('daily-weight').textContent = number(row?.weight_kg);
    $('daily-note').textContent = row?.note ? 'No valid contour for this day.' : Number.isFinite(row?.weight_kg) ? 'Based on the selected image.' : original ? 'Waiting for a weight estimate.' : 'No image for this day.';
    $('observed-days').textContent = `${state.result?.observed_days ?? '—'} / 7`;
    $('observation-status').textContent = Number.isFinite(row?.weight_kg) ? 'Estimated' : row?.note ? 'No contour' : original ? 'Uploaded' : 'No image';
  }
  function setBusy(busy) {
    state.busy = busy;
    for(const id of ['pig-id', 'window-end', 'clear-button']) $(id).disabled = busy;
    $('infer-button').disabled = busy;
    $('infer-button').textContent = busy ? 'Processing…' : 'Run forecast ↗';
    renderUploads();
  }
  function setStage(stage) {
    const index = {idle:-1, queued:0, contours:1, weights:2, forecast:3, complete:4, failed:-1}[stage] ?? -1;
    document.querySelectorAll('.pipeline-step').forEach((element, i) => {
      element.classList.toggle('done', i < index);
      element.classList.toggle('running', i === index);
    });
  }
  function drawChart(points) {
    const width = 700, height = 230, left = 45, right = 20, top = 18, bottom = 32;
    let minimum = Math.min(...points.map(p => p.predicted_weight_kg)), maximum = Math.max(...points.map(p => p.predicted_weight_kg));
    const padding = Math.max((maximum-minimum)*.15, 1); minimum -= padding; maximum += padding;
    const x = i => left + i/27*(width-left-right);
    const y = value => top + (maximum-value)/(maximum-minimum)*(height-top-bottom);
    const path = points.map((p,i) => `${i ? 'L' : 'M'}${x(i).toFixed(2)},${y(p.predicted_weight_kg).toFixed(2)}`).join(' ');
    let grid = '';
    for(let i=0; i<5; i++) {const value = minimum+(maximum-minimum)*i/4, cy = y(value); grid += `<line x1="${left}" y1="${cy}" x2="${width-right}" y2="${cy}" stroke="#edf2ee"/><text x="${left-10}" y="${cy+3}" text-anchor="end" font-size="9" fill="#9ab0a4">${value.toFixed(1)}</text>`;}
    for(const i of [0,6,13,20,27]) grid += `<text x="${x(i)}" y="${height-9}" text-anchor="middle" font-size="9" fill="#9ab0a4">Day ${i+1}</text>`;
    const selected = state.horizon-1, point = points[selected];
    $('chart').innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Predicted weight over the next 28 days"><defs><linearGradient id="forecast-area" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#b9dfc7" stop-opacity=".45"/><stop offset="1" stop-color="#eff8f1" stop-opacity=".1"/></linearGradient></defs>${grid}<path d="${path} L${x(27)},${height-bottom} L${x(0)},${height-bottom} Z" fill="url(#forecast-area)"/><path d="${path}" fill="none" stroke="#4c9772" stroke-width="2.5" stroke-linecap="round"/><line x1="${x(selected)}" x2="${x(selected)}" y1="${top}" y2="${height-bottom}" stroke="#b4d1be" stroke-dasharray="3 4"/><circle cx="${x(selected)}" cy="${y(point.predicted_weight_kg)}" r="5" fill="#4c9772" stroke="white" stroke-width="2"/></svg>`;
    const chart = $('chart'), svg = chart.querySelector('svg');
    const tooltip = make('div', 'chart-tooltip'); tooltip.hidden = true; chart.append(tooltip);
    svg.addEventListener('pointermove', event => {
      const rect = svg.getBoundingClientRect(); const relative = (event.clientX-rect.left)/rect.width*width;
      const index = Math.max(0, Math.min(27, Math.round((relative-left)/(width-left-right)*27)));
      tooltip.textContent = `Day ${index+1} · ${number(points[index].predicted_weight_kg)} kg`;
      tooltip.style.left = `${Math.max(0, Math.min(rect.width-145, event.clientX-rect.left-50))}px`;
      tooltip.style.top = '8px'; tooltip.hidden = false;
    });
    svg.addEventListener('pointerleave', () => {tooltip.hidden = true;});
    svg.addEventListener('click', event => {
      const rect = svg.getBoundingClientRect(); const relative = (event.clientX-rect.left)/rect.width*width;
      state.horizon = Math.max(1, Math.min(28, Math.round((relative-left)/(width-left-right)*27)+1)); renderForecast();
    });
  }
  const emptyChart = $('chart').innerHTML;
  function renderForecast() {
    const points = state.result?.forecasts || [];
    const point = points[state.horizon-1];
    $('target-label').textContent = `Day ${state.horizon}`;
    $('target-weight').textContent = number(point?.predicted_weight_kg);
    $('target-date').textContent = point?.target_date || 'No forecast date yet';
    $('forecast-observed').textContent = state.result?.observed_days ?? '—';
    $('elapsed-time').textContent = state.result?.elapsed_seconds ? `${state.result.elapsed_seconds.toFixed(1)} s` : '—';
    document.querySelectorAll('[data-horizon]').forEach(button => button.classList.toggle('selected', Number(button.dataset.horizon) === state.horizon));
    $('download-button').disabled = points.length !== 28;
    $('forecast-table').hidden = points.length !== 28;
    if(points.length === 28) {
      drawChart(points);
      const rows = points.map(item => {const tr = make('tr'); tr.append(make('td', '', `Day ${item.horizon_days}`), make('td', '', item.target_date), make('td', '', number(item.predicted_weight_kg))); return tr;});
      $('forecast-rows').replaceChildren(...rows);
    } else $('chart').innerHTML = emptyChart;
  }
  async function responseJSON(response) {
    let body;
    try {body = await response.json();} catch {throw new Error('The server returned an invalid response. Check your connection and try again.');}
    if(!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'The request failed. Check your inputs and try again.');
    return body;
  }
  async function poll(job) {
    if(state.job !== job) return;
    try {
      const data = await responseJSON(await fetch(`/api/jobs/${job}`, {cache:'no-store'}));
      if(state.job !== job) return;
      $('job-progress').hidden = false;
      $('job-progress').classList.toggle('complete', data.status === 'complete');
      $('job-message').textContent = data.message;
      $('job-percent').textContent = `${data.progress}%`; $('progress-fill').style.width = `${data.progress}%`;
      setStage(data.stage);
      if(data.result) {
        state.result = data.result;
        $('window-end').value = data.result.window_end; $('pig-id').value = data.result.pig_id;
        renderUploads(); renderVisual(); renderForecast();
      }
      if(data.status === 'complete') {setBusy(false); $('live-announcer').textContent = 'Your 28-day weight forecast is ready.'; return;}
      if(data.status === 'failed') {setBusy(false); error(data.message); return;}
      state.timer = setTimeout(() => poll(job), 1000);
    } catch(failure) {setBusy(false); error(failure.message || 'Could not load progress. Refresh the page to try again.');}
  }
  $('infer-button').addEventListener('click', async () => {
    if(state.busy) return;
    if(!state.files.some(Boolean)) {error('Upload at least one image to run a forecast.'); return;}
    if(!$('window-end').value) {error('Select the last date of the observation window.'); return;}
    error(''); state.result = null; setBusy(true); setStage('queued');
    $('job-progress').hidden = false; $('job-progress').classList.remove('complete');
    $('job-message').textContent = 'Uploading images…'; $('job-percent').textContent = '0%'; $('progress-fill').style.width = '0%';
    renderVisual(); renderForecast();
    const body = new FormData(); body.set('window_end', $('window-end').value); body.set('pig_id', $('pig-id').value.trim());
    state.files.forEach((file,i) => {if(file) body.set(`day_${i}`, file);});
    try {
      const data = await responseJSON(await fetch('/api/jobs', {method:'POST',body}));
      state.job = data.id; savedJob.set(data.id); poll(data.id);
    } catch(failure) {setBusy(false); setStage('failed'); error(failure.message || 'Upload failed. Check your connection and try again.');}
  });
  $('clear-button').addEventListener('click', () => {
    if(state.busy) return; invalidate();
    state.previews.forEach(url => {if(url) URL.revokeObjectURL(url);});
    state.files.fill(null); state.previews.fill(null); state.selected = 6; error(''); renderUploads(); renderVisual();
  });
  $('window-end').addEventListener('change', () => {invalidate(); renderUploads(); renderVisual();});
  $('pig-id').addEventListener('input', () => {if(state.result) invalidate();});
  $('horizon-tabs').addEventListener('click', event => {const button = event.target.closest('[data-horizon]'); if(button) {state.horizon = Number(button.dataset.horizon); renderForecast();}});
  $('download-button').addEventListener('click', () => {if(state.job && state.result?.forecasts?.length === 28) window.location.assign(`/api/jobs/${state.job}/files/forecast.csv`);});
  async function initialize() {
    renderUploads(); renderVisual();
    try {
      const health = await responseJSON(await fetch('/api/health'));
      state.maxBytes = health.max_file_mb * 1024 * 1024;
      $('service-status').className = `service-status ${health.models_present ? 'ready' : 'error'}`;
      $('service-status').lastChild.textContent = health.models_present ? 'Connected' : 'Models missing';
      const previous = new URLSearchParams(window.location.search).get('job') || savedJob.get();
      if(previous && /^[a-f0-9]{32}$/.test(previous)) {savedJob.set(previous); state.job = previous; setBusy(true); poll(previous);}
    } catch { $('service-status').className = 'service-status error'; $('service-status').lastChild.textContent = 'Offline'; }
  }
  initialize();
})();
