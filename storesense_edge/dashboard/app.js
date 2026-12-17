const $ = (id) => document.getElementById(id);
const fmt = (n) => {
  const value = Number(n);
  return n !== null && n !== undefined && n !== '' && Number.isFinite(value)
    ? value.toLocaleString('zh-TW')
    : '—';
};

function drawTrend(rows) {
  const root = $('trend');
  if (!rows || !rows.length) {
    root.innerHTML = '<div class="empty-chart">尚無逐小時彙總資料</div>';
    return;
  }
  const max = Math.max(1, ...rows.flatMap((r) => [r.in || 0, r.out || 0]));
  root.innerHTML = rows.map((row) => {
    const a = Math.max(2, Math.round((row.in || 0) / max * 100));
    const b = Math.max(2, Math.round((row.out || 0) / max * 100));
    const label = String(row.hour || '').slice(11, 13) || '·';
    return `<div class="hour-col" title="${label}:00　進 ${fmt(row.in)} / 出 ${fmt(row.out)}"><i class="bar-in" style="height:${a}%"></i><i class="bar-out" style="height:${b}%"></i><label>${label}</label></div>`;
  }).join('');
}

function update(data) {
  const status = data.status;
  $('connection-title').textContent = status === 'running' ? '相機分析中' : status === 'camera_error' ? '相機未連線' : '服務啟動中';
  $('model-name').textContent = data.model ? `模型：${data.model}` : '等待邊緣服務';
  $('status-dot').className = `status-dot ${status === 'running' ? 'ok' : status === 'camera_error' ? 'error' : ''}`;
  const counts = data.counts || {};
  $('inside').textContent = fmt(counts.inside_estimate);
  $('count-in').textContent = fmt(counts.in);
  $('count-out').textContent = fmt(counts.out);
  const runtime = data.runtime || {};
  $('fps').textContent = fmt(runtime.fps_average);
  $('frame-count').textContent = `${fmt(runtime.frames)} 個影格已處理`;
  const latency = data.latency_inference_ms || {};
  $('p50').textContent = fmt(latency.p50_ms);
  $('p95').textContent = fmt(latency.p95_ms);
  $('latency-samples').textContent = fmt(latency.samples);
  const scale = Math.max(Number(latency.p95_ms) || 0, 50);
  $('latency-bar').style.width = `${Math.min(100, (Number(latency.p95_ms) || 0) / scale * 100)}%`;
  $('latency-max').textContent = `${fmt(scale)} ms`;
  drawTrend(data.history_24h);
}

async function poll() {
  try {
    const response = await fetch('/api/stats', { cache: 'no-store' });
    if (!response.ok) throw new Error('service unavailable');
    update(await response.json());
  } catch (_) {
    $('connection-title').textContent = '等待本機服務';
    $('model-name').textContent = '啟動 storesense_edge/server.py 後自動連線';
    $('status-dot').className = 'status-dot error';
  }
}

function tick() {
  $('clock').textContent = new Intl.DateTimeFormat('zh-TW', { hour: '2-digit', minute: '2-digit', hour12: false }).format(new Date());
}
tick();
setInterval(tick, 1000);
poll();
setInterval(poll, 2000);
