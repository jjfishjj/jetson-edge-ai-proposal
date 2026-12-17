const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const dashboardScript = fs.readFileSync(
  path.join(__dirname, '..', 'dashboard', 'app.js'),
  'utf8',
);

async function renderStats(payload) {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, { textContent: '', className: '', style: {}, innerHTML: '' });
      }
      return elements.get(id);
    },
  };
  const context = {
    document,
    fetch: async () => ({ ok: true, json: async () => payload }),
    setInterval() {},
  };

  vm.runInNewContext(dashboardScript, context);
  await new Promise((resolve) => setImmediate(resolve));
  return elements;
}

function statsPayload(latency) {
  return {
    status: 'starting',
    model: 'test-model',
    counts: { in: 0, out: 0, inside_estimate: 0 },
    runtime: { frames: 0, fps_average: 0 },
    latency_inference_ms: latency,
    history_24h: [],
  };
}

test('unmeasured latency stays blank while true zero counts stay zero', async () => {
  const elements = await renderStats(statsPayload({ p50_ms: null, p95_ms: null, samples: 0 }));

  assert.equal(elements.get('p50').textContent, '—');
  assert.equal(elements.get('p95').textContent, '—');
  assert.equal(elements.get('count-in').textContent, '0');
  assert.equal(elements.get('fps').textContent, '0');
});

test('measured latency values remain visible', async () => {
  const elements = await renderStats(statsPayload({ p50_ms: 12.5, p95_ms: 25, samples: 8 }));

  assert.equal(elements.get('p50').textContent, '12.5');
  assert.equal(elements.get('p95').textContent, '25');
});
