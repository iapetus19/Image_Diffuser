let PRESETS = {};
let LATEST_IMAGES = {
    base: '/outputs/showcase/base.png',
    r4: '/outputs/showcase/r4.png',
    r16: '/outputs/showcase/r16.png',
    hm_r4: '/outputs/showcase/hm_r4.png',
    hm_r16: '/outputs/showcase/hm_r16.png',
};

const WIRES = [
    ['node-prompt', 'node-down', false],
    ['node-prompt', 'node-mid', false],
    ['node-prompt', 'node-up', true],
    ['node-sd15', 'node-down', false],
    ['node-sd15', 'node-up', false],
    ['node-solver', 'node-freeu', true],
    ['node-down', 'node-r16', false],
    ['node-mid', 'node-r16', false],
    ['node-up', 'node-r16', true],
    ['node-up', 'node-r4', false],
    ['node-freeu', 'node-r16', true],
    ['node-r16', 'node-preview', true],
    ['node-r4', 'node-hm4', false],
    ['node-r16', 'node-hm16', true],
    ['node-preview', 'node-app-discovery', true],
    ['node-preview', 'node-app-latency', false],
    ['node-preview', 'node-app-alignment', false],
];

async function boot() {
    const res = await fetch('/api/init');
    const data = await res.json();
    PRESETS = data.presets;
    document.getElementById('lbl-device').textContent = data.device;
    applyPreset('coastal_moto', document.querySelector('.preset-btn'));

    const path = window.location.pathname;
    if (path === '/arena' || path === '/spectral') {
        navigate(path, false);
    } else {
        navigate('/pipeline', false);
    }

    window.addEventListener('resize', drawWires);
    setTimeout(drawWires, 80);
}

function navigate(route, push = true) {
    if (push) window.history.pushState({}, '', route);

    const isPipe = route === '/' || route === '/pipeline';
    const isArena = route === '/arena';
    const isSpec = route === '/spectral';

    document.getElementById('view-pipeline').classList.toggle('hidden', !isPipe);
    document.getElementById('view-arena').classList.toggle('hidden', !isArena);
    document.getElementById('view-spectral').classList.toggle('hidden', !isSpec);

    document.getElementById('dock-pipeline').classList.toggle('active', isPipe);
    document.getElementById('dock-arena').classList.toggle('active', isArena);
    document.getElementById('dock-spectral').classList.toggle('active', isSpec);

    document.getElementById('bar-pipeline').classList.toggle('active', isPipe);
    document.getElementById('bar-arena').classList.toggle('active', isArena);
    document.getElementById('bar-spectral').classList.toggle('active', isSpec);

    if (isPipe) setTimeout(drawWires, 40);
}

function drawWires() {
    const svg = document.getElementById('wire-svg');
    const stage = document.getElementById('view-pipeline');
    if (!svg || stage.classList.contains('hidden')) return;

    const stageRect = stage.getBoundingClientRect();
    svg.innerHTML = '';

    WIRES.forEach(([fromId, toId, isEmerald]) => {
        const elA = document.getElementById(fromId);
        const elB = document.getElementById(toId);
        if (!elA || !elB) return;

        const rA = elA.getBoundingClientRect();
        const rB = elB.getBoundingClientRect();

        const x1 = rA.right - stageRect.left;
        const y1 = rA.top + rA.height / 2 - stageRect.top;
        const x2 = rB.left - stageRect.left;
        const y2 = rB.top + rB.height / 2 - stageRect.top;

        const dx = Math.abs(x2 - x1) * 0.52;
        const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;

        const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        path.setAttribute('d', d);
        path.setAttribute('fill', 'none');
        path.setAttribute('stroke', isEmerald ? 'rgba(16, 185, 129, 0.55)' : 'rgba(255, 255, 255, 0.09)');
        path.setAttribute('stroke-width', isEmerald ? '1.5' : '1');
        svg.appendChild(path);
    });
}

function toggleDrawer(open) {
    document.getElementById('drawer-overlay').classList.toggle('hidden', !open);
    document.getElementById('config-drawer').classList.toggle('hidden', !open);
}

function syncSliders() {
    const d = parseFloat(document.getElementById('rng-down').value).toFixed(2);
    const m = parseFloat(document.getElementById('rng-mid').value).toFixed(2);
    const u = parseFloat(document.getElementById('rng-up').value).toFixed(2);

    document.getElementById('lbl-down').textContent = d;
    document.getElementById('lbl-mid').textContent = m;
    document.getElementById('lbl-up').textContent = u;

    document.getElementById('tag-down').textContent = `λ = ${d}`;
    document.getElementById('tag-mid').textContent = `λ = ${m}`;
    document.getElementById('tag-up').textContent = `λ = ${u}`;
}

function applyPreset(key, btnEl) {
    if (!PRESETS[key]) return;
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
    if (btnEl) btnEl.classList.add('active');

    const p = PRESETS[key];
    document.getElementById('inp-prompt').value = p.prompt;
    document.getElementById('inp-neg').value = p.negative_prompt;
    document.getElementById('rng-down').value = p.down;
    document.getElementById('rng-mid').value = p.mid;
    document.getElementById('rng-up').value = p.up;
    document.getElementById('inp-seed').value = p.seed;
    document.getElementById('lbl-active-preset').textContent = `${key}_seed${p.seed}`;
    syncSliders();
}

function selectPreviewNode(key) {
    document.getElementById('pipeline-preview-img').src = LATEST_IMAGES[key];
    document.getElementById('preview-title').textContent = `stream_${key}`;
}

function toggleArenaHeatmap(showHm) {
    document.getElementById('btn-show-rgb').classList.toggle('active', !showHm);
    document.getElementById('btn-show-hm').classList.toggle('active', showHm);
    document.getElementById('arena-img-r4').src = showHm ? LATEST_IMAGES.hm_r4 : LATEST_IMAGES.r4;
    document.getElementById('arena-img-r16').src = showHm ? LATEST_IMAGES.hm_r16 : LATEST_IMAGES.r16;
}

async function executePipeline() {
    const btn = document.getElementById('btn-exec');
    const barStatus = document.getElementById('bar-status');
    btn.disabled = true;
    btn.innerHTML = '<span>SYNTHESIZING PIPELINE (~55s)...</span>';
    barStatus.textContent = 'STATUS · RUNNING MPS KERNELS';

    try {
        const payload = {
            prompt: document.getElementById('inp-prompt').value,
            negative_prompt: document.getElementById('inp-neg').value,
            down_scale: parseFloat(document.getElementById('rng-down').value),
            mid_scale: parseFloat(document.getElementById('rng-mid').value),
            up_scale: parseFloat(document.getElementById('rng-up').value),
            scheduler: document.getElementById('sel-scheduler').value,
            freeu: document.getElementById('chk-freeu').checked,
            steps: parseInt(document.getElementById('inp-steps').value, 10),
            cfg: parseFloat(document.getElementById('inp-cfg').value),
            seed: parseInt(document.getElementById('inp-seed').value, 10),
        };

        const res = await fetch('/api/ablation', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        const data = await res.json();

        LATEST_IMAGES = data.images;
        document.getElementById('pipeline-preview-img').src = data.images.r16;
        document.getElementById('arena-img-base').src = data.images.base;
        document.getElementById('arena-img-r4').src = data.images.r4;
        document.getElementById('arena-img-r16').src = data.images.r16;

        document.getElementById('tag-rmse16').textContent = `RMSE ${data.metrics.r16.rmse}`;
        document.getElementById('tag-rmse4').textContent = `RMSE ${data.metrics.r4.rmse}`;

        document.getElementById('card-norm-r16').textContent = data.metrics.r16.norm;
        document.getElementById('card-swap-r16').textContent = `${data.metrics.r16.swap_ms} ms`;
        document.getElementById('card-lat-r16').textContent = `${data.metrics.r16.latency} s`;
        document.getElementById('card-clip-r16').textContent = data.metrics.r16.clip;
        document.getElementById('card-clip-r4').textContent = data.metrics.r4.clip;
        document.getElementById('card-rmse-r16').textContent = data.metrics.r16.rmse;

        document.getElementById('arena-clip-base').textContent = `CLIP: ${data.metrics.base.clip}`;
        document.getElementById('arena-lat-base').textContent = `${data.metrics.base.latency}s`;
        document.getElementById('arena-clip-r4').textContent = `CLIP: ${data.metrics.r4.clip}`;
        document.getElementById('arena-rmse-r4').textContent = `RMSE: ${data.metrics.r4.rmse}`;
        document.getElementById('arena-clip-r16').textContent = `CLIP: ${data.metrics.r16.clip}`;
        document.getElementById('arena-rmse-r16').textContent = `RMSE: ${data.metrics.r16.rmse}`;

        toggleDrawer(false);
        barStatus.textContent = 'STATUS · PIPELINE COMPLETE';
        drawWires();
    } catch (e) {
        console.error(e);
        barStatus.textContent = 'STATUS · ERROR';
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<span>⚡ Execute 3-Way Ablation Pipeline</span>';
    }
}

window.addEventListener('DOMContentLoaded', boot);
