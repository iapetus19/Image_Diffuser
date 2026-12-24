from pathlib import Path

server_path = Path("src/lora_ablation/api/server.py")
if server_path.exists():
    code = server_path.read_text()
    old = 'return FileResponse("frontend/index.html")'
    new = 'return FileResponse("frontend/index.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"})'
    if old in code:
        server_path.write_text(code.replace(old, new))

Path("frontend").mkdir(exist_ok=True)

Path("frontend/index.html").write_text("""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LoRA Spectral Studio</title>
    <link rel="stylesheet" href="/static/styles.css?v=5">
    <script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
    <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
    <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
</head>
<body>
    <div id="root"></div>
    <script type="text/babel" src="/static/App.jsx?v=5"></script>
</body>
</html>
""")

Path("frontend/styles.css").write_text("""@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-canvas: #090a0c;
    --bg-card: #111317;
    --bg-input: #0c0e12;
    --bg-emerald-subtle: rgba(16, 185, 129, 0.08);
    --border-subtle: rgba(255, 255, 255, 0.07);
    --border-emerald: rgba(16, 185, 129, 0.45);
    --text-primary: #f1f3f5;
    --text-secondary: #868e96;
    --emerald: #10b981;
    --emerald-bright: #34d399;
    --font-sans: 'Inter', -apple-system, sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
    background-color: var(--bg-canvas);
    background-image:
        radial-gradient(circle at 50% 0%, rgba(16, 185, 129, 0.05) 0%, transparent 50%),
        radial-gradient(rgba(255, 255, 255, 0.03) 1px, transparent 1px);
    background-size: 100% 100%, 28px 28px;
    color: var(--text-primary);
    font-family: var(--font-sans);
    font-size: 13px;
    min-height: 100vh;
}

.topbar {
    max-width: 1280px;
    margin: 0 auto;
    padding: 18px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border-subtle);
}

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 600;
    font-size: 14px;
}

.dot-live {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 10px var(--emerald);
}

.nav-pills {
    display: flex;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 3px;
    gap: 4px;
}

.nav-pill {
    background: transparent;
    border: 1px solid transparent;
    color: var(--text-secondary);
    padding: 6px 16px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
}

.nav-pill:hover { color: var(--text-primary); }
.nav-pill.active {
    background: var(--bg-emerald-subtle);
    color: var(--emerald-bright);
    border-color: var(--border-emerald);
}

.hw-badge {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-secondary);
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    padding: 5px 10px;
    border-radius: 6px;
}

.container {
    max-width: 1280px;
    margin: 0 auto;
    padding: 26px 32px 64px;
}

.control-strip {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 26px;
    display: grid;
    grid-template-columns: 1.5fr 1fr auto;
    gap: 24px;
    align-items: center;
}

.strip-col {
    display: flex;
    flex-direction: column;
    gap: 10px;
}

.preset-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
}

.chip {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary);
    padding: 5px 11px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 11px;
    cursor: pointer;
    transition: all 0.15s ease;
}

.chip:hover, .chip.active {
    border-color: var(--border-emerald);
    color: var(--emerald-bright);
    background: var(--bg-emerald-subtle);
}

.prompt-input {
    width: 100%;
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    color: var(--text-primary);
    font-family: var(--font-sans);
    font-size: 12.5px;
    padding: 10px 12px;
    line-height: 1.45;
    resize: none;
    outline: none;
}

.prompt-input:focus { border-color: var(--border-emerald); }

.sliders-box {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 12px 14px;
}

.slider-item {
    display: flex;
    flex-direction: column;
    gap: 6px;
}

.slider-label {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 10.5px;
    color: var(--text-secondary);
}

.slider-val { color: var(--emerald-bright); font-weight: 600; }

input[type="range"] {
    -webkit-appearance: none;
    width: 100%;
    height: 4px;
    background: #1f242d;
    border-radius: 2px;
}

input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--emerald);
    cursor: pointer;
}

.btn-run {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid var(--border-emerald);
    color: var(--emerald-bright);
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 600;
    padding: 14px 20px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.15s ease;
    white-space: nowrap;
}

.btn-run:hover {
    background: rgba(16, 185, 129, 0.25);
    box-shadow: 0 0 24px rgba(16, 185, 129, 0.2);
}

.btn-run:disabled { opacity: 0.5; cursor: wait; }

.section-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
}

.section-title {
    font-size: 12.5px;
    font-family: var(--font-mono);
    color: var(--text-secondary);
}

.cards-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 24px;
}

.sa-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
}

.sa-card.emerald {
    border-color: var(--border-emerald);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
}

.sa-card-header {
    padding: 12px 16px;
    border-bottom: 1px solid var(--border-subtle);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 12px;
}

.tag-emerald {
    font-size: 10px;
    padding: 2px 7px;
    border-radius: 4px;
    background: var(--bg-emerald-subtle);
    color: var(--emerald-bright);
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.tag-muted {
    font-size: 10px;
    padding: 2px 7px;
    border-radius: 4px;
    background: rgba(255, 255, 255, 0.04);
    color: var(--text-secondary);
}

.sa-img-wrap {
    width: 100%;
    aspect-ratio: 1 / 1;
    background: #07080a;
}

.sa-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}

.sa-metrics {
    padding: 12px 16px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    border-top: 1px solid var(--border-subtle);
    background: rgba(9, 10, 12, 0.5);
}

.metric-box {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-family: var(--font-mono);
}

.metric-lbl { font-size: 9.5px; color: var(--text-secondary); }
.metric-val { font-size: 12px; color: var(--text-primary); font-weight: 600; }

.graph-stage {
    position: relative;
    padding: 24px 0;
}

.graph-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 1;
}

.graph-cols-3 {
    display: grid;
    grid-template-columns: 290px 290px 320px;
    justify-content: space-between;
    align-items: center;
    position: relative;
    z-index: 2;
}

.graph-col {
    display: flex;
    flex-direction: column;
    gap: 16px;
}

.graph-col-title {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
}

.p-node {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 14px 16px;
}

.p-node.emerald {
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.08) 0%, var(--bg-card) 100%);
    border-color: var(--border-emerald);
}

.p-node-title {
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 500;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
}

.p-node-sub {
    font-size: 11.5px;
    color: var(--text-secondary);
    line-height: 1.4;
}

.cards-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
}
""")

Path("frontend/App.jsx").write_text("""const { useState, useEffect, useRef } = React;

function App() {
    const [tab, setTab] = useState('studio');
    const [showHeatmaps, setShowHeatmaps] = useState(false);
    const [running, setRunning] = useState(false);
    const [presets, setPresets] = useState({});
    const fileInputRef = useRef(null);

    const [config, setConfig] = useState({
        presetKey: 'coastal_moto',
        prompt: '',
        negativePrompt: '',
        down: 0.25,
        mid: 0.40,
        up: 1.10,
        steps: 22,
        cfg: 7.5,
        seed: 77,
        scheduler: 'dpm++_karras',
        freeu: true,
        initImage: null,
        imageName: '',
        strength: 0.62,
    });

    const [images, setImages] = useState({
        base: '/outputs/showcase/base.png',
        r4: '/outputs/showcase/r4.png',
        r16: '/outputs/showcase/r16.png',
        hm_r4: '/outputs/showcase/hm_r4.png',
        hm_r16: '/outputs/showcase/hm_r16.png',
    });

    const [telemetry, setTelemetry] = useState({
        device: 'MPS',
        base: { clip: 41.54, latency: 28.17 },
        r4: { clip: 37.11, rmse: 38.26, norm: 0.7557, latency: 28.06, swap_ms: 331.1 },
        r16: { clip: 37.25, rmse: 46.06, norm: 0.3994, latency: 27.92, swap_ms: 338.5 },
    });

    useEffect(() => {
        fetch('/api/init')
            .then(r => r.json())
            .then(data => {
                setPresets(data.presets);
                const p = data.presets.coastal_moto;
                setConfig(c => ({
                    ...c,
                    prompt: p.prompt,
                    negativePrompt: p.negative_prompt,
                    down: p.down,
                    mid: p.mid,
                    up: p.up,
                    seed: p.seed,
                }));
                setTelemetry(t => ({ ...t, device: data.device }));
            });
    }, []);

    const selectPreset = (key) => {
        const p = presets[key];
        if (!p) return;
        setConfig({
            ...config,
            presetKey: key,
            prompt: p.prompt,
            negativePrompt: p.negative_prompt,
            down: p.down,
            mid: p.mid,
            up: p.up,
            seed: p.seed,
        });
    };

    const handlePhotoUpload = (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            setConfig({ ...config, initImage: ev.target.result, imageName: file.name.slice(0, 14) });
        };
        reader.readAsDataURL(file);
    };

    const runAblation = async () => {
        setRunning(true);
        try {
            const res = await fetch('/api/ablation', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt: config.prompt,
                    negative_prompt: config.negativePrompt,
                    down_scale: config.down,
                    mid_scale: config.mid,
                    up_scale: config.up,
                    scheduler: config.scheduler,
                    freeu: config.freeu,
                    steps: config.steps,
                    cfg: config.cfg,
                    seed: config.seed,
                    init_image_b64: config.initImage,
                    strength: config.strength,
                }),
            });
            const data = await res.json();
            setImages(data.images);
            setTelemetry(t => ({
                ...t,
                base: data.metrics.base,
                r4: data.metrics.r4,
                r16: data.metrics.r16,
            }));
        } catch (err) {
            console.error(err);
        } finally {
            setRunning(false);
        }
    };

    return (
        <div>
            <header className="topbar">
                <div className="brand">
                    <span className="dot-live" />
                    <span>LoRA Spectral Studio</span>
                </div>

                <nav className="nav-pills">
                    <button className={`nav-pill ${tab === 'studio' ? 'active' : ''}`} onClick={() => setTab('studio')}>
                        Studio
                    </button>
                    <button className={`nav-pill ${tab === 'pipeline' ? 'active' : ''}`} onClick={() => setTab('pipeline')}>
                        Pipeline Graph
                    </button>
                    <button className={`nav-pill ${tab === 'metrics' ? 'active' : ''}`} onClick={() => setTab('metrics')}>
                        SVD Metrics
                    </button>
                </nav>

                <div className="hw-badge">
                    {telemetry.device} · FP16 · O(1) Fused
                </div>
            </header>

            <main className="container">
                {tab === 'studio' && (
                    <>
                        <section className="control-strip">
                            <div className="strip-col">
                                <div className="preset-row">
                                    {Object.entries(presets).map(([k, val]) => (
                                        <button
                                            key={k}
                                            className={`chip ${config.presetKey === k ? 'active' : ''}`}
                                            onClick={() => selectPreset(k)}
                                        >
                                            {val.title}
                                        </button>
                                    ))}

                                    <input
                                        type="file"
                                        accept="image/*"
                                        ref={fileInputRef}
                                        style={{ display: 'none' }}
                                        onChange={handlePhotoUpload}
                                    />
                                    <button
                                        className={`chip ${config.initImage ? 'active' : ''}`}
                                        onClick={() => fileInputRef.current.click()}
                                    >
                                        {config.initImage ? `Photo: ${config.imageName}` : '+ Upload Photo (Img2Img)'}
                                    </button>
                                    {config.initImage && (
                                        <button
                                            className="chip"
                                            style={{ color: '#f87171' }}
                                            onClick={() => setConfig({ ...config, initImage: null, imageName: '' })}
                                        >
                                            ✕ Clear
                                        </button>
                                    )}
                                </div>

                                <textarea
                                    className="prompt-input"
                                    rows="2"
                                    value={config.prompt}
                                    onChange={e => setConfig({ ...config, prompt: e.target.value })}
                                    placeholder="Enter prompt..."
                                />
                            </div>

                            <div className="sliders-box">
                                <div className="slider-item">
                                    <div className="slider-label">
                                        <span>Structure</span>
                                        <span className="slider-val">{config.down.toFixed(2)}</span>
                                    </div>
                                    <input
                                        type="range" min="0" max="1.5" step="0.05"
                                        value={config.down}
                                        onChange={e => setConfig({ ...config, down: parseFloat(e.target.value) })}
                                    />
                                </div>

                                <div className="slider-item">
                                    <div className="slider-label">
                                        <span>Pose</span>
                                        <span className="slider-val">{config.mid.toFixed(2)}</span>
                                    </div>
                                    <input
                                        type="range" min="0" max="1.5" step="0.05"
                                        value={config.mid}
                                        onChange={e => setConfig({ ...config, mid: parseFloat(e.target.value) })}
                                    />
                                </div>

                                <div className="slider-item">
                                    <div className="slider-label">
                                        <span>Style</span>
                                        <span className="slider-val">{config.up.toFixed(2)}</span>
                                    </div>
                                    <input
                                        type="range" min="0" max="1.5" step="0.05"
                                        value={config.up}
                                        onChange={e => setConfig({ ...config, up: parseFloat(e.target.value) })}
                                    />
                                </div>
                            </div>

                            <button className="btn-run" disabled={running} onClick={runAblation}>
                                {running ? 'Synthesizing...' : '▶ Run 3-Way Ablation'}
                            </button>
                        </section>

                        <div className="section-bar">
                            <span className="section-title">
                                {config.initImage
                                    ? `Img2Img Mode (Strength γ = ${config.strength}) · Seed ${config.seed}`
                                    : `Txt2Img Mode · DPM++ 2M Karras · Seed ${config.seed}`}
                            </span>

                            <div className="nav-pills">
                                <button
                                    className={`nav-pill ${!showHeatmaps ? 'active' : ''}`}
                                    onClick={() => setShowHeatmaps(false)}
                                >
                                    Images
                                </button>
                                <button
                                    className={`nav-pill ${showHeatmaps ? 'active' : ''}`}
                                    onClick={() => setShowHeatmaps(true)}
                                >
                                    Heatmaps
                                </button>
                            </div>
                        </div>

                        <section className="cards-3">
                            <div className="sa-card">
                                <div className="sa-card-header">
                                    <span>Base SD 1.5</span>
                                    <span className="tag-muted">Unadapted · r = 0</span>
                                </div>
                                <div className="sa-img-wrap">
                                    <img src={images.base} alt="Base SD 1.5" />
                                </div>
                                <div className="sa-metrics">
                                    <div className="metric-box">
                                        <span className="metric-lbl">CLIP SCORE</span>
                                        <span className="metric-val">{telemetry.base.clip}</span>
                                    </div>
                                    <div className="metric-box">
                                        <span className="metric-lbl">WEIGHT NORM</span>
                                        <span className="metric-val">0.0000</span>
                                    </div>
                                    <div className="metric-box">
                                        <span className="metric-lbl">LATENCY</span>
                                        <span className="metric-val">{telemetry.base.latency}s</span>
                                    </div>
                                </div>
                            </div>

                            <div className="sa-card">
                                <div className="sa-card-header">
                                    <span>LoRA Rank 4</span>
                                    <span className="tag-muted">3.08 MB · erank 3.50/4</span>
                                </div>
                                <div className="sa-img-wrap">
                                    <img src={showHeatmaps ? images.hm_r4 : images.r4} alt="LoRA Rank 4" />
                                </div>
                                <div className="sa-metrics">
                                    <div className="metric-box">
                                        <span className="metric-lbl">CLIP SCORE</span>
                                        <span className="metric-val">{telemetry.r4.clip}</span>
                                    </div>
                                    <div className="metric-box">
                                        <span className="metric-lbl">PIXEL RMSE</span>
                                        <span className="metric-val">{telemetry.r4.rmse}</span>
                                    </div>
                                    <div className="metric-box">
                                        <span className="metric-lbl">NORM ||ΔW||</span>
                                        <span className="metric-val">{telemetry.r4.norm}</span>
                                    </div>
                                </div>
                            </div>

                            <div className="sa-card emerald">
                                <div className="sa-card-header">
                                    <span>LoRA Rank 16</span>
                                    <span className="tag-emerald">12.20 MB · erank 11.87/16</span>
                                </div>
                                <div className="sa-img-wrap">
                                    <img src={showHeatmaps ? images.hm_r16 : images.r16} alt="LoRA Rank 16" />
                                </div>
                                <div className="sa-metrics">
                                    <div className="metric-box">
                                        <span className="metric-lbl">CLIP SCORE</span>
                                        <span className="metric-val">{telemetry.r16.clip}</span>
                                    </div>
                                    <div className="metric-box">
                                        <span className="metric-lbl">PIXEL RMSE</span>
                                        <span className="metric-val" style={{ color: 'var(--emerald-bright)' }}>{telemetry.r16.rmse}</span>
                                    </div>
                                    <div className="metric-box">
                                        <span className="metric-lbl">NORM ||ΔW||</span>
                                        <span className="metric-val">{telemetry.r16.norm}</span>
                                    </div>
                                </div>
                            </div>
                        </section>
                    </>
                )}

                {tab === 'pipeline' && <PipelineGraph config={config} telemetry={telemetry} />}

                {tab === 'metrics' && (
                    <section className="cards-2">
                        <div className="sa-card">
                            <div className="sa-card-header">
                                <span>SVD Singular Value Spectrum</span>
                                <span className="tag-emerald">erank: 3.50 vs 11.87</span>
                            </div>
                            <div className="sa-img-wrap" style={{ aspectRatio: '16/9' }}>
                                <img src="/outputs/plots/svd_spectrum.png" alt="SVD Spectrum" />
                            </div>
                        </div>

                        <div className="sa-card">
                            <div className="sa-card-header">
                                <span>Layer-Wise Frobenius Norms</span>
                                <span className="tag-muted">Encoder vs Bottleneck vs Decoder</span>
                            </div>
                            <div className="sa-img-wrap" style={{ aspectRatio: '16/9' }}>
                                <img src="/outputs/plots/layer_norms.png" alt="Layer Norms" />
                            </div>
                        </div>

                        <div className="sa-card">
                            <div className="sa-card-header">
                                <span>Smoothed Training Loss Convergence</span>
                                <span className="tag-muted">0.1547 (r=4) vs 0.1530 (r=16)</span>
                            </div>
                            <div className="sa-img-wrap" style={{ aspectRatio: '16/9' }}>
                                <img src="/outputs/plots/loss_convergence.png" alt="Loss Convergence" />
                            </div>
                        </div>

                        <div className="sa-card">
                            <div className="sa-card-header">
                                <span>5-Column Master Benchmark Matrix</span>
                                <span className="tag-muted">Base | r=4 | r=16 | Heatmaps</span>
                            </div>
                            <div className="sa-img-wrap" style={{ aspectRatio: '16/9' }}>
                                <img src="/outputs/grids/ablation_master_grid.png" alt="Master Grid" />
                            </div>
                        </div>
                    </section>
                )}
            </main>
        </div>
    );
}

function PipelineGraph({ config, telemetry }) {
    const stageRef = useRef(null);
    const [wires, setWires] = useState([]);

    useEffect(() => {
        const draw = () => {
            if (!stageRef.current) return;
            const rect = stageRef.current.getBoundingClientRect();
            const links = [
                ['g-in-1', 'g-mid-1', false],
                ['g-in-1', 'g-mid-3', true],
                ['g-in-2', 'g-mid-1', false],
                ['g-in-2', 'g-mid-2', false],
                ['g-mid-1', 'g-out-1', false],
                ['g-mid-2', 'g-out-1', false],
                ['g-mid-3', 'g-out-1', true],
                ['g-mid-3', 'g-out-2', true],
            ];
            const next = [];
            links.forEach(([a, b, em], i) => {
                const elA = document.getElementById(a);
                const elB = document.getElementById(b);
                if (!elA || !elB) return;
                const rA = elA.getBoundingClientRect();
                const rB = elB.getBoundingClientRect();
                const x1 = rA.right - rect.left;
                const y1 = rA.top + rA.height / 2 - rect.top;
                const x2 = rB.left - rect.left;
                const y2 = rB.top + rB.height / 2 - rect.top;
                const dx = (x2 - x1) * 0.5;
                next.push({
                    key: i,
                    d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
                    em,
                });
            });
            setWires(next);
        };
        setTimeout(draw, 50);
        window.addEventListener('resize', draw);
        return () => window.removeEventListener('resize', draw);
    }, []);

    return (
        <section className="graph-stage" ref={stageRef}>
            <svg className="graph-svg">
                {wires.map(w => (
                    <path
                        key={w.key}
                        d={w.d}
                        fill="none"
                        stroke={w.em ? 'rgba(16, 185, 129, 0.6)' : 'rgba(255, 255, 255, 0.1)'}
                        strokeWidth={w.em ? '2' : '1.2'}
                    />
                ))}
            </svg>

            <div className="graph-cols-3">
                <div className="graph-col">
                    <div className="graph-col-title">1. Conditioning Layer</div>
                    <div className="p-node emerald" id="g-in-1">
                        <div className="p-node-title">
                            <span>clip_text_encoder</span>
                            <span className="tag-emerald">READY</span>
                        </div>
                        <div className="p-node-sub">ViT-L/14 token embeddings (≤77 tokens) · CFG = {config.cfg}</div>
                    </div>
                    <div className="p-node" id="g-in-2">
                        <div className="p-node-title">
                            <span>{config.initImage ? 'vae_img2img_latent' : 'gaussian_noise_zT'}</span>
                            <span className="tag-muted">Seed {config.seed}</span>
                        </div>
                        <div className="p-node-sub">
                            {config.initImage ? `SDEdit Photo Conditioning (γ = ${config.strength})` : 'Pure Txt2Img Latent Initialization'}
                        </div>
                    </div>
                </div>

                <div className="graph-col">
                    <div className="graph-col-title">2. Block-Routed U-Net</div>
                    <div className="p-node" id="g-mid-1">
                        <div className="p-node-title">
                            <span>unet.down_blocks</span>
                            <span className="tag-muted">λ = {config.down.toFixed(2)}</span>
                        </div>
                        <div className="p-node-sub">48 Cross-Attention projections · Preserves macro layout</div>
                    </div>
                    <div className="p-node" id="g-mid-2">
                        <div className="p-node-title">
                            <span>unet.mid_block</span>
                            <span className="tag-muted">λ = {config.mid.toFixed(2)}</span>
                        </div>
                        <div className="p-node-sub">8 Bottleneck projections · Preserves subject pose</div>
                    </div>
                    <div className="p-node emerald" id="g-mid-3">
                        <div className="p-node-title">
                            <span>unet.up_blocks</span>
                            <span className="tag-emerald">λ = {config.up.toFixed(2)}</span>
                        </div>
                        <div className="p-node-sub">72 Decoder projections · Injects full Ghibli brushwork</div>
                    </div>
                </div>

                <div className="graph-col">
                    <div className="graph-col-title">3. Algebraic Fusion & Telemetry</div>
                    <div className="p-node emerald" id="g-out-1">
                        <div className="p-node-title">
                            <span>W_fused = W_0 + λ(α/r)BA</span>
                            <span className="tag-emerald">O(1) FUSED</span>
                        </div>
                        <div className="p-node-sub">
                            Hot-swaps 128 layers in {telemetry.r16.swap_ms} ms · Denoising: {telemetry.r16.latency}s
                        </div>
                    </div>
                    <div className="p-node" id="g-out-2">
                        <div className="p-node-title">
                            <span>svd_effective_rank</span>
                            <span className="tag-emerald">11.87 / 16</span>
                        </div>
                        <div className="p-node-sub">
                            R16 norm ||ΔW||_F = {telemetry.r16.norm} · R4 norm ||ΔW||_F = {telemetry.r4.norm}
                        </div>
                    </div>
                </div>
            </div>
        </section>
    );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
""")

print("✓ Successfully updated React 18 UI files (v=5)!")
