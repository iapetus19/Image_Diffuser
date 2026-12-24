from pathlib import Path

Path("frontend/index.html").write_text("""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LoRA Spectral Studio</title>
    <link rel="stylesheet" href="/static/styles.css?v=6">
    <script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
    <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
    <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
</head>
<body>
    <div id="root"></div>
    <script type="text/babel" src="/static/App.jsx?v=6"></script>
</body>
</html>
""")

css_extra = """
.control-strip-v6 {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 26px;
    display: grid;
    grid-template-columns: 190px 1.4fr 1fr auto;
    gap: 20px;
    align-items: stretch;
}

.upload-zone {
    background: var(--bg-input);
    border: 1px dashed rgba(16, 185, 129, 0.45);
    border-radius: 10px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    cursor: pointer;
    position: relative;
    transition: all 0.15s ease;
    min-height: 112px;
}

.upload-zone:hover {
    background: var(--bg-emerald-subtle);
    border-color: var(--emerald-bright);
}

.upload-zone.has-img {
    border-style: solid;
    border-color: var(--emerald);
    padding: 6px;
}

.upload-thumb {
    width: 100%;
    height: 74px;
    object-fit: cover;
    border-radius: 6px;
    margin-bottom: 6px;
}

.upload-clear {
    position: absolute;
    top: 8px;
    right: 8px;
    background: rgba(9, 10, 12, 0.85);
    border: 1px solid rgba(248, 113, 113, 0.5);
    color: #f87171;
    font-family: var(--font-mono);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 4px;
    cursor: pointer;
}
"""

css_path = Path("frontend/styles.css")
if ".control-strip-v6" not in css_path.read_text():
    css_path.write_text(css_path.read_text() + "\n" + css_extra)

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

    const loadFileObject = (file) => {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            setConfig(c => ({
                ...c,
                initImage: ev.target.result,
                imageName: file.name.slice(0, 14),
            }));
        };
        reader.readAsDataURL(file);
    };

    const handlePhotoUpload = (e) => {
        loadFileObject(e.target.files[0]);
    };

    const handleDrop = (e) => {
        e.preventDefault();
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            loadFileObject(e.dataTransfer.files[0]);
        }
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
                        <section className="control-strip-v6">
                            <input
                                type="file"
                                accept="image/*"
                                ref={fileInputRef}
                                style={{ display: 'none' }}
                                onChange={handlePhotoUpload}
                            />

                            <div
                                className={`upload-zone ${config.initImage ? 'has-img' : ''}`}
                                onClick={() => fileInputRef.current.click()}
                                onDragOver={(e) => e.preventDefault()}
                                onDrop={handleDrop}
                            >
                                {config.initImage ? (
                                    <>
                                        <button
                                            className="upload-clear"
                                            onClick={(e) => {
                                                e.stopPropagation();
                                                setConfig({ ...config, initImage: null, imageName: '' });
                                            }}
                                        >
                                            ✕
                                        </button>
                                        <img src={config.initImage} className="upload-thumb" alt="Uploaded" />
                                        <div style={{ width: '100%', padding: '0 4px' }} onClick={(e) => e.stopPropagation()}>
                                            <div className="slider-label">
                                                <span>Strength</span>
                                                <span className="slider-val">{config.strength.toFixed(2)}</span>
                                            </div>
                                            <input
                                                type="range" min="0.25" max="0.90" step="0.05"
                                                value={config.strength}
                                                onChange={e => setConfig({ ...config, strength: parseFloat(e.target.value) })}
                                            />
                                        </div>
                                    </>
                                ) : (
                                    <>
                                        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#34d399" strokeWidth="1.8" style={{ marginBottom: '6px' }}>
                                            <rect x="3" y="3" width="18" height="18" rx="3" />
                                            <circle cx="8.5" cy="8.5" r="1.5" />
                                            <path d="M21 15l-5-5L5 21" />
                                        </svg>
                                        <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--emerald-bright)', fontWeight: 500 }}>
                                            + Add Reference Photo
                                        </span>
                                        <span style={{ fontSize: '10px', color: 'var(--text-secondary)', marginTop: '3px' }}>
                                            Click or Drop (Img2Img)
                                        </span>
                                    </>
                                )}
                            </div>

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
                                </div>

                                <textarea
                                    className="prompt-input"
                                    rows="2"
                                    value={config.prompt}
                                    onChange={e => setConfig({ ...config, prompt: e.target.value })}
                                    placeholder="Describe style & scene..."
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
                                    ? `Img2Img Active (${config.imageName} · Strength γ = ${config.strength.toFixed(2)}) · Seed ${config.seed}`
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

print("✓ Added dedicated + Add Reference Photo dropzone & Strength slider (v=6)!")
