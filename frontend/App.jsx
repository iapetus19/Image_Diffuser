const { useState, useEffect, useRef } = React;

function App() {
    const [showHeatmaps, setShowHeatmaps] = useState(false);
    const [running, setRunning] = useState(false);
    const [presets, setPresets] = useState({});
    const [baseNorms, setBaseNorms] = useState({
        r4: { down_blocks: 0.912, mid_block: 0.845, up_blocks: 1.074 },
        r16: { down_blocks: 0.478, mid_block: 0.442, up_blocks: 0.564 },
    });
    const fileInputRef = useRef(null);
    const boardRef = useRef(null);
    const [wires, setWires] = useState([]);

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
        strength: 0.68,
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
        mode: 'TXT2IMG',
        base: { clip: 41.54, latency: 28.17 },
        r4: { clip: 37.11, rmse: 38.26, norm: 0.7557, latency: 28.06, swap_ms: 331.1 },
        r16: { clip: 37.25, rmse: 46.06, norm: 0.3994, latency: 27.92, swap_ms: 338.5 },
    });

    // Live dynamically-scaled Frobenius norms per U-Net block as user drags sliders
    const liveR16Down = (baseNorms.r16.down_blocks * config.down).toFixed(3);
    const liveR16Mid = (baseNorms.r16.mid_block * config.mid).toFixed(3);
    const liveR16Up = (baseNorms.r16.up_blocks * config.up).toFixed(3);
    const liveMeanNormR16 = (
        (48 * parseFloat(liveR16Down) + 8 * parseFloat(liveR16Mid) + 72 * parseFloat(liveR16Up)) / 128.0
    ).toFixed(4);
    const liveMeanNormR4 = (
        (48 * baseNorms.r4.down_blocks * config.down +
         8 * baseNorms.r4.mid_block * config.mid +
         72 * baseNorms.r4.up_blocks * config.up) / 128.0
    ).toFixed(4);

    useEffect(() => {
        fetch('/api/init')
            .then(r => r.json())
            .then(data => {
                setPresets(data.presets);
                if (data.base_block_norms) setBaseNorms(data.base_block_norms);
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

    const computeWires = () => {
        if (!boardRef.current) return;
        const rect = boardRef.current.getBoundingClientRect();
        const connections = [
            ['node-photo', 'node-down', config.down],
            ['node-photo', 'node-mid', config.mid],
            ['node-prompt-box', 'node-down', config.down],
            ['node-prompt-box', 'node-mid', config.mid],
            ['node-prompt-box', 'node-up', config.up],
            ['node-down', 'node-telemetry', config.down],
            ['node-mid', 'node-telemetry', config.mid],
            ['node-up', 'node-telemetry', config.up],
        ];
        const next = [];
        connections.forEach(([fromId, toId, weight], idx) => {
            const elA = document.getElementById(fromId);
            const elB = document.getElementById(toId);
            if (!elA || !elB) return;
            const rA = elA.getBoundingClientRect();
            const rB = elB.getBoundingClientRect();
            const x1 = rA.right - rect.left;
            const y1 = rA.top + rA.height / 2 - rect.top;
            const x2 = rB.left - rect.left;
            const y2 = rB.top + rB.height / 2 - rect.top;
            const dx = Math.abs(x2 - x1) * 0.5;
            next.push({
                key: idx,
                d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
                weight,
            });
        });
        setWires(next);
    };

    useEffect(() => {
        const timer = setTimeout(computeWires, 50);
        window.addEventListener('resize', computeWires);
        return () => {
            clearTimeout(timer);
            window.removeEventListener('resize', computeWires);
        };
    }, [config]);

    const selectPreset = (key) => {
        const p = presets[key];
        if (!p) return;
        setConfig(c => ({
            ...c,
            presetKey: key,
            prompt: p.prompt,
            negativePrompt: p.negative_prompt,
            down: p.down,
            mid: p.mid,
            up: p.up,
            seed: p.seed,
        }));
    };

    const loadFileObject = (file) => {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            const p = presets.portrait_ghibli || presets.coastal_moto;
            setConfig(c => ({
                ...c,
                presetKey: 'portrait_ghibli',
                prompt: p ? p.prompt : c.prompt,
                negativePrompt: p ? p.negative_prompt : c.negativePrompt,
                down: 0.85,
                mid: 0.95,
                up: 1.25,
                strength: 0.68,
                initImage: ev.target.result,
                imageName: file.name.slice(0, 14),
            }));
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
                mode: data.mode,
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
                    <span className={`dot-live ${running ? 'running' : ''}`} />
                    <span>LoRA Spectral Pipeline</span>
                    <span className="tag-emerald" style={{ marginLeft: '6px' }}>
                        {config.initImage ? `IMG2IMG (γ=${config.strength.toFixed(2)})` : 'TXT2IMG'}
                    </span>
                </div>

                <div className="hw-group">
                    <span className="hw-badge">W_fused = W_0 + λ_b(α/r)BA</span>
                    <span className="hw-badge">{telemetry.device} · FP16 · {telemetry.r16.swap_ms}ms Swap</span>
                </div>
            </header>

            <main className="container">
                {/* ========================================================= */}
                {/* UNIFIED INTERACTIVE PIPELINE GRAPH + LIVE TELEMETRY       */}
                {/* ========================================================= */}
                <section className="pipeline-board" ref={boardRef}>
                    <svg className="wire-svg">
                        {wires.map(w => {
                            const active = w.weight > 0.5;
                            const strokeW = Math.max(1.0, Math.min(2.8, w.weight * 2.0));
                            return (
                                <path
                                    key={w.key}
                                    d={w.d}
                                    fill="none"
                                    className={running ? 'wire-flowing' : ''}
                                    stroke={active ? 'rgba(16, 185, 129, 0.65)' : 'rgba(255, 255, 255, 0.12)'}
                                    strokeWidth={strokeW}
                                />
                            );
                        })}
                    </svg>

                    <div className="pipeline-grid">
                        {/* STAGE 1: LATENT SOURCE (PHOTO OR NOISE) */}
                        <div className="stage-col">
                            <span className="stage-label">1. Latent Input</span>
                            <input
                                type="file"
                                accept="image/*"
                                ref={fileInputRef}
                                style={{ display: 'none' }}
                                onChange={e => loadFileObject(e.target.files[0])}
                            />
                            <div
                                id="node-photo"
                                className={`upload-zone ${config.initImage ? 'has-img' : ''}`}
                                onClick={() => fileInputRef.current.click()}
                                onDragOver={e => e.preventDefault()}
                                onDrop={e => {
                                    e.preventDefault();
                                    if (e.dataTransfer.files[0]) loadFileObject(e.dataTransfer.files[0]);
                                }}
                            >
                                {config.initImage ? (
                                    <>
                                        <button
                                            className="upload-clear"
                                            onClick={e => {
                                                e.stopPropagation();
                                                setConfig({ ...config, initImage: null, imageName: '' });
                                            }}
                                        >
                                            ✕
                                        </button>
                                        <img src={config.initImage} className="upload-thumb" alt="Ref" />
                                        <div style={{ width: '100%' }} onClick={e => e.stopPropagation()}>
                                            <div className="norm-bar-lbl">
                                                <span>Noise γ</span>
                                                <span style={{ color: 'var(--emerald-bright)' }}>{config.strength.toFixed(2)}</span>
                                            </div>
                                            <input
                                                type="range" min="0.30" max="0.85" step="0.05"
                                                value={config.strength}
                                                onChange={e => setConfig({ ...config, strength: parseFloat(e.target.value) })}
                                            />
                                        </div>
                                    </>
                                ) : (
                                    <>
                                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#34d399" strokeWidth="1.8" style={{ marginBottom: '6px' }}>
                                            <rect x="3" y="3" width="18" height="18" rx="3" />
                                            <circle cx="8.5" cy="8.5" r="1.5" />
                                            <path d="M21 15l-5-5L5 21" />
                                        </svg>
                                        <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10.5px', color: 'var(--emerald-bright)' }}>
                                            + Reference Photo
                                        </span>
                                        <span style={{ fontSize: '10px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                                            Drop image for Img2Img
                                        </span>
                                    </>
                                )}
                            </div>
                        </div>

                        {/* STAGE 2: CLIP PROMPT CONDITIONING */}
                        <div className="stage-col" id="node-prompt-box">
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                <span className="stage-label">2. CLIP Conditioning</span>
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
                            </div>

                            <textarea
                                className="prompt-input"
                                rows="3"
                                value={config.prompt}
                                onChange={e => setConfig({ ...config, prompt: e.target.value })}
                            />

                            <div style={{ display: 'flex', gap: '10px', alignItems: 'center', fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-secondary)' }}>
                                <span>Seed:</span>
                                <input
                                    type="number"
                                    value={config.seed}
                                    onChange={e => setConfig({ ...config, seed: parseInt(e.target.value || 42, 10) })}
                                    style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)', padding: '4px 8px', borderRadius: '6px', width: '70px', fontFamily: 'var(--font-mono)' }}
                                />
                                <span>Steps:</span>
                                <input
                                    type="number"
                                    value={config.steps}
                                    min="15" max="35"
                                    onChange={e => setConfig({ ...config, steps: parseInt(e.target.value || 22, 10) })}
                                    style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)', padding: '4px 8px', borderRadius: '6px', width: '60px', fontFamily: 'var(--font-mono)' }}
                                />
                                <label style={{ display: 'flex', alignItems: 'center', gap: '5px', cursor: 'pointer', marginLeft: 'auto' }}>
                                    <input
                                        type="checkbox"
                                        checked={config.freeu}
                                        onChange={e => setConfig({ ...config, freeu: e.target.checked })}
                                    />
                                    <span>FreeU Boost</span>
                                </label>
                            </div>
                        </div>

                        {/* STAGE 3: INTERACTIVE U-NET BLOCK ROUTING NODES */}
                        <div className="stage-col">
                            <span className="stage-label">3. U-Net Block Routing</span>

                            <div className={`node-box ${config.down > 0.6 ? 'emerald' : ''}`} id="node-down">
                                <div className="node-head">
                                    <span>down_blocks (Structure)</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>λ={config.down.toFixed(2)}</span>
                                </div>
                                <input
                                    type="range" min="0" max="1.5" step="0.05"
                                    value={config.down}
                                    onChange={e => setConfig({ ...config, down: parseFloat(e.target.value) })}
                                />
                            </div>

                            <div className={`node-box ${config.mid > 0.6 ? 'emerald' : ''}`} id="node-mid">
                                <div className="node-head">
                                    <span>mid_block (Pose)</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>λ={config.mid.toFixed(2)}</span>
                                </div>
                                <input
                                    type="range" min="0" max="1.5" step="0.05"
                                    value={config.mid}
                                    onChange={e => setConfig({ ...config, mid: parseFloat(e.target.value) })}
                                />
                            </div>

                            <div className={`node-box ${config.up > 0.6 ? 'emerald' : ''}`} id="node-up">
                                <div className="node-head">
                                    <span>up_blocks (Ghibli Style)</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>λ={config.up.toFixed(2)}</span>
                                </div>
                                <input
                                    type="range" min="0" max="1.5" step="0.05"
                                    value={config.up}
                                    onChange={e => setConfig({ ...config, up: parseFloat(e.target.value) })}
                                />
                            </div>
                        </div>

                        {/* STAGE 4: LIVE REACTIVE SPECTRAL TELEMETRY & EXECUTE */}
                        <div className="stage-col" id="node-telemetry">
                            <span className="stage-label">4. Live Spectral Norm ||ΔW||_F</span>

                            <div className="node-box emerald" style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
                                <div className="norm-bar-row">
                                    <div className="norm-bar-lbl">
                                        <span>Encoder (48 L)</span>
                                        <span>{liveR16Down}</span>
                                    </div>
                                    <div className="norm-track">
                                        <div className="norm-fill" style={{ width: `${Math.min(100, parseFloat(liveR16Down) * 110)}%` }} />
                                    </div>
                                </div>

                                <div className="norm-bar-row">
                                    <div className="norm-bar-lbl">
                                        <span>Bottleneck (8 L)</span>
                                        <span>{liveR16Mid}</span>
                                    </div>
                                    <div className="norm-track">
                                        <div className="norm-fill" style={{ width: `${Math.min(100, parseFloat(liveR16Mid) * 110)}%` }} />
                                    </div>
                                </div>

                                <div className="norm-bar-row">
                                    <div className="norm-bar-lbl">
                                        <span>Decoder (72 L)</span>
                                        <span style={{ color: 'var(--emerald-bright)' }}>{liveR16Up}</span>
                                    </div>
                                    <div className="norm-track">
                                        <div className="norm-fill" style={{ width: `${Math.min(100, parseFloat(liveR16Up) * 110)}%` }} />
                                    </div>
                                </div>

                                <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--text-secondary)', marginTop: '4px', paddingTop: '6px', borderTop: '1px solid var(--border-subtle)' }}>
                                    <span>R4 Mean: {liveMeanNormR4}</span>
                                    <span style={{ color: 'var(--emerald-bright)' }}>R16 Mean: {liveMeanNormR16}</span>
                                </div>
                            </div>

                            <button className="btn-run" disabled={running} onClick={runAblation}>
                                {running ? '⚡ Running M4 MPS Pipeline...' : '▶ Run 3-Way Ablation'}
                            </button>
                        </div>
                    </div>
                </section>

                {/* ========================================================= */}
                {/* OUTPUT HEADER & IMAGE / HEATMAP SWITCH                    */}
                {/* ========================================================= */}
                <div className="section-bar">
                    <span className="section-title">
                        Live 3-Way Ablation Matrix · Routing ({config.down.toFixed(2)}, {config.mid.toFixed(2)}, {config.up.toFixed(2)}) · Seed {config.seed}
                    </span>

                    <div className="nav-pills">
                        <button
                            className={`nav-pill ${!showHeatmaps ? 'active' : ''}`}
                            onClick={() => setShowHeatmaps(false)}
                        >
                            Synthesized Frames
                        </button>
                        <button
                            className={`nav-pill ${showHeatmaps ? 'active' : ''}`}
                            onClick={() => setShowHeatmaps(true)}
                        >
                            Residual Heatmaps |Δ|
                        </button>
                    </div>
                </div>

                {/* ========================================================= */}
                {/* 3 SPACIOUS COMPARISON CARDS                               */}
                {/* ========================================================= */}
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
                                <span className="metric-lbl">LIVE ||ΔW||_F</span>
                                <span className="metric-val">{liveMeanNormR4}</span>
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
                                <span className="metric-lbl">LIVE ||ΔW||_F</span>
                                <span className="metric-val">{liveMeanNormR16}</span>
                            </div>
                        </div>
                    </div>
                </section>
            </main>
        </div>
    );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
