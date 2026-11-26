import { useCallback, useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  Cpu,
  Download,
  LoaderCircle,
  MicVocal,
  PowerOff,
  RefreshCw,
  Sliders,
  Sparkles,
  Trash2,
  Volume2,
  WandSparkles,
} from 'lucide-react'
import { api, del, post } from '../api'

interface TtsModelItem {
  id: string
  name: string
  speaker: string
  version: string
  engine?: string
  styles: string[]
  size_mb: number
  rel_path: string
}

interface BaselineSample {
  file: string
  text: string
  duration_sec: number
  speaker_similarity?: number | null
  whisper_asr?: string | null
  audio_url: string
}

interface TtsStatus {
  ready: boolean
  venv_ready: boolean
  bert_ready: boolean
  worker_alive: boolean
  worker_gpu: string | null
  models: TtsModelItem[]
  history?: SynthResult[]
  baseline_samples: BaselineSample[]
}

interface SynthResult {
  id: string
  filename: string
  audio_url: string
  model_name: string
  speaker: string
  text: string
  sample_rate: number
  duration_sec: number
  infer_ms: number
  device: string
  gpu?: string | null
  speaker_similarity?: number | null
  created_at?: string
}

const PRESET_PROMPTS: Array<{ label: string; text: string; assist?: string }> = [
  {
    label: '尼特侦探自我介绍',
    text: '私はアリス。ニート探偵だよ。よろしくね、ナルミ。',
  },
  {
    label: '傲娇敲门吐槽',
    text: 'ちょっと！ノックもしないで勝手に部屋に入ってこないでって言ってるでしょ！',
    assist: '少し怒ったような強い口調で話す',
  },
  {
    label: 'Dr Pepper 与葱花拉面',
    text: 'ドクターペッパーとネギ抜きラーメン、ちゃんと冷めないうちに持ってきてくれた？',
  },
  {
    label: '推理真相揭晓',
    text: 'ふぅん、そういうことだったんだ。やっとすべてのパズルのピースが揃ったよ。',
    assist: '落ち着いた冷静な声で話す',
  },
  {
    label: '死者代言人信条',
    text: '死者には代弁者が必要なんだ。真実を語るのが探偵の役目だからね。',
  },
  {
    label: '轻快撒娇讨饮料',
    text: 'ねえナルミ、冷蔵庫のドクターペッパーもう一本取ってくれたら、ヒントをあげてもいいよ。',
    assist: '少し嬉しそうに優しい声で話す',
  },
]

export default function TtsPlaygroundView({
  notify,
}: {
  notify: (msg: string) => void
}) {
  const [status, setStatus] = useState<TtsStatus | null>(null)
  const [loadingStatus, setLoadingStatus] = useState(true)
  const [selectedModelId, setSelectedModelId] = useState<string>('')
  const [text, setText] = useState(() => {
    const draft = sessionStorage.getItem('yuko_tts_draft')
    if (draft) {
      sessionStorage.removeItem('yuko_tts_draft')
      return draft
    }
    return PRESET_PROMPTS[0].text
  })
  const [style, setStyle] = useState('Neutral')
  const [styleWeight, setStyleWeight] = useState(1.0)
  const [speed, setSpeed] = useState(1.0)
  const [sdpRatio, setSdpRatio] = useState(0.2)
  const [noise, setNoise] = useState(0.6)
  const [noiseW, setNoiseW] = useState(0.8)
  const [pitchScale, setPitchScale] = useState(1.0)
  const [intonationScale, setIntonationScale] = useState(1.0)
  const [assistText, setAssistText] = useState('')
  const [assistWeight, setAssistWeight] = useState(0.7)
  const [evalSim, setEvalSim] = useState(true)
  const [autoPlay, setAutoPlay] = useState(true)

  const [synthesizing, setSynthesizing] = useState(false)
  const [history, setHistory] = useState<SynthResult[]>([])
  const latestAudioRef = useRef<HTMLAudioElement | null>(null)

  const fetchStatus = useCallback(async () => {
    setLoadingStatus(true)
    try {
      const st = await api<TtsStatus>('/tts/status')
      setStatus(st)
      if (st.history) setHistory(st.history)
      if (st.models.length > 0) {
        setSelectedModelId((prev) => (st.models.some((m) => m.id === prev) ? prev : st.models[0].id))
      }
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setLoadingStatus(false)
    }
  }, [notify])

  useEffect(() => {
    fetchStatus()
  }, [fetchStatus])

  const activeModel = status?.models.find((m) => m.id === selectedModelId) || status?.models[0] || null

  useEffect(() => {
    if (activeModel && activeModel.styles.length > 0 && !activeModel.styles.includes(style)) {
      setStyle(activeModel.styles[0])
    }
  }, [activeModel, style])

  async function handleSynthesize() {
    if (!text.trim() || synthesizing) return
    setSynthesizing(true)
    try {
      const res = await post<SynthResult>('/tts/synthesize', {
        text: text.trim(),
        model_id: activeModel?.id ?? null,
        style,
        style_weight: styleWeight,
        speed,
        sdp_ratio: sdpRatio,
        noise,
        noise_w: noiseW,
        pitch_scale: pitchScale,
        intonation_scale: intonationScale,
        assist_text: assistText.trim(),
        assist_text_weight: assistWeight,
        evaluate_similarity: evalSim,
      })
      setHistory((prev) => [res, ...prev.filter((x) => x.id !== res.id)])
      const st = await api<TtsStatus>('/tts/status')
      setStatus(st)
      if (autoPlay) {
        window.setTimeout(() => {
          latestAudioRef.current?.play().catch(() => {})
        }, 80)
      }
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setSynthesizing(false)
    }
  }

  async function handleUnload() {
    try {
      const st = await post<TtsStatus>('/tts/unload', {})
      setStatus(st)
      notify('已释放 Style-Bert-VITS2 推理子进程与显存')
    } catch (e) {
      notify((e as Error).message)
    }
  }

  return (
    <div className="max-w-[1600px] mx-auto p-4 lg:p-6 flex flex-col gap-5">
      {/* 顶部引擎状态横幅 */}
      <div className="studio-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div
            className="w-10 h-10 rounded-xl grid place-items-center shrink-0"
            style={{ background: 'var(--accent-soft)', color: 'var(--accent-ink)' }}
          >
            <MicVocal size={20} />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="font-semibold text-base">Style-Bert-VITS2 本机实时试音台</h2>
              {status?.ready ? (
                <span className="s-badge s-badge-keep">
                  <CheckCircle2 size={11} /> 本地 GPU 推理就绪
                </span>
              ) : (
                <span className="s-badge s-badge-amber">
                  <LoaderCircle size={11} className={loadingStatus ? 'spin' : ''} />
                  {loadingStatus ? '检测环境中…' : '正在初始化或缺少模型'}
                </span>
              )}
              {status?.worker_alive && (
                <span className="s-badge s-badge-accent tabular">
                  <Cpu size={11} /> 常驻热显存 ({status.worker_gpu || 'CUDA'}) · 5min 空闲自动卸载
                </span>
              )}
            </div>
            <p className="text-xs mt-0.5 truncate" style={{ color: 'var(--text-secondary)' }}>
              独立 <code className="px-1 rounded">.venv-sbv2</code> 沙箱隔离推理，支持日语 DeBERTa 语义重音控制与实时角色声纹相似度盲测。
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button onClick={fetchStatus} className="s-btn s-btn-secondary s-btn-sm" title="刷新模型列表与状态">
            <RefreshCw size={13} />
            <span>刷新模型</span>
          </button>
          {status?.worker_alive && (
            <button onClick={handleUnload} className="s-btn s-btn-secondary s-btn-sm" title="立即卸载 TTS 模型释放显存">
              <PowerOff size={13} />
              <span>释放显存</span>
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* 左侧：合成控制台 */}
        <div className="lg:col-span-6 flex flex-col gap-4">
          <div className="studio-panel p-5 flex flex-col gap-4">
            {/* 模型选择 */}
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium flex items-center justify-between" style={{ color: 'var(--text-secondary)' }}>
                <span>微调模型权重 (.safetensors)</span>
                {activeModel && (
                  <span className="tabular text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    {activeModel.version} · {activeModel.size_mb} MB
                  </span>
                )}
              </label>
              <select
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                className="s-input text-xs"
                disabled={!status?.models.length}
              >
                {status?.models.length ? (
                  status.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.speaker} / {m.name} ({m.rel_path})
                    </option>
                  ))
                ) : (
                  <option value="">暂未发现 runs/ 下的 .safetensors 模型</option>
                )}
              </select>
            </div>

            {/* 角色预设快捷词条 */}
            <div className="flex flex-col gap-1.5">
              <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                一键填入紫苑寺有子（爱丽丝）测试台词
              </span>
              <div className="flex flex-wrap gap-1.5">
                {PRESET_PROMPTS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => {
                      setText(p.text)
                      setAssistText(p.assist || '')
                    }}
                    className="px-2.5 py-1 text-xs rounded-lg transition border"
                    style={{
                      background: text === p.text ? 'var(--accent-soft)' : 'var(--bg-sunken)',
                      color: text === p.text ? 'var(--accent-ink)' : 'var(--text-secondary)',
                      borderColor: text === p.text ? 'var(--accent-border)' : 'var(--border)',
                    }}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {/* 日语合成文本输入 */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <label className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                  日语合成台词（支持多行自动断句）
                </label>
                <span className="tabular text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  {text.length} / 500 · 按 Ctrl + Enter 立即合成
                </span>
              </div>
              <textarea
                rows={4}
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                    e.preventDefault()
                    handleSynthesize()
                  }
                }}
                placeholder="输入要让紫苑寺有子朗读的日语台词…"
                className="s-input text-sm leading-relaxed resize-y"
              />
            </div>

            {/* DeBERTa 情感辅助描述 */}
            <div className="studio-subpanel p-3.5 flex flex-col gap-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium flex items-center gap-1.5">
                  <Sparkles size={13} style={{ color: 'var(--accent)' }} />
                  情绪/语气辅助提示（Assist Text · 可选）
                </span>
                <span className="tabular text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  权重 {assistWeight.toFixed(2)}
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 items-center">
                <input
                  type="text"
                  value={assistText}
                  onChange={(e) => setAssistText(e.target.value)}
                  placeholder="例：少し怒った口調で話す / 嬉しそうに笑う"
                  className="s-input text-xs sm:col-span-2"
                />
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={assistWeight}
                  onChange={(e) => setAssistWeight(Number(e.target.value))}
                  disabled={!assistText.trim()}
                />
              </div>
            </div>

            {/* 声学韵律精细滑块 */}
            <div className="studio-subpanel p-3.5 flex flex-col gap-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium flex items-center gap-1.5">
                  <Sliders size={13} style={{ color: 'var(--text-secondary)' }} />
                  语速与声学表现力参数
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setSpeed(1.0)
                    setSdpRatio(0.2)
                    setStyleWeight(1.0)
                    setNoise(0.6)
                    setNoiseW(0.8)
                    setPitchScale(1.0)
                    setIntonationScale(1.0)
                  }}
                  className="text-[11px] hover:underline"
                  style={{ color: 'var(--accent-ink)' }}
                >
                  恢复默认
                </button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                <label className="flex flex-col gap-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--text-secondary)' }}>语速倍率 (Speed)</span>
                    <span className="tabular font-medium">{speed.toFixed(2)}x</span>
                  </div>
                  <input
                    type="range"
                    min={0.7}
                    max={1.4}
                    step={0.05}
                    value={speed}
                    onChange={(e) => setSpeed(Number(e.target.value))}
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--text-secondary)' }}>抑扬缓急比 (SDP Ratio)</span>
                    <span className="tabular font-medium">{sdpRatio.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={sdpRatio}
                    onChange={(e) => setSdpRatio(Number(e.target.value))}
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--text-secondary)' }}>风格强度 (Style Weight)</span>
                    <span className="tabular font-medium">{styleWeight.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={3}
                    step={0.1}
                    value={styleWeight}
                    onChange={(e) => setStyleWeight(Number(e.target.value))}
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--text-secondary)' }}>采样随机度 (Noise / NoiseW)</span>
                    <span className="tabular font-medium">
                      {noise.toFixed(1)} / {noiseW.toFixed(1)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1.2}
                    step={0.05}
                    value={noise}
                    onChange={(e) => setNoise(Number(e.target.value))}
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--text-secondary)' }}>音高微调 (Pitch Scale)</span>
                    <span className="tabular font-medium">{pitchScale.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.85}
                    max={1.15}
                    step={0.01}
                    value={pitchScale}
                    onChange={(e) => setPitchScale(Number(e.target.value))}
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--text-secondary)' }}>语调起伏 (Intonation Scale)</span>
                    <span className="tabular font-medium">{intonationScale.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.6}
                    max={1.4}
                    step={0.05}
                    value={intonationScale}
                    onChange={(e) => setIntonationScale(Number(e.target.value))}
                  />
                </label>
              </div>
            </div>

            {/* 底部开关与合成主按钮 */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="flex items-center gap-4 text-xs" style={{ color: 'var(--text-secondary)' }}>
                <label className="flex items-center gap-1.5 cursor-pointer select-none">
                  <input type="checkbox" checked={autoPlay} onChange={(e) => setAutoPlay(e.target.checked)} />
                  <span>生成后自动播放</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer select-none">
                  <input type="checkbox" checked={evalSim} onChange={(e) => setEvalSim(e.target.checked)} />
                  <span>附带角色声纹相似度评测</span>
                </label>
              </div>

              <button
                type="button"
                onClick={handleSynthesize}
                disabled={synthesizing || !status?.ready || !text.trim()}
                className="s-btn s-btn-primary px-5 py-2.5 text-sm font-semibold"
              >
                {synthesizing ? (
                  <>
                    <LoaderCircle size={15} className="spin" />
                    <span>正在合成语音…</span>
                  </>
                ) : (
                  <>
                    <WandSparkles size={15} />
                    <span>立即合成试听 (Ctrl+Enter)</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {/* 右侧：即时生成试听带 + 训练基线样板 */}
        <div className="lg:col-span-6 flex flex-col gap-4">
          <div className="studio-panel p-5 flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-sm flex items-center gap-2">
                <Volume2 size={16} style={{ color: 'var(--accent)' }} />
                <span>实时合成记录</span>
                {history.length > 0 && (
                  <span className="s-badge s-badge-muted tabular">{history.length}</span>
                )}
              </h3>
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={async () => {
                    await del('/tts/history').catch(() => {})
                    setHistory([])
                  }}
                  className="text-xs hover:underline"
                  style={{ color: 'var(--text-muted)' }}
                >
                  清空记录
                </button>
              )}
            </div>

            {history.length === 0 ? (
              <div
                className="studio-subpanel p-8 text-center text-xs flex flex-col items-center gap-2"
                style={{ color: 'var(--text-muted)' }}
              >
                <MicVocal size={24} className="opacity-50" />
                <span>点击左侧“立即合成试听”生成新台词（首次冷启动约需 3–5 秒载入模型，热显存后续合成仅需约 150ms）</span>
              </div>
            ) : (
              <div className="flex flex-col gap-2.5 max-h-[460px] overflow-y-auto pr-1">
                {history.map((item, idx) => (
                  <div key={item.id} className="studio-subpanel p-3.5 flex flex-col gap-2">
                    <div className="flex items-center justify-between gap-2 flex-wrap text-[11px]">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="s-badge s-badge-accent tabular">{item.model_name}</span>
                        <span className="tabular" style={{ color: 'var(--text-muted)' }}>
                          {item.duration_sec.toFixed(2)}s · 推理 {item.infer_ms}ms
                        </span>
                        {item.speaker_similarity != null && (
                          <span className="s-badge s-badge-keep tabular">
                            原声相似度 {(item.speaker_similarity * 100).toFixed(1)}%
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="tabular" style={{ color: 'var(--text-muted)' }}>
                          {item.created_at}
                        </span>
                        <a
                          href={item.audio_url}
                          download={item.filename}
                          className="s-btn s-btn-ghost s-btn-xs"
                          title="下载无损 WAV"
                        >
                          <Download size={12} />
                          <span>WAV</span>
                        </a>
                        <button
                          type="button"
                          onClick={async () => {
                            await del(`/tts/history/${item.id}`).catch(() => {})
                            setHistory((prev) => prev.filter((x) => x.id !== item.id))
                          }}
                          className="s-btn s-btn-ghost s-btn-icon"
                          style={{ width: 22, height: 22 }}
                          title="删除此条记录"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>

                    <p className="text-xs leading-relaxed">{item.text}</p>

                    <audio
                      ref={idx === 0 ? latestAudioRef : undefined}
                      controls
                      preload="metadata"
                      src={item.audio_url}
                      className="w-full h-9"
                    />
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 预置云端微调基线 5 句盲测样本 */}
          {status?.baseline_samples && status.baseline_samples.length > 0 && (
            <div className="studio-panel p-5 flex flex-col gap-3">
              <div className="flex items-center justify-between">
                <h3 className="font-semibold text-sm">训练出炉基线试听样板（5 句盲测留档）</h3>
                <span className="text-[11px] tabular" style={{ color: 'var(--text-muted)' }}>
                  {status.models[0]?.name || '基线模型'} · V3 精修干声集
                </span>
              </div>
              <div className="flex flex-col gap-2.5">
                {status.baseline_samples.map((s) => (
                  <div key={s.file} className="studio-subpanel p-3 flex flex-col gap-1.5">
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="font-medium truncate">{s.text}</span>
                      {s.speaker_similarity != null && (
                        <span className="s-badge s-badge-keep tabular shrink-0">
                          声纹 {(s.speaker_similarity * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                    <audio controls preload="none" src={s.audio_url} className="w-full h-8" />
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
