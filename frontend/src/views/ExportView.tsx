import { useEffect, useState } from 'react'
import { Activity, AlertTriangle, BarChart3, Check, Download, FolderCheck, Info, Layers, PackageOpen, ShieldCheck, Sparkles } from 'lucide-react'
import { api, episodeLabel, formatTotalDuration, post, STATUS_LABELS } from '../api'
import type { CorpusAnalytics, ExportRecord, StudioViewProps } from '../types'

interface Preset {
  id: string
  title: string
  subtitle: string
  rate: string
  channels: string
  bitDepth: string
}

const PRESETS: Preset[] = [
  {
    id: 'gptsovits',
    title: 'GPT-SoVITS / Fish Speech 推荐',
    subtitle: '32 kHz · Mono 单声道 · 16-bit PCM',
    rate: '32000',
    channels: '1',
    bitDepth: '16',
  },
  {
    id: 'vits44k',
    title: 'Bert-VITS2 / RVC 标准',
    subtitle: '44.1 kHz · Mono 单声道 · 16-bit PCM',
    rate: '44100',
    channels: '1',
    bitDepth: '16',
  },
  {
    id: 'master48k',
    title: '48kHz 通用高保真母带',
    subtitle: '48 kHz · Mono 单声道 · 24-bit PCM',
    rate: '48000',
    channels: '1',
    bitDepth: '24',
  },
  {
    id: 'lossless',
    title: 'BDRip 原采样率无损直出',
    subtitle: 'Original 采样率/声道 · 24-bit PCM',
    rate: 'original',
    channels: 'original',
    bitDepth: '24',
  },
]

export default function ExportView({
  health,
  settings,
  tick,
  refresh,
  notify,
  navigate,
}: StudioViewProps) {
  const [records, setRecords] = useState<ExportRecord[]>([])
  const [analytics, setAnalytics] = useState<CorpusAnalytics | null>(null)
  const [presetId, setPresetId] = useState('gptsovits')
  const [rate, setRate] = useState('32000')
  const [channels, setChannels] = useState('1')
  const [bitDepth, setBitDepth] = useState('16')
  const [audioOnly, setAudioOnly] = useState(false)
  const [includePurified, setIncludePurified] = useState(true)
  const [speakerName, setSpeakerName] = useState('shionji_yuko')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    Promise.all([api<ExportRecord[]>('/exports'), api<CorpusAnalytics>('/exports/analytics')])
      .then(([recs, ana]) => {
        setRecords(recs)
        setAnalytics(ana)
      })
      .catch((e) => notify(e.message))
  }, [tick, notify])

  function applyPreset(p: Preset) {
    setPresetId(p.id)
    setRate(p.rate)
    setChannels(p.channels)
    setBitDepth(p.bitDepth)
  }

  async function buildSnapshot() {
    setBusy(true)
    try {
      await post('/exports', {
        options: {
          sample_rate: rate === 'original' ? 'original' : Number(rate),
          channels: channels === 'original' ? 'original' : 1,
          bit_depth: Number(bitDepth),
          audio_only: audioOnly,
          include_purified: includePurified,
          speaker_name: speakerName.trim() || 'shionji_yuko',
        },
      })
      refresh()
      notify('已冻结快照并同步生成 GPT-SoVITS / Style-Bert-VITS2 原生训练包')
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const kept = health?.counts.kept ?? 0
  const keptSec = health?.counts.kept_duration ?? 0
  const confirmed = health?.counts.confirmed_texts ?? 0

  return (
    <div className="p-4 lg:p-6 max-w-[1520px] mx-auto flex flex-col gap-5">
      {/* 顶部储量仪表盘 */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
        <div className="studio-panel p-4 flex flex-col gap-1">
          <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>当前已保留干声条数</span>
          <div className="text-2xl font-semibold tabular" style={{ color: 'var(--keep)' }}>
            {kept} <span className="text-xs font-normal" style={{ color: 'var(--text-muted)' }}>句</span>
          </div>
          {analytics && kept > 0 && (
            <span className="text-[11px] tabular" style={{ color: 'var(--text-muted)' }}>
              纯天然干声 {analytics.kept.natural_count ?? kept} 句 · AI 提纯 {analytics.kept.purified_count ?? 0} 句
            </span>
          )}
        </div>
        <div className="studio-panel p-4 flex flex-col gap-1">
          <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>已保留有效净时长</span>
          <div className="text-2xl font-semibold tabular" style={{ color: 'var(--accent-ink)' }}>
            {formatTotalDuration(keptSec)}
          </div>
          <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
            少样本 TTS 建议 5–15 分钟高纯度干声；全量微调建议 30 分钟以上
          </span>
        </div>
        <div className="studio-panel p-4 flex flex-col gap-1">
          <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>台词人工逐字确认率</span>
          <div className="text-2xl font-semibold tabular">
            {kept > 0 ? `${Math.round((confirmed / kept) * 100)}%` : '0%'}{' '}
            <span className="text-xs font-normal" style={{ color: 'var(--text-muted)' }}>
              ({confirmed} / {kept})
            </span>
          </div>
          <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
            未逐字确认的 Whisper/字幕草稿同样允许导出并标记状态
          </span>
        </div>
      </div>

      {/* 待审库高潜干声雷达提示 */}
      {analytics && (analytics.potential.high_conf_count > 0 || analytics.potential.unprocessed_episodes > 0) && (
        <div
          className="studio-panel p-4 flex flex-wrap items-center justify-between gap-3"
          style={{ borderColor: 'var(--accent-border)' }}
        >
          <div className="flex items-center gap-3 min-w-0">
            <div
              className="w-9 h-9 rounded-xl grid place-items-center shrink-0"
              style={{ background: 'var(--accent-soft)', color: 'var(--accent-ink)' }}
            >
              <Activity size={18} />
            </div>
            <div className="text-xs">
              <div className="font-semibold text-sm">
                待审库高潜干声雷达：已发现{' '}
                <span className="tabular" style={{ color: 'var(--keep)' }}>
                  {analytics.potential.high_conf_count}
                </span>{' '}
                句声纹 ≥ 0.70 候选（累计 {formatTotalDuration(analytics.potential.high_conf_duration)}）
              </div>
              <div className="mt-0.5" style={{ color: 'var(--text-secondary)' }}>
                其中 1.5–10s 黄金句长 <strong>{analytics.potential.sweet_spot_count}</strong> 句（
                {formatTotalDuration(analytics.potential.sweet_spot_duration)}）
                {analytics.potential.unprocessed_episodes > 0 &&
                  ` · 另有 ${analytics.potential.unprocessed_episodes} 集已导入番剧尚未启动切分`}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {analytics.potential.unprocessed_episodes > 0 && (
              <button className="s-btn s-btn-secondary s-btn-xs" onClick={() => navigate('episodes')}>
                去切分剩余 {analytics.potential.unprocessed_episodes} 集
              </button>
            )}
            {analytics.potential.high_conf_count > 0 && (
              <button
                className="s-btn s-btn-primary s-btn-xs"
                onClick={() => {
                  sessionStorage.setItem('yuko_preset_filter', 'high_conf')
                  navigate('audition')
                }}
              >
                <Sparkles size={12} /> 一键直达高潜池听审 →
              </button>
            )}
          </div>
        </div>
      )}

      {/* 语料声学健康度与韵律结构体检 */}
      {analytics && (
        <section className="studio-panel p-5 flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BarChart3 size={17} style={{ color: 'var(--accent)' }} />
              <h2 className="font-semibold text-sm">训练语料声学结构与防泄露体检</h2>
            </div>
            {analytics.kept.count > 0 && (
              <span className="text-xs tabular" style={{ color: 'var(--text-secondary)' }}>
                平均句长 {analytics.kept.avg_duration}s · 平均语速 {analytics.kept.prosody.avg_chars_per_sec} 字/秒
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            {/* 左侧：5 档句长分布 */}
            <div className="studio-subpanel p-3.5 flex flex-col gap-2.5">
              <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                保留池句长分布（理想 TTS 训练集主力应在 1.5s–10s）
              </span>
              {analytics.kept.duration_buckets.map((b) => {
                const maxCount = Math.max(1, ...analytics.kept.duration_buckets.map((x) => x.count))
                const pct = analytics.kept.count > 0 ? Math.round((b.count / maxCount) * 100) : 0
                return (
                  <div key={b.key} className="grid grid-cols-[120px_1fr_92px] items-center gap-2.5">
                    <span className="truncate" style={{ color: 'var(--text-secondary)' }}>
                      {b.label}
                    </span>
                    <div className="h-2 rounded-full overflow-hidden" style={{ background: 'var(--bg-sunken)' }}>
                      <div
                        className="h-full transition-all"
                        style={{
                          width: `${pct}%`,
                          background: b.key === 'very_short' || b.key === 'very_long' ? 'var(--amber)' : 'var(--accent)',
                        }}
                      />
                    </div>
                    <span className="tabular text-right" style={{ color: 'var(--text-muted)' }}>
                      {b.count} 句 · {b.duration.toFixed(0)}s
                    </span>
                  </div>
                )
              })}
            </div>

            {/* 右侧：日语韵律平衡 + 分集防泄露切分预览 + 智能诊断建议 */}
            <div className="studio-subpanel p-3.5 flex flex-col justify-between gap-3">
              <div className="flex flex-col gap-2">
                <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>
                  日语语气韵律覆盖 & 整集防泄露切分预览
                </span>
                <div className="flex flex-wrap gap-1.5">
                  <span className="pill tabular">陈述句 {analytics.kept.prosody.statements}</span>
                  <span className="pill pill-accent tabular">疑问语气 (？) {analytics.kept.prosody.questions}</span>
                  <span className="pill pill-keep tabular">感叹情绪 (！) {analytics.kept.prosody.exclamations}</span>
                  {analytics.kept.overlap_count > 0 && (
                    <span className="pill pill-amber tabular">含背景干扰标记 {analytics.kept.overlap_count}</span>
                  )}
                </div>

                {analytics.kept.episode_splits.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {analytics.kept.episode_splits.map((ep) => (
                      <span
                        key={ep.episode_id}
                        className={`pill tabular ${ep.split === 'validation' ? 'pill-amber' : 'pill-keep'}`}
                        title={`${ep.name} · ${ep.duration}s`}
                      >
                        {episodeLabel(ep.name)} · {ep.count}句 [{ep.split === 'validation' ? 'VAL' : 'TRAIN'}]
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="flex flex-col gap-1.5 pt-2 border-t" style={{ borderColor: 'var(--border)' }}>
                {analytics.kept.advisories.map((adv, idx) => (
                  <div key={idx} className="flex items-start gap-1.5 leading-relaxed">
                    {adv.level === 'keep' ? (
                      <Check size={13} className="shrink-0 mt-0.5" style={{ color: 'var(--keep)' }} />
                    ) : adv.level === 'amber' ? (
                      <AlertTriangle size={13} className="shrink-0 mt-0.5" style={{ color: 'var(--amber)' }} />
                    ) : (
                      <Info size={13} className="shrink-0 mt-0.5" style={{ color: 'var(--accent)' }} />
                    )}
                    <span style={{ color: 'var(--text-secondary)' }}>{adv.text}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-[1fr_360px] gap-5 items-start">
        {/* 导出配置主面板 */}
        <section className="studio-panel p-5 flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <Layers size={19} style={{ color: 'var(--accent)' }} />
              <div>
                <h2 className="font-semibold text-base">Step 03 · 冻结快照并封装训练数据集</h2>
                <p className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                  直接从原采样率浮点母版重采样输出 WAV + metadata.csv + manifest.jsonl，后续继续修剪不影响历史快照。
                </p>
              </div>
            </div>
          </div>

          {/* 下游训练目标预设卡 */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {PRESETS.map((p) => {
              const active = presetId === p.id
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => applyPreset(p)}
                  className="text-left p-3 rounded-lg border transition flex flex-col gap-0.5"
                  style={{
                    background: active ? 'var(--accent-soft)' : 'var(--bg-elevated)',
                    borderColor: active ? 'var(--accent-border)' : 'var(--border)',
                  }}
                >
                  <div className="flex items-center justify-between text-xs font-semibold">
                    <span>{p.title}</span>
                    {active && <Sparkles size={13} style={{ color: 'var(--accent-ink)' }} />}
                  </div>
                  <span className="text-[11px] tabular" style={{ color: 'var(--text-secondary)' }}>
                    {p.subtitle}
                  </span>
                </button>
              )
            })}
          </div>

          {/* 详细音频规格微调 */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs pt-1">
            <label className="flex flex-col gap-1">
              <span style={{ color: 'var(--text-secondary)' }}>采样率</span>
              <select
                value={rate}
                onChange={(e) => {
                  setRate(e.target.value)
                  setPresetId('custom')
                }}
              >
                <option value="48000">48,000 Hz</option>
                <option value="44100">44,100 Hz</option>
                <option value="32000">32,000 Hz</option>
                <option value="24000">24,000 Hz</option>
                <option value="original">Original 原片采样率</option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span style={{ color: 'var(--text-secondary)' }}>声道布局</span>
              <select
                value={channels}
                onChange={(e) => {
                  setChannels(e.target.value)
                  setPresetId('custom')
                }}
              >
                <option value="1">Mono 单声道 (1ch)</option>
                <option value="original">Original 原片声道</option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span style={{ color: 'var(--text-secondary)' }}>量化位深</span>
              <select
                value={bitDepth}
                onChange={(e) => {
                  setBitDepth(e.target.value)
                  setPresetId('custom')
                }}
              >
                <option value="16">16-bit Signed PCM</option>
                <option value="24">24-bit Signed PCM</option>
              </select>
            </label>
          </div>

          {/* 角色标识与纯净度分流选项 */}
          <div className="grid grid-cols-1 sm:grid-cols-[220px_1fr] gap-3 items-end text-xs pt-1">
            <label className="flex flex-col gap-1">
              <span style={{ color: 'var(--text-secondary)' }}>训练角色英文标识 (Speaker ID)</span>
              <input
                value={speakerName}
                onChange={(e) => setSpeakerName(e.target.value)}
                placeholder="shionji_yuko"
                className="tabular"
              />
            </label>

            <div className="flex flex-col gap-1.5 pb-1">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includePurified}
                  onChange={(e) => setIncludePurified(e.target.checked)}
                />
                <span>
                  包含经 AI 提纯（去伴奏/去底噪）的干声样本
                  <span style={{ color: 'var(--text-muted)' }}>（取消勾选则仅导出 100% 纯天然未处理干声）</span>
                </span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={audioOnly} onChange={(e) => setAudioOnly(e.target.checked)} />
                <span>纯声学模式（允许导出无日语台词片段，此时不生成 TTS 文本列表）</span>
              </label>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t" style={{ borderColor: 'var(--border)' }}>
            <span className="text-xs tabular" style={{ color: 'var(--text-muted)' }}>
              落盘目录：{settings?.exports_directory}
            </span>
            <div className="flex items-center gap-2">
              {kept === 0 && (
                <button className="s-btn s-btn-secondary" onClick={() => navigate('audition')}>
                  先去听审台保留样本
                </button>
              )}
              <button className="s-btn s-btn-primary" disabled={busy || kept === 0} onClick={buildSnapshot}>
                <PackageOpen size={15} /> {busy ? '正在冻结快照…' : `导出当前 ${kept} 条保留样本`}
              </button>
            </div>
          </div>
        </section>

        {/* 右侧防泄露契约说明 */}
        <aside className="studio-panel p-4 flex flex-col gap-3 text-xs" style={{ color: 'var(--text-secondary)' }}>
          <div className="flex items-center gap-2 font-semibold text-sm" style={{ color: 'var(--text)' }}>
            <ShieldCheck size={18} style={{ color: 'var(--keep)' }} />
            数据集纯净度保证
          </div>
          <div className="flex flex-col gap-2">
            <p className="flex items-start gap-1.5">
              <Check size={14} className="shrink-0 mt-0.5" style={{ color: 'var(--keep)' }} />
              <span><strong>参考音频严格隔离</strong>：Step 01 中的 39 段参考干声仅作声纹排序锚点，绝不自动混入训练导出。</span>
            </p>
            <p className="flex items-start gap-1.5">
              <Check size={14} className="shrink-0 mt-0.5" style={{ color: 'var(--keep)' }} />
              <span><strong>解码级 PCM 去重</strong>：计算最终整数波形的 SHA-256，多次切分产生的完全相同样本自动合并并记录别名溯源。</span>
            </p>
            <p className="flex items-start gap-1.5">
              <Check size={14} className="shrink-0 mt-0.5" style={{ color: 'var(--keep)' }} />
              <span><strong>整集分组防泄露划分</strong>：按固定种子 42 以“整集 + 确认重复组”为单位做 90% / 10% 切分，避免同集相同 BGM 混响泄露进验证集。</span>
            </p>
          </div>
        </aside>
      </div>

      {/* 导出快照记录 */}
      <section className="flex flex-col gap-3">
        <h3 className="font-semibold text-sm flex items-center gap-2">
          <FolderCheck size={16} style={{ color: 'var(--accent)' }} />
          已生成的不可变快照
          <span className="pill tabular">{records.length}</span>
        </h3>

        {records.length === 0 ? (
          <div className="studio-panel py-12 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
            尚无导出快照记录。
          </div>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3.5">
            {records.map((rec) => (
              <div key={rec.id} className="studio-panel p-4 flex flex-col gap-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="font-semibold text-sm tabular">snapshot-{rec.id.slice(0, 10)}</div>
                    <div className="text-[11px] tabular" style={{ color: 'var(--text-muted)' }}>
                      {new Date(rec.created_at).toLocaleString('zh-CN')} · {rec.options.sample_rate}Hz / {rec.options.bit_depth}-bit
                    </div>
                  </div>
                  <span
                    className={`pill ${rec.status === 'completed' ? 'pill-keep' : rec.status === 'failed' ? 'pill-crimson' : 'pill-amber'}`}
                  >
                    {STATUS_LABELS[rec.status] || rec.status}
                  </span>
                </div>

                {rec.report?.counts && (
                  <div className="grid grid-cols-4 gap-2 text-xs">
                    <div className="studio-subpanel px-2.5 py-1.5 flex justify-between">
                      <span style={{ color: 'var(--text-secondary)' }}>导出</span>
                      <strong className="tabular" style={{ color: 'var(--keep)' }}>{rec.report.counts.exported}</strong>
                    </div>
                    <div className="studio-subpanel px-2.5 py-1.5 flex justify-between">
                      <span style={{ color: 'var(--text-secondary)' }}>训/验</span>
                      <strong className="tabular">{rec.report.counts.train}/{rec.report.counts.validation}</strong>
                    </div>
                    <div className="studio-subpanel px-2.5 py-1.5 flex justify-between">
                      <span style={{ color: 'var(--text-secondary)' }}>去重</span>
                      <strong className="tabular">{rec.report.counts.merged}</strong>
                    </div>
                    <div className="studio-subpanel px-2.5 py-1.5 flex justify-between">
                      <span style={{ color: 'var(--text-secondary)' }}>排除</span>
                      <strong className="tabular">{rec.report.counts.excluded}</strong>
                    </div>
                  </div>
                )}

                {rec.directory && (
                  <div className="studio-subpanel px-2.5 py-1.5 text-[11px] tabular truncate" style={{ color: 'var(--text-secondary)' }}>
                    {rec.directory}
                  </div>
                )}

                {rec.status === 'completed' && (
                  <div className="flex flex-wrap gap-1.5">
                    {[
                      ['gptsovits_all.list', 'GPT-SoVITS 标注'],
                      ['gptsovits_local_abs.list', 'GPT-SoVITS 本机绝对路径'],
                      [`sbv2/${rec.options.speaker_name || 'shionji_yuko'}/esd.list`, 'Style-Bert-VITS2 esd.list'],
                      ['metadata.csv', 'metadata.csv'],
                      ['manifest.jsonl', 'manifest.jsonl'],
                      ['report.md', 'report.md'],
                    ].map(([file, label]) => (
                      <a
                        key={file}
                        href={`/api/v1/exports/${rec.id}/files/${file}`}
                        download
                        className="s-btn s-btn-secondary s-btn-xs"
                      >
                        <Download size={11} /> {label}
                      </a>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}
