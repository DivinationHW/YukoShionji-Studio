import { useEffect, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  AudioLines,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Fingerprint,
  HardDrive,
  LoaderCircle,
  Power,
  RefreshCw,
  Square,
  Trash2,
  X,
} from 'lucide-react'
import { api, KIND_LABELS, patch, post, STATUS_LABELS } from '../api'
import type { AppSettings, DeviceMode, Job, StudioViewProps } from '../types'

const PAGE_SIZE = 80

export default function SystemView({
  settings,
  tick,
  refresh,
  notify,
  navigate,
  onSettingsSaved,
}: StudioViewProps) {
  const [diag, setDiag] = useState<any>(null)
  const [deviceMode, setDeviceMode] = useState<DeviceMode>(settings?.device_mode || 'auto')
  const [batchSize, setBatchSize] = useState<1 | 4 | 8 | 16>(settings?.speaker_batch_size || 8)
  const [transcribeMinScore, setTranscribeMinScore] = useState<number>(settings?.transcribe_min_score ?? 0)

  const [jobs, setJobs] = useState<Job[]>([])
  const [totalJobs, setTotalJobs] = useState(0)
  const [summary, setSummary] = useState<Record<string, number>>({})
  const [jobFilter, setJobFilter] = useState<'active' | 'failed' | 'all'>('active')
  const [offset, setOffset] = useState(0)
  const [expandedId, setExpandedId] = useState('')

  const [resetOpen, setResetOpen] = useState(false)
  const [confirmWord, setConfirmWord] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (settings) {
      setDeviceMode(settings.device_mode)
      setBatchSize(settings.speaker_batch_size)
      setTranscribeMinScore(settings.transcribe_min_score ?? 0)
    }
  }, [settings])

  useEffect(() => {
    api('/settings/diagnostics').then(setDiag).catch(() => {})
  }, [])

  useEffect(() => {
    const q = jobFilter === 'all' ? '' : `&status=${jobFilter}`
    Promise.all([
      api<{ items: Job[]; total: number }>(`/jobs?limit=${PAGE_SIZE}&offset=${offset}${q}`),
      api<Record<string, number>>('/jobs/summary'),
    ])
      .then(([listRes, sumRes]) => {
        setJobs(listRes.items)
        setTotalJobs(listRes.total)
        setSummary(sumRes)
      })
      .catch((e) => notify(e.message))
  }, [tick, jobFilter, offset, notify])

  async function saveHardware() {
    setBusy(true)
    try {
      const next = await patch<AppSettings>('/settings', {
        device_mode: deviceMode,
        speaker_batch_size: batchSize,
        transcribe_min_score: transcribeMinScore,
      })
      onSettingsSaved(next)
      refresh()
      notify('本地推理引擎与动态转写调度策略已更新')
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function jobAct(id: string, verb: 'cancel' | 'retry', body: unknown = {}) {
    try {
      await post(`/jobs/${id}/${verb}`, body)
      refresh()
    } catch (e) {
      notify((e as Error).message)
    }
  }

  async function retryAllFailed() {
    setBusy(true)
    try {
      const res = await post<{ retried: number; skipped: number }>('/jobs/retry-failed', {})
      refresh()
      if (res.retried > 0) {
        setJobFilter('active')
        setOffset(0)
      }
      const parts: string[] = []
      if (res.retried > 0) parts.push(`已重新排队 ${res.retried} 个异常任务`)
      if (res.skipped > 0) parts.push(`已自动跳过 ${res.skipped} 个已有结果的过期记录`)
      notify(parts.length ? parts.join('，') : '当前没有可重试的异常任务')
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function doReset() {
    setBusy(true)
    try {
      await post('/system/reset', { confirm_text: confirmWord })
      setResetOpen(false)
      setConfirmWord('')
      refresh()
      navigate('episodes')
      notify('工作区数据库与临时缓存已重置；片源、参考干声、本地模型与已导出包完好无损')
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const statDone = (k: string) => summary[`${k}:completed`] || 0
  const statCancelled = (k: string) => summary[`${k}:cancelled`] || 0
  const statEffective = (k: string) =>
    (summary[`${k}:completed`] || 0) +
    (summary[`${k}:running`] || 0) +
    (summary[`${k}:queued`] || 0) +
    (summary[`${k}:failed`] || 0)
  const failedTotal = Object.entries(summary)
    .filter(([key]) => key.endsWith(':failed'))
    .reduce((s, [, n]) => s + n, 0)

  const gpu = diag?.gpu
  const vramUsedPct = gpu?.available && gpu.total_mb ? Math.round((gpu.used_mb / gpu.total_mb) * 100) : 0

  return (
    <div className="p-4 lg:p-6 max-w-[1600px] mx-auto flex flex-col gap-5">
      {/* 第一排：本机工作站遥测与推理策略 */}
      <div className="grid grid-cols-1 xl:grid-cols-[1fr_460px] gap-4 items-stretch">
        {/* 硬件与模型健康看板 */}
        <section className="studio-panel p-4 flex flex-col gap-3.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu size={18} style={{ color: 'var(--accent)' }} />
              <h2 className="font-semibold text-sm">本机算力与模型体检</h2>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                className="s-btn s-btn-secondary s-btn-xs"
                onClick={() =>
                  post<{ diagnostics: any }>('/system/release-vram', {})
                    .then((res) => {
                      setDiag(res.diagnostics)
                      notify('已卸载空闲中的 RoFormer、TTS、Whisper 与 VoxBlink2 常驻显存缓存')
                    })
                    .catch((e) => notify(e.message))
                }
                title="一键退出空闲常驻推理子进程并释放显卡显存"
              >
                <Power size={12} /> 释放空闲显存
              </button>
              <button
                className="s-btn s-btn-ghost s-btn-xs"
                onClick={() => api('/settings/diagnostics').then(setDiag).catch((e) => notify(e.message))}
              >
                <RefreshCw size={12} /> 刷新遥测
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <div className="studio-subpanel p-3 flex flex-col gap-1.5">
              <div className="flex justify-between" style={{ color: 'var(--text-secondary)' }}>
                <span>GPU 加速器</span>
                <span className={`pill text-[10px] py-0 ${gpu?.available ? 'pill-keep' : ''}`}>
                  {diag?.cuda_dlls_ready ? 'CUDA 12 就绪' : 'CPU 模式'}
                </span>
              </div>
              <strong className="truncate text-xs">{gpu?.available ? gpu.name : '正在读取硬件信息…'}</strong>
              {gpu?.available && (
                <>
                  <div className="h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--bg-sunken)' }}>
                    <div className="h-full" style={{ width: `${vramUsedPct}%`, background: 'var(--accent)' }} />
                  </div>
                  <span className="text-[11px] tabular" style={{ color: 'var(--text-muted)' }}>
                    显存已用 {gpu.used_mb} / {gpu.total_mb} MiB (余 {gpu.free_mb} MiB)
                  </span>
                </>
              )}
            </div>

            <div className="studio-subpanel p-3 flex flex-col gap-1.5">
              <span style={{ color: 'var(--text-secondary)' }}>五大离线声学与合成引擎</span>
              <div className="flex flex-col gap-1 mt-0.5 text-[11.5px]">
                {[
                  ['silero', 'Silero VAD v5 (ONNX)', Boolean(diag?.models?.silero?.ready), false],
                  ['speaker', 'VoxBlink2 声纹 (ONNX)', Boolean(diag?.models?.speaker?.ready), false],
                  ['whisper', 'Whisper large-v3 (CT2)', Boolean(diag?.models?.whisper?.ready), false],
                  ['purifier', 'Mel-Band-RoFormer 提纯组', Boolean(diag?.purifier?.all_models_ready ?? diag?.purifier?.ready), Boolean(diag?.purifier?.worker_alive)],
                  ['tts', 'Style-Bert-VITS2 试音沙箱', Boolean(diag?.tts?.ready), Boolean(diag?.tts?.worker_alive)],
                ].map(([k, name, ok, hot]) => (
                  <div key={String(k)} className="flex items-center justify-between">
                    <span>{name}</span>
                    <span style={{ color: ok ? 'var(--keep)' : 'var(--amber)' }}>
                      {ok ? (hot ? '● 热显存' : '● 在线') : '○ 待装'}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="studio-subpanel p-3 flex flex-col gap-1.5">
              <span className="flex items-center gap-1.5" style={{ color: 'var(--text-secondary)' }}>
                <HardDrive size={13} /> 媒体工具与存储余量
              </span>
              <div className="text-[11.5px] flex flex-col gap-1 mt-0.5">
                <div className="flex justify-between">
                  <span>FFmpeg / FFprobe</span>
                  <span style={{ color: diag?.ffmpeg ? 'var(--keep)' : 'var(--crimson)' }}>
                    {diag?.ffmpeg ? '● 已挂载' : '○ 未找到'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>Python 运行时</span>
                  <span className="tabular">{diag?.python || '3.11'}</span>
                </div>
                <div className="flex justify-between">
                  <span>工作盘可用空间</span>
                  <span className="tabular">{diag?.disk_free_gib ?? '—'} GiB</span>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 推理引擎策略控制卡 */}
        <section className="studio-panel p-4 flex flex-col justify-between gap-3">
          <div>
            <h2 className="font-semibold text-sm">推理调度策略</h2>
            <p className="text-xs mt-0.5" style={{ color: 'var(--text-secondary)' }}>
              声纹高分自动提权插队转写；可设 Whisper 声纹门槛跳过路人低分对白，整季提速约 3 倍。
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <label className="flex flex-col gap-1">
              <span style={{ color: 'var(--text-secondary)' }}>计算后端</span>
              <select value={deviceMode} onChange={(e) => setDeviceMode(e.target.value as DeviceMode)}>
                <option value="auto">GPU 优先自动回退</option>
                <option value="cuda">强制 CUDA 执行</option>
                <option value="cpu">仅使用 CPU</option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span style={{ color: 'var(--text-secondary)' }}>VoxBlink2 批大小</span>
              <select value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value) as 1 | 4 | 8 | 16)}>
                {[1, 4, 8, 16].map((n) => (
                  <option key={n} value={n}>
                    Batch = {n}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span style={{ color: 'var(--text-secondary)' }}>Whisper 转写门槛</span>
              <select
                value={String(transcribeMinScore)}
                onChange={(e) => setTranscribeMinScore(Number(e.target.value))}
              >
                <option value="0">全量转写 (高分优先)</option>
                <option value="0.35">省算力 · 声纹 ≥ 0.35</option>
                <option value="0.45">高纯度 · 声纹 ≥ 0.45</option>
                <option value="0.55">极速摸底 · 声纹 ≥ 0.55</option>
              </select>
            </label>
          </div>

          <div className="flex items-center justify-between gap-2 pt-1">
            <button className="s-btn s-btn-primary s-btn-xs" disabled={busy} onClick={saveHardware}>
              <Check size={12} /> 应用引擎参数
            </button>
            <div className="flex items-center gap-1.5">
              <button
                className="s-btn s-btn-amber s-btn-xs"
                onClick={async () => {
                  try {
                    const r = await post<{ freed_mb: number; removed: string[] }>('/system/cleanup-v3-cache')
                    notify(`已安全回收 V3 碎片缓存 ${r.freed_mb} MB（${r.removed.join(', ') || '无冗余目录'}）`)
                  } catch (e) {
                    notify((e as Error).message)
                  }
                }}
              >
                <HardDrive size={12} /> 清理 V3 碎片
              </button>
              <button className="s-btn s-btn-crimson s-btn-xs" onClick={() => setResetOpen(true)}>
                <Trash2 size={12} /> 清空工作区
              </button>
              <button
                className="s-btn s-btn-secondary s-btn-xs"
                onClick={async () => {
                  if (!window.confirm('确认安全关闭本地工作站进程？未完成任务下次启动将自动续跑。')) return
                  try {
                    const r = await post<{ message: string }>('/system/stop')
                    notify(r.message)
                  } catch (e) {
                    notify((e as Error).message)
                  }
                }}
              >
                <Power size={12} /> 关闭服务
              </button>
            </div>
          </div>
        </section>
      </div>

      {/* 第二排：三阶段流水线进度条 */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        {[
          { kind: 'detect', title: '01 · VAD 语音切分', icon: AudioLines },
          { kind: 'score', title: '02 · VoxBlink2 角色声纹', icon: Fingerprint },
          { kind: 'transcribe', title: '03 · Whisper 日语转写', icon: AudioLines },
        ].map(({ kind, title, icon: Icon }) => {
          const effective = statEffective(kind)
          const done = statDone(kind)
          const skipped = statCancelled(kind)
          const pct = effective > 0 ? Math.round((done / effective) * 100) : 0
          return (
            <div key={kind} className="studio-panel p-3.5 flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 font-medium">
                  <Icon size={14} style={{ color: 'var(--accent)' }} /> {title}
                </span>
                <span className="tabular font-semibold">
                  {done} / {effective} ({pct}%)
                </span>
              </div>
              <div className="h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--bg-sunken)' }}>
                <div className="h-full transition-all" style={{ width: `${pct}%`, background: 'var(--keep)' }} />
              </div>
              <div className="text-[11px] tabular" style={{ color: 'var(--text-muted)' }}>
                运行 {summary[`${kind}:running`] || 0} · 排队 {summary[`${kind}:queued`] || 0} · 异常 {summary[`${kind}:failed`] || 0}
                {skipped > 0 ? ` · 跳过 ${skipped}` : ''}
              </div>
            </div>
          )
        })}
      </div>

      {/* 第三排：任务队列明细台账 */}
      <section className="studio-panel overflow-hidden flex flex-col">
        <div className="px-4 py-2.5 border-b flex flex-wrap items-center justify-between gap-2" style={{ borderColor: 'var(--border)' }}>
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 p-1 rounded-lg border" style={{ background: 'var(--bg-sunken)', borderColor: 'var(--border)' }}>
              {(
                [
                  ['active', '活跃队列'],
                  ['failed', failedTotal > 0 ? `异常任务 (${failedTotal})` : '异常任务'],
                  ['all', '全部记录'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => {
                    setJobFilter(id)
                    setOffset(0)
                  }}
                  className="px-3 py-1 rounded-md text-xs font-medium transition"
                  style={
                    jobFilter === id
                      ? { background: 'var(--accent-soft)', color: 'var(--accent-ink)' }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  {label}
                </button>
              ))}
            </div>

            {failedTotal > 0 && (
              <button
                className="s-btn s-btn-secondary s-btn-xs"
                disabled={busy}
                onClick={retryAllFailed}
                title="批量重新排队未完成的异常任务，自动跳过已存在成功结果的过期任务"
              >
                <RefreshCw size={12} /> 一键重试异常 ({failedTotal})
              </button>
            )}
          </div>

          <div className="flex items-center gap-2 text-xs tabular" style={{ color: 'var(--text-secondary)' }}>
            <span>
              {totalJobs ? offset + 1 : 0}–{Math.min(offset + jobs.length, totalJobs)} / {totalJobs}
            </span>
            <button
              className="s-btn s-btn-ghost s-btn-icon"
              style={{ width: 24, height: 24 }}
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            >
              <ChevronLeft size={14} />
            </button>
            <button
              className="s-btn s-btn-ghost s-btn-icon"
              style={{ width: 24, height: 24 }}
              disabled={offset + PAGE_SIZE >= totalJobs}
              onClick={() => setOffset(offset + PAGE_SIZE)}
            >
              <ChevronRight size={14} />
            </button>
          </div>
        </div>

        {jobs.length === 0 ? (
          <div className="py-12 text-center flex flex-col items-center gap-2 text-xs" style={{ color: 'var(--text-muted)' }}>
            <CheckCircle2 size={26} style={{ color: 'var(--keep)' }} />
            <span>队列干净空闲</span>
          </div>
        ) : (
          <div className="px-2.5 pb-2.5 pt-1 flex flex-col gap-1">
            {jobs.map((job, idx) => (
              <div
                key={job.id}
                className="px-3.5 py-2 rounded-lg flex flex-col gap-2 text-xs transition hover:bg-[var(--bg-hover)]"
                style={{ background: idx % 2 === 0 ? 'var(--row-alt)' : 'transparent' }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5 min-w-0">
                    {job.status === 'running' ? (
                      <LoaderCircle size={15} className="spin" style={{ color: 'var(--accent)' }} />
                    ) : job.status === 'completed' ? (
                      <CheckCircle2 size={15} style={{ color: 'var(--keep)' }} />
                    ) : job.status === 'failed' ? (
                      <AlertCircle size={15} style={{ color: 'var(--crimson)' }} />
                    ) : (
                      <AudioLines size={15} style={{ color: 'var(--text-muted)' }} />
                    )}
                    <strong className="font-medium">{KIND_LABELS[job.kind] || job.kind}</strong>
                    <span className="pill text-[10px] py-0 uppercase">{job.queue}</span>
                    {job.device && <span className="pill pill-accent text-[10px] py-0 uppercase">{job.device}</span>}
                    <span className="truncate" style={{ color: 'var(--text-secondary)' }}>
                      {job.message}
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5 ml-auto">
                    <span className="tabular text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      {STATUS_LABELS[job.status]} {job.status === 'running' ? `${Math.round(job.progress * 100)}%` : ''}
                    </span>
                    {(job.status === 'queued' || job.status === 'running') && (
                      <button className="s-btn s-btn-ghost s-btn-xs" onClick={() => jobAct(job.id, 'cancel')}>
                        <Square size={10} /> 取消
                      </button>
                    )}
                    {(job.status === 'failed' || job.status === 'cancelled') && (
                      <>
                        <button className="s-btn s-btn-secondary s-btn-xs" onClick={() => jobAct(job.id, 'retry')}>
                          重试
                        </button>
                        {(job.kind === 'transcribe' || job.kind === 'score') && (
                          <button className="s-btn s-btn-ghost s-btn-xs" onClick={() => jobAct(job.id, 'retry', { cpu: true })}>
                            CPU 重试
                          </button>
                        )}
                      </>
                    )}
                    <button
                      className="s-btn s-btn-ghost s-btn-xs"
                      onClick={() => setExpandedId(expandedId === job.id ? '' : job.id)}
                    >
                      JSON
                    </button>
                  </div>
                </div>

                {expandedId === job.id && (
                  <pre
                    className="p-2.5 rounded border text-[11px] overflow-x-auto tabular"
                    style={{ background: 'var(--bg-sunken)', borderColor: 'var(--border)' }}
                  >
                    {JSON.stringify(job, null, 2)}
                  </pre>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 清空工作区确认模态窗 */}
      {resetOpen && (
        <div
          className="fixed inset-0 z-50 grid place-items-center p-4"
          style={{ background: 'rgba(6, 7, 12, 0.72)', backdropFilter: 'blur(3px)' }}
          onClick={(e) => {
            if (e.target === e.currentTarget && !busy) setResetOpen(false)
          }}
        >
          <div className="studio-panel w-full max-w-md p-5 flex flex-col gap-3.5 shadow-2xl">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-base flex items-center gap-2" style={{ color: 'var(--crimson)' }}>
                <AlertTriangle size={18} /> 清空工作区并重新开始
              </h3>
              <button className="s-btn s-btn-ghost s-btn-icon" disabled={busy} onClick={() => setResetOpen(false)}>
                <X size={14} />
              </button>
            </div>
            <p className="text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
              将立即中止运行中的队列，清空 `data/workspace` 下的业务数据库与临时切片缓存。
              <br />
              <strong>`data/sources` 原始番剧、`data/references` 参考干声、`data/models` 模型权重与 `data/exports` 成品包绝对安全保留。</strong>
            </p>
            <label className="flex flex-col gap-1.5 text-xs">
              <span>请输入 <strong>确认清空</strong> 执行操作：</span>
              <input
                autoFocus
                value={confirmWord}
                onChange={(e) => setConfirmWord(e.target.value)}
                placeholder="确认清空"
              />
            </label>
            <div className="flex justify-end gap-2 pt-1">
              <button className="s-btn s-btn-ghost" disabled={busy} onClick={() => setResetOpen(false)}>
                取消
              </button>
              <button
                className="s-btn s-btn-crimson"
                disabled={busy || confirmWord.trim() !== '确认清空'}
                onClick={doReset}
              >
                {busy ? <LoaderCircle size={13} className="spin" /> : <Trash2 size={13} />}
                确认清空工作区
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
