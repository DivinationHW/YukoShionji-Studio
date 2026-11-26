import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  AudioLines,
  Cpu,
  Disc3,
  Headphones,
  Keyboard,
  LoaderCircle,
  MicVocal,
  Moon,
  PackageOpen,
  Sun,
  X,
} from 'lucide-react'
import { api, formatTotalDuration, patch } from './api'
import type { AppSettings, Episode, HealthInfo, StageId } from './types'
import EpisodesView from './views/EpisodesView'
import AuditionView from './views/AuditionView'
import ExportView from './views/ExportView'
import TtsPlaygroundView from './views/TtsPlaygroundView'
import SystemView from './views/SystemView'

const STAGES: Array<{
  id: StageId
  step: string
  label: string
  shortLabel: string
  icon: typeof Disc3
}> = [
  { id: 'episodes', step: '01', label: '整集与底盘', shortLabel: '整集底盘', icon: Disc3 },
  { id: 'audition', step: '02', label: '时间轴听审', shortLabel: '听审台', icon: Headphones },
  { id: 'export', step: '03', label: '数据集封装', shortLabel: '数据集', icon: PackageOpen },
  { id: 'tts', step: '04', label: '角色试音台', shortLabel: '试音台', icon: MicVocal },
  { id: 'engine', step: '05', label: '引擎与队列', shortLabel: '引擎舱', icon: Cpu },
]

export default function App() {
  const [stage, setStage] = useState<StageId>('episodes')
  const [episodes, setEpisodes] = useState<Episode[]>([])
  const [settings, setSettings] = useState<AppSettings | null>(null)
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [tick, setTick] = useState(0)
  const [toast, setToast] = useState('')
  const [shortcutsOpen, setShortcutsOpen] = useState(false)
  const [dark, setDark] = useState(true)

  const initialRoutedRef = useRef(false)
  const resetSeqRef = useRef<number | null>(null)

  const notify = useCallback((msg: string) => setToast(msg), [])
  const refresh = useCallback(() => setTick((t) => t + 1), [])

  useEffect(() => {
    let alive = true
    Promise.all([api<HealthInfo>('/health'), api<Episode[]>('/episodes')])
      .then(([h, eps]) => {
        if (!alive) return
        setHealth(h)
        setEpisodes(eps)
        if (!initialRoutedRef.current) {
          initialRoutedRef.current = true
          if (h.counts.clips > 0) setStage('audition')
        }
        if (resetSeqRef.current !== null && resetSeqRef.current !== h.reset_counter) {
          setStage('episodes')
        }
        resetSeqRef.current = h.reset_counter
      })
      .catch((e) => {
        if (alive) notify(e.message)
      })
    return () => {
      alive = false
    }
  }, [tick, notify])

  useEffect(() => {
    api<AppSettings>('/settings')
      .then(setSettings)
      .catch((e) => notify(e.message))
  }, [notify])

  useEffect(() => {
    const es = new EventSource('/api/v1/jobs/events')
    let timer: number | undefined
    es.addEventListener('status', () => {
      window.clearTimeout(timer)
      timer = window.setTimeout(refresh, 450)
    })
    return () => {
      es.close()
      window.clearTimeout(timer)
    }
  }, [refresh])

  useEffect(() => {
    if (!toast) return
    const id = window.setTimeout(() => setToast(''), 4800)
    return () => window.clearTimeout(id)
  }, [toast])

  useEffect(() => {
    function onGlobalKey(e: KeyboardEvent) {
      if (e.key === 'Escape' && shortcutsOpen) {
        setShortcutsOpen(false)
        return
      }
      const el = e.target as HTMLElement
      const isText = el.tagName === 'TEXTAREA' || el.tagName === 'INPUT' || el.isContentEditable
      if (isText || e.ctrlKey || e.metaKey || e.altKey) return
      if (e.key === '?') {
        e.preventDefault()
        setShortcutsOpen((v) => !v)
      }
    }
    window.addEventListener('keydown', onGlobalKey)
    return () => window.removeEventListener('keydown', onGlobalKey)
  }, [shortcutsOpen])

  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      const theme = settings?.theme || 'dark'
      const useDark = theme === 'dark' || (theme === 'system' && mq.matches)
      setDark(useDark)
      document.documentElement.dataset.theme = useDark ? 'dark' : 'light'
      document.querySelector('meta[name="theme-color"]')?.setAttribute('content', useDark ? '#0a0c12' : '#f4f3ef')
    }
    apply()
    mq.addEventListener('change', apply)
    return () => mq.removeEventListener('change', apply)
  }, [settings?.theme])

  async function toggleTheme() {
    const nextMode = dark ? 'light' : 'dark'
    try {
      const saved = await patch<AppSettings>('/settings', { theme: nextMode })
      setSettings(saved)
    } catch (e) {
      notify((e as Error).message)
    }
  }

  const activeJobs = Object.entries(health?.jobs || {})
    .filter(([k]) => k.endsWith(':running') || k.endsWith(':queued'))
    .reduce((s, [, v]) => s + Number(v), 0)

  const viewProps = {
    episodes,
    settings,
    health,
    tick,
    dark,
    refresh,
    notify,
    navigate: setStage,
    onSettingsSaved: setSettings,
  }

  return (
    <div className="min-h-screen lg:h-screen flex flex-col overflow-x-hidden lg:overflow-hidden" style={{ background: 'var(--bg-void)' }}>
      {/* 极简专业 DAW 顶栏 */}
      <header
        className="h-12 px-4 shrink-0 border-b flex items-center justify-between gap-3"
        style={{ background: 'var(--bg-panel)', borderColor: 'var(--border)' }}
      >
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="w-7 h-7 rounded-lg grid place-items-center" style={{ background: 'var(--accent)', color: 'var(--on-accent)' }}>
            <AudioLines size={15} />
          </div>
          <div className="leading-tight">
            <div className="font-semibold text-sm tracking-tight flex items-center gap-1.5">
              <span>YukoShionji</span>
              <span className="pill pill-accent text-[10px] py-0">v4.0 EDL</span>
            </div>
          </div>
        </div>

        <nav className="flex items-center gap-1 p-1 rounded-xl border" style={{ background: 'var(--bg-sunken)', borderColor: 'var(--border)' }}>
          {STAGES.map((st) => {
            const Icon = st.icon
            const active = stage === st.id
            return (
              <button
                key={st.id}
                onClick={() => setStage(st.id)}
                className="px-3 py-1 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors"
                style={{
                  background: active ? 'var(--accent)' : 'transparent',
                  color: active ? 'var(--on-accent)' : 'var(--text-secondary)',
                }}
              >
                <Icon size={13} />
                <span className="hidden md:inline">{st.label}</span>
                <span className="md:hidden">{st.shortLabel}</span>
              </button>
            )
          })}
        </nav>

        <div className="flex items-center gap-2 shrink-0 text-xs">
          {health && (
            <div className="hidden xl:flex items-center gap-2">
              <span className="pill pill-keep tabular">保留 {health.counts.kept} 句 · {formatTotalDuration(health.counts.kept_duration)}</span>
              {activeJobs > 0 ? (
                <button className="pill pill-amber" onClick={() => setStage('engine')}>
                  <LoaderCircle size={11} className="spin" /> 后台 {activeJobs}
                </button>
              ) : (
                <span className="pill">
                  <Activity size={11} /> 就绪
                </span>
              )}
            </div>
          )}

          <button className="s-btn s-btn-ghost s-btn-icon" onClick={() => setShortcutsOpen(true)} title="时间轴快捷键一览 (?)">
            <Keyboard size={15} />
          </button>
          <button className="s-btn s-btn-ghost s-btn-icon" onClick={toggleTheme} title="切换浅色 / 暗夜模式">
            {dark ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </header>

      {/* 主视图工作区 */}
      <div className="flex-1 min-h-0 flex flex-col overflow-y-auto lg:overflow-hidden">
        {stage === 'episodes' && <EpisodesView {...viewProps} />}
        {stage === 'audition' && <AuditionView {...viewProps} />}
        {stage === 'export' && <ExportView {...viewProps} />}
        {stage === 'tts' && <TtsPlaygroundView notify={notify} />}
        {stage === 'engine' && <SystemView {...viewProps} />}
      </div>

      {/* 全局 Toast */}
      {toast && (
        <div
          className="fixed bottom-4 right-4 z-50 px-3.5 py-2.5 rounded-xl border shadow-xl text-xs max-w-md flex items-center gap-2.5"
          style={{ background: 'var(--bg-elevated)', borderColor: 'var(--accent-border)', color: 'var(--text)' }}
        >
          <span>{toast}</span>
          <button className="s-btn s-btn-ghost s-btn-icon" style={{ width: 20, height: 20 }} onClick={() => setToast('')}>
            <X size={12} />
          </button>
        </div>
      )}

      {/* V4 快捷键说明弹窗 */}
      {shortcutsOpen && (
        <div
          className="fixed inset-0 z-50 grid place-items-center p-4"
          style={{ background: 'rgba(0,0,0,0.65)' }}
          onClick={() => setShortcutsOpen(false)}
        >
          <div className="studio-panel w-full max-w-lg p-5 flex flex-col gap-3" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-sm">V4 整集时间轴工作台 · 快捷键指南</h3>
              <button className="s-btn s-btn-ghost s-btn-icon" onClick={() => setShortcutsOpen(false)}>
                <X size={14} />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              {[
                ['Space', 'EDL 成片跳播 / 暂停'],
                ['C', '前 3s 原片上下文直通试听'],
                ['1 / 2 / 3', '播放中热切 原声/干声/OST净声'],
                ['滚轮', '以光标为中心缩放时间轴'],
                ['Shift+拖拽', '左右平移时间轴上下文'],
                ['Del', '挖除橙色框选区并平滑衔接'],
                ['S', '从指针位置拆分两段'],
                ['K / H / X', '保留 / 暂存 / 剔除并下一句'],
                ['Enter', '逐字确认台词并一键保留'],
                ['Ctrl+Z / Y', '1ms 无损撤销 / 重做坐标与图层'],
              ].map(([k, desc]) => (
                <div key={k} className="studio-subpanel px-2.5 py-1.5 flex items-center justify-between gap-2">
                  <kbd className="kbd-cap">{k}</kbd>
                  <span style={{ color: 'var(--text-secondary)' }}>{desc}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
