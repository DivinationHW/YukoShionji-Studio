import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Check,
  Crosshair,
  Ear,
  Fingerprint,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Redo2,
  Repeat2,
  Scissors,
  ScissorsLineDashed,
  Sparkles,
  Undo2,
  X,
} from 'lucide-react'
import { api, post, patch, put, STATUS_LABELS } from '../api'
import { useTimelineAudio } from '../audio/useTimelineAudio'
import ClipQueuePane from '../components/ClipQueuePane'
import EpisodeVideoMonitor from '../components/EpisodeVideoMonitor'
import TimelineCanvas from '../components/TimelineCanvas'
import TranscriptEditorCard from '../components/TranscriptEditorCard'
import type { AudioLayer, Clip, ClipNeighbor, OstRegion, ReviewStatus, StudioViewProps } from '../types'

const PAGE_SIZE = 100

export default function AuditionView({
  episodes,
  tick,
  dark,
  refresh,
  notify,
  navigate,
}: StudioViewProps) {
  const [clips, setClips] = useState<Clip[]>([])
  const [total, setTotal] = useState(0)
  const [selectedId, setSelectedId] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [episodeFilter, setEpisodeFilter] = useState('')
  const [sort, setSort] = useState('similarity')
  const [searchInput, setSearchInput] = useState('')
  const [appliedQuery, setAppliedQuery] = useState('')
  const [highConfOnly, setHighConfOnly] = useState(false)
  const [sweetDuration, setSweetDuration] = useState(false)
  const [onlyWarnings, setOnlyWarnings] = useState(false)
  const [purityFilter, setPurityFilter] = useState<'' | 'clean' | 'bgm' | 'purified'>('')
  const [ostOnly, setOstOnly] = useState(false)
  const [offset, setOffset] = useState(0)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)

  const [checkedIds, setCheckedIds] = useState<string[]>([])
  const [selectionSec, setSelectionSec] = useState<[number, number] | null>(null)
  const [loop, setLoop] = useState(false)
  const [autoPlayNext, setAutoPlayNext] = useState<boolean>(() => localStorage.getItem('yuko_autoplay') !== '0')
  const [videoBayOpen, setVideoBayOpen] = useState(true)

  const [textDraft, setTextDraft] = useState('')
  const [textDirty, setTextDirty] = useState(false)
  const [neighbors, setNeighbors] = useState<ClipNeighbor[]>([])
  const [ostRegions, setOstRegions] = useState<OstRegion[]>([])

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const listContainerRef = useRef<HTMLDivElement | null>(null)
  const lastIdxRef = useRef(0)
  const edgeSelectRef = useRef<'first' | 'last' | null>(null)
  const userNavRef = useRef(false)
  const syncedTextRef = useRef('')
  const ostCacheRef = useRef<Record<string, OstRegion[]>>({})

  const { audioState, playSegments, hotSwitchLayer, pause, setPlayhead } = useTimelineAudio()

  const activeClip = clips.find((c) => c.id === selectedId) || null
  const activeEpisode = episodes.find((e) => e.id === activeClip?.episode_id) || null
  const activeIdx = clips.findIndex((c) => c.id === selectedId)
  if (activeIdx >= 0) lastIdxRef.current = activeIdx

  useEffect(() => {
    const preset = sessionStorage.getItem('yuko_preset_filter')
    if (preset === 'high_conf') {
      sessionStorage.removeItem('yuko_preset_filter')
      setStatusFilter('pending')
      setHighConfOnly(true)
      setSweetDuration(true)
      setOffset(0)
    }
  }, [])

  useEffect(() => {
    if (searchInput === appliedQuery) return
    const id = window.setTimeout(() => {
      setAppliedQuery(searchInput)
      setOffset(0)
    }, 220)
    return () => window.clearTimeout(id)
  }, [searchInput, appliedQuery])

  // 加载分页片段列表
  useEffect(() => {
    let alive = true
    const params = new URLSearchParams({ sort, limit: String(PAGE_SIZE), offset: String(offset) })
    if (statusFilter) params.set('status', statusFilter)
    if (episodeFilter) params.set('episode_id', episodeFilter)
    if (appliedQuery.trim()) params.set('q', appliedQuery.trim())
    if (highConfOnly) params.set('min_score', '0.70')
    if (sweetDuration) {
      params.set('min_duration', '1.5')
      params.set('max_duration', '10.0')
    }
    if (onlyWarnings) params.set('only_warnings', 'true')
    if (purityFilter) params.set('purity', purityFilter)
    if (ostOnly) params.set('ost_only', 'true')

    api<{ items: Clip[]; total: number }>(`/clips?${params}`)
      .then((res) => {
        if (!alive) return
        setClips(res.items)
        setTotal(res.total)
        const edge = edgeSelectRef.current
        edgeSelectRef.current = null
        setSelectedId((prev) => {
          if (edge === 'first') return res.items[0]?.id || ''
          if (edge === 'last') return res.items[res.items.length - 1]?.id || ''
          if (res.items.some((c) => c.id === prev)) return prev
          const fallbackIdx = Math.min(lastIdxRef.current, Math.max(0, res.items.length - 1))
          return res.items[fallbackIdx]?.id || ''
        })
        setLoading(false)
      })
      .catch((e) => {
        if (alive) {
          notify(e.message)
          setLoading(false)
        }
      })
    return () => {
      alive = false
    }
  }, [tick, statusFilter, episodeFilter, sort, appliedQuery, highConfOnly, sweetDuration, onlyWarnings, purityFilter, ostOnly, offset, notify])

  // 切换选中片段时同步状态、台词、邻句及该集 OST 区间
  useEffect(() => {
    pause(true)
    setSelectionSec(null)
    if (!activeClip) {
      setTextDraft('')
      setTextDirty(false)
      setNeighbors([])
      setOstRegions([])
      return
    }
    setPlayhead(activeClip.start_sec)
    const content = activeClip.text?.content || ''
    syncedTextRef.current = content
    setTextDraft(content)
    setTextDirty(false)

    api<{ items: ClipNeighbor[] }>(`/clips/${activeClip.id}/neighbors?window_sec=12`)
      .then((res) => setNeighbors(res.items))
      .catch(() => setNeighbors([]))

    const eid = activeClip.episode_id
    if (ostCacheRef.current[eid]) {
      setOstRegions(ostCacheRef.current[eid])
    } else {
      api<{ items: OstRegion[] }>(`/episodes/${eid}/ost-regions`)
        .then((res) => {
          ostCacheRef.current[eid] = res.items
          setOstRegions(res.items)
        })
        .catch(() => setOstRegions([]))
    }

    if (userNavRef.current && autoPlayNext) {
      userNavRef.current = false
      const sr = activeClip.audio_sr || 48000
      playSegments({
        episodeId: activeClip.episode_id,
        layer: activeClip.layer,
        sr,
        spansSec: activeClip.spans.map(([a, b]) => [a / sr, b / sr]),
        mode: 'edl',
        loop,
        overrideClipId: activeClip.id,
      })
    }
  }, [activeClip?.id])

  function mergeUpdatedClip(updated: Clip) {
    setClips((prev) => prev.map((c) => (c.id === updated.id ? updated : c)))
    const content = updated.text?.content || ''
    syncedTextRef.current = content
    setTextDraft(content)
    setTextDirty(false)
  }

  async function act(fn: () => Promise<any>, okMsg?: string) {
    setBusy(true)
    try {
      const res = await fn()
      if (res && typeof res === 'object' && 'spans' in res) {
        mergeUpdatedClip(res as Clip)
      }
      refresh()
      if (okMsg) notify(okMsg)
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function triggerPlay(mode: 'edl' | 'context' = 'edl', startSec?: number) {
    if (!activeClip) return
    const sr = activeClip.audio_sr || 48000
    playSegments({
      episodeId: activeClip.episode_id,
      layer: activeClip.layer,
      sr,
      spansSec: activeClip.spans.map(([a, b]) => [a / sr, b / sr]),
      mode,
      startAtSec: startSec,
      loop,
      overrideClipId: activeClip.id,
    })
  }

  function togglePlayPause() {
    if (audioState.playing) {
      pause()
    } else {
      triggerPlay('edl')
    }
  }

  async function switchLayer(target: AudioLayer) {
    if (!activeClip || target === activeClip.layer) return
    if (target === 'vocal' && !activeEpisode?.assets.has_vocal) {
      notify('该集尚未生成干声底盘，请前往“整集与底盘”构建')
      return
    }
    if (target === 'ost_clean' && !activeEpisode?.assets.has_ost_clean) {
      notify('该集尚未生成 OST净声底盘，请前往“整集与底盘”一键生成')
      return
    }
    if (target === 'override' && !activeClip.override_path) return

    const wasPlaying = audioState.playing
    try {
      const updated = await patch<Clip>(`/clips/${activeClip.id}/layer`, { layer: target, reanalyze: false })
      mergeUpdatedClip(updated)
      if (wasPlaying) {
        hotSwitchLayer(target, updated.id)
      }
    } catch (e) {
      notify((e as Error).message)
    }
  }

  async function commitSpans(spans: Array<[number, number]>, operation: string) {
    if (!activeClip) return
    try {
      const updated = await patch<Clip>(`/clips/${activeClip.id}/spans`, { spans, operation, reanalyze: true })
      mergeUpdatedClip(updated)
      setSelectionSec(null)
    } catch (e) {
      notify((e as Error).message)
    }
  }

  async function exciseSelection() {
    if (!activeClip || !selectionSec) return
    const sr = activeClip.audio_sr || 48000
    const s0 = Math.round(selectionSec[0] * sr)
    const s1 = Math.round(selectionSec[1] * sr)
    if (s1 <= s0) return
    await act(() => post(`/clips/${activeClip.id}/excise`, { start_sample: s0, end_sample: s1, reanalyze: true }), '已挖除选中区间并平滑衔接')
    setSelectionSec(null)
  }

  async function splitAtPlayhead() {
    if (!activeClip) return
    const sr = activeClip.audio_sr || 48000
    const atSample = Math.round((selectionSec ? selectionSec[0] : audioState.playheadSec) * sr)
    setBusy(true)
    try {
      const res = await post<{ clips: Clip[] }>(`/clips/${activeClip.id}/split`, { at_sample: atSample })
      refresh()
      if (res.clips[0]) setSelectedId(res.clips[0].id)
      notify('已按播放头拆分为两段独立候选')
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function mergeWithNeighbor(neighborId: string) {
    if (!activeClip) return
    setBusy(true)
    try {
      const res = await post<{ clip: Clip }>('/clips/merge', {
        clip_ids: [activeClip.id, neighborId],
        bridge_gap: false,
      })
      refresh()
      setSelectedId(res.clip.id)
      notify('已无损拼入相邻片段')
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const moveClip = useCallback(
    (delta: number) => {
      if (!clips.length) return
      const idx = clips.findIndex((c) => c.id === selectedId)
      const next = idx < 0 ? 0 : idx + delta
      if (next < 0) {
        if (offset > 0) {
          userNavRef.current = true
          edgeSelectRef.current = 'last'
          setOffset((o) => Math.max(0, o - PAGE_SIZE))
        }
        return
      }
      if (next >= clips.length) {
        if (offset + PAGE_SIZE < total) {
          userNavRef.current = true
          edgeSelectRef.current = 'first'
          setOffset((o) => o + PAGE_SIZE)
        }
        return
      }
      userNavRef.current = true
      setSelectedId(clips[next].id)
    },
    [clips, selectedId, offset, total],
  )

  async function markAndAdvance(status: ReviewStatus) {
    if (!activeClip || busy) return
    const clipId = activeClip.id
    const idx = clips.findIndex((c) => c.id === clipId)
    const hasNext = idx >= 0 && idx < clips.length - 1
    setBusy(true)
    try {
      const updated = await put<Clip>(`/clips/${clipId}/review`, { status })
      if (statusFilter && statusFilter !== status) {
        setClips((prev) => prev.filter((c) => c.id !== clipId))
        if (hasNext) {
          userNavRef.current = true
          setSelectedId(clips[idx + 1].id)
        }
      } else {
        mergeUpdatedClip(updated)
        if (hasNext) {
          userNavRef.current = true
          setSelectedId(clips[idx + 1].id)
        }
      }
      refresh()
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function confirmAndKeep() {
    if (!activeClip || !textDraft.trim() || busy) return
    await act(
      () => post(`/clips/${activeClip.id}/confirm-keep`, { content: textDraft.trim(), status: 'keep' }),
      '已确认台词并纳入保留池',
    )
    moveClip(1)
  }

  // 全键盘流热键
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const el = e.target as HTMLElement
      const isInput = el.tagName === 'TEXTAREA' || el.tagName === 'INPUT' || el.isContentEditable
      if (isInput) {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
          e.preventDefault()
          confirmAndKeep()
        }
        return
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && activeClip) {
        e.preventDefault()
        act(() => post(`/clips/${activeClip.id}/undo`))
        return
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y' && activeClip) {
        e.preventDefault()
        act(() => post(`/clips/${activeClip.id}/redo`))
        return
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return

      if (e.code === 'Space') {
        e.preventDefault()
        togglePlayPause()
      } else if (e.key === 'c' || e.key === 'C') {
        e.preventDefault()
        if (activeClip) triggerPlay('context', Math.max(0, activeClip.start_sec - 3.0))
      } else if (e.key === '1') {
        switchLayer('raw')
      } else if (e.key === '2') {
        switchLayer('vocal')
      } else if (e.key === '3') {
        switchLayer('ost_clean')
      } else if (e.key === '4' && activeClip?.override_path) {
        switchLayer('override')
      } else if (e.key === 'j' || e.key === 'J' || e.key === 'ArrowDown') {
        e.preventDefault()
        moveClip(1)
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        moveClip(-1)
      } else if (e.key === 'k' || e.key === 'K') {
        e.preventDefault()
        markAndAdvance('keep')
      } else if (e.key === 'x' || e.key === 'X') {
        e.preventDefault()
        markAndAdvance('reject')
      } else if (e.key === 'h' || e.key === 'H') {
        e.preventDefault()
        markAndAdvance('hold')
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectionSec) {
        e.preventDefault()
        exciseSelection()
      } else if (e.key === 's' || e.key === 'S') {
        e.preventDefault()
        splitAtPlayhead()
      } else if (e.key === 'Enter' && textDraft.trim()) {
        e.preventDefault()
        confirmAndKeep()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  })

  return (
    <div className="flex flex-col lg:flex-row flex-1 min-h-0 overflow-hidden">
      {/* 左栏：候选轨道队列 */}
      <ClipQueuePane
        clips={clips}
        total={total}
        episodes={episodes}
        selectedId={selectedId}
        checkedIds={checkedIds}
        statusFilter={statusFilter}
        episodeFilter={episodeFilter}
        sort={sort}
        searchInput={searchInput}
        highConfOnly={highConfOnly}
        sweetDuration={sweetDuration}
        onlyWarnings={onlyWarnings}
        purityFilter={purityFilter}
        ostOnly={ostOnly}
        offset={offset}
        pageSize={PAGE_SIZE}
        loading={loading}
        busy={busy}
        listContainerRef={listContainerRef}
        onSelectClip={(id) => {
          userNavRef.current = true
          setSelectedId(id)
        }}
        onStatusFilter={(v) => { setStatusFilter(v); setOffset(0) }}
        onEpisodeFilter={(v) => { setEpisodeFilter(v); setOffset(0) }}
        onSortChange={(v) => { setSort(v); setOffset(0) }}
        onSearchChange={setSearchInput}
        onToggleHighConf={() => { setHighConfOnly((v) => !v); setOffset(0) }}
        onToggleSweet={() => { setSweetDuration((v) => !v); setOffset(0) }}
        onToggleWarnings={() => { setOnlyWarnings((v) => !v); setOffset(0) }}
        onPurityFilter={(v) => { setPurityFilter(v); setOffset(0) }}
        onToggleOstOnly={() => { setOstOnly((v) => !v); setOffset(0) }}
        onToggleCheck={(id) =>
          setCheckedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
        }
        onSelectAllPage={(chk) =>
          setCheckedIds(chk ? clips.map((c) => c.id) : [])
        }
        onBatchReview={async (st) => {
          await act(() => post('/clips/batch-review', { clip_ids: checkedIds, status: st }), `已批量更新为 ${STATUS_LABELS[st]}`)
          setCheckedIds([])
        }}
        onBatchMerge={async () => {
          const res = await post<{ clip: Clip }>('/clips/merge', { clip_ids: checkedIds, bridge_gap: false })
          setCheckedIds([])
          refresh()
          setSelectedId(res.clip.id)
          notify('已按真实时间轴无缝合并所选片段')
        }}
        onPrevPage={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
        onNextPage={() => setOffset((o) => o + PAGE_SIZE)}
        onRefresh={refresh}
        notify={notify}
      />

      {/* 中栏：整集时间轴 EDL 主工作舞台 */}
      <main className="flex-1 min-w-0 flex flex-col gap-3 p-3.5 overflow-y-auto">
        {!activeClip ? (
          <div className="flex-1 grid place-items-center text-sm" style={{ color: 'var(--text-muted)' }}>
            请先从左侧选择一条片段，或在“整集与底盘”中执行切分
          </div>
        ) : (
          <>
            {/* 顶部控制条：播放 + 三层底盘无缝热切 + EDL 编辑工具 + 审核快捷键 */}
            <div className="studio-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2 shrink-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  className="s-btn s-btn-primary s-btn-sm"
                  onClick={togglePlayPause}
                  title="EDL 成片跳播 / 暂停 (Space)"
                >
                  {audioState.playing ? <Pause size={13} /> : <Play size={13} />}
                  {audioState.playing ? '暂停' : '试听'}
                </button>
                <button
                  className={`s-btn s-btn-sm ${audioState.mode === 'context' && audioState.playing ? 's-btn-secondary' : ''}`}
                  onClick={() => triggerPlay('context', Math.max(0, activeClip.start_sec - 3.0))}
                  title="从当前句前 3 秒沿原片时间轴连续直通试听 (C)"
                >
                  <Ear size={13} /> 原片上下文
                </button>
                <button
                  className={`s-btn s-btn-icon s-btn-sm ${loop ? 's-btn-secondary' : ''}`}
                  onClick={() => setLoop((v) => !v)}
                  title="循环试听"
                >
                  <Repeat2 size={13} />
                </button>

                {/* 音轨底盘三层毫秒热切胶囊 */}
                <div className="flex items-center p-0.5 rounded-lg border ml-1" style={{ background: 'var(--bg-sunken)', borderColor: 'var(--border)' }}>
                  {(
                    [
                      ['raw', '1 原声', true],
                      ['vocal', '2 干声', Boolean(activeEpisode?.assets.has_vocal)],
                      ['ost_clean', '3 OST净声', Boolean(activeEpisode?.assets.has_ost_clean)],
                      ...(activeClip.override_path ? [['override', '4 特调', true] as const] : []),
                    ] as const
                  ).map(([key, label, avail]) => (
                    <button
                      key={key}
                      type="button"
                      disabled={!avail}
                      onClick={() => switchLayer(key as AudioLayer)}
                      className="px-2.5 py-1 text-[11.5px] rounded-md font-medium transition-colors"
                      style={{
                        background: activeClip.layer === key ? (key === 'ost_clean' ? 'var(--keep)' : 'var(--accent)') : 'transparent',
                        color: activeClip.layer === key ? 'var(--on-accent)' : 'var(--text-secondary)',
                      }}
                      title={avail ? `切换为 ${label}（播放中可按数字键不停顿盲听热切）` : `${label} 尚未构建`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {selectionSec && (
                  <>
                    <button className="s-btn s-btn-crimson s-btn-sm" onClick={exciseSelection} title="挖除选中区间并将前后无缝拼接 (Del)">
                      <ScissorsLineDashed size={13} /> 挖除选区 ({(selectionSec[1] - selectionSec[0]).toFixed(2)}s)
                    </button>
                    <button
                      className="s-btn s-btn-secondary s-btn-sm"
                      onClick={() => commitSpans([[Math.round(selectionSec[0] * activeClip.audio_sr), Math.round(selectionSec[1] * activeClip.audio_sr)]], 'trim_to_selection')}
                      title="仅保留当前橙色选区"
                    >
                      <Crosshair size={13} /> 裁剪仅留选区
                    </button>
                  </>
                )}
                <button className="s-btn s-btn-sm" onClick={splitAtPlayhead} title="从当前播放指针处一分为二 (S)">
                  <Scissors size={13} /> 拆分
                </button>
                <button
                  className="s-btn s-btn-icon s-btn-sm"
                  disabled={!activeClip.can_undo || busy}
                  onClick={() => act(() => post(`/clips/${activeClip.id}/undo`))}
                  title="撤销边界/音轨修改 (Ctrl+Z)"
                >
                  <Undo2 size={13} />
                </button>
                <button
                  className="s-btn s-btn-icon s-btn-sm"
                  disabled={!activeClip.can_redo || busy}
                  onClick={() => act(() => post(`/clips/${activeClip.id}/redo`))}
                  title="重做 (Ctrl+Y)"
                >
                  <Redo2 size={13} />
                </button>
                <button
                  className="s-btn s-btn-icon s-btn-sm"
                  onClick={() => act(() => post(`/clips/${activeClip.id}/reanalyze`), '已重新安排内存零落盘评分与转写')}
                  title="重算声纹分与日语识别"
                >
                  <Fingerprint size={13} />
                </button>

                <div className="flex items-center gap-1 ml-1 pl-2 border-l" style={{ borderColor: 'var(--border)' }}>
                  <button className="s-btn s-btn-keep s-btn-sm" disabled={busy} onClick={() => markAndAdvance('keep')} title="保留 (K)">
                    <Check size={13} /> 保留 <kbd className="kbd-cap">K</kbd>
                  </button>
                  <button className="s-btn s-btn-amber s-btn-sm" disabled={busy} onClick={() => markAndAdvance('hold')} title="暂存 (H)">
                    暂存 <kbd className="kbd-cap">H</kbd>
                  </button>
                  <button className="s-btn s-btn-crimson s-btn-sm" disabled={busy} onClick={() => markAndAdvance('reject')} title="剔除 (X)">
                    <X size={13} /> 剔除 <kbd className="kbd-cap">X</kbd>
                  </button>
                </div>

                <label className="flex items-center gap-1 text-[11px] ml-1 cursor-pointer" style={{ color: 'var(--text-muted)' }}>
                  <input
                    type="checkbox"
                    checked={autoPlayNext}
                    onChange={(e) => {
                      setAutoPlayNext(e.target.checked)
                      localStorage.setItem('yuko_autoplay', e.target.checked ? '1' : '0')
                    }}
                    className="accent-[var(--accent)]"
                  />
                  切句连播
                </label>

                <button
                  className="s-btn s-btn-ghost s-btn-icon s-btn-sm"
                  onClick={() => setVideoBayOpen((v) => !v)}
                  title={videoBayOpen ? '收起右侧监视窗' : '展开右侧监视窗'}
                >
                  {videoBayOpen ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
                </button>
              </div>
            </div>

            {audioState.error && (
              <div className="px-3 py-1.5 rounded-lg text-xs" style={{ background: 'var(--crimson-soft)', color: 'var(--crimson)' }}>
                {audioState.error}
              </div>
            )}

            {/* 自研整集时间轴画布 */}
            <TimelineCanvas
              clip={activeClip}
              layer={activeClip.layer}
              neighbors={neighbors}
              ostRegions={ostRegions}
              dark={dark}
              playheadSec={audioState.playheadSec}
              playing={audioState.playing}
              selectionSec={selectionSec}
              onSelectionChange={setSelectionSec}
              onCommitSpans={commitSpans}
              onSeekPlay={(sec, mode) => triggerPlay(mode, sec)}
              onMergeNeighbor={mergeWithNeighbor}
              onTriggerUndo={() => act(() => post(`/clips/${activeClip.id}/undo`))}
            />

            {/* 下方日语台词校对与入库 */}
            <TranscriptEditorCard
              clip={activeClip}
              textDraft={textDraft}
              textDirty={textDirty}
              busy={busy}
              onTextChange={(v) => {
                setTextDraft(v)
                setTextDirty(v !== syncedTextRef.current)
              }}
              onSelectText={(tid) => act(() => put(`/clips/${activeClip.id}/text-selection`, { text_id: tid }))}
              onSaveText={() => act(() => put(`/clips/${activeClip.id}/text`, { content: textDraft, status: 'human_edited' }), '台词草稿已保存')}
              onConfirmAndKeep={confirmAndKeep}
              onOpenTts={(txt) => {
                sessionStorage.setItem('yuko_tts_draft', txt)
                navigate('tts')
              }}
            />
          </>
        )}
      </main>

      {/* 右栏：整集轻量代理视频静音锁相监视窗 */}
      {videoBayOpen && (
        <EpisodeVideoMonitor
          episode={activeEpisode}
          clip={activeClip}
          playing={audioState.playing}
          playheadSec={audioState.playheadSec}
          videoRef={videoRef}
          onTogglePlay={togglePlayPause}
        />
      )}
    </div>
  )
}
