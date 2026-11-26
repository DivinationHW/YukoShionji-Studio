import { useState, type RefObject } from 'react'
import { ChevronLeft, ChevronRight, Eraser, Music, Search } from 'lucide-react'
import { episodeLabel, formatTime, LAYER_LABELS, post, STATUS_LABELS } from '../api'
import type { Clip, Episode, ReviewStatus } from '../types'

interface Props {
  clips: Clip[]
  total: number
  episodes: Episode[]
  selectedId: string
  checkedIds: string[]
  statusFilter: string
  episodeFilter: string
  sort: string
  searchInput: string
  highConfOnly: boolean
  sweetDuration: boolean
  onlyWarnings: boolean
  purityFilter: '' | 'clean' | 'bgm' | 'purified'
  ostOnly: boolean
  offset: number
  pageSize: number
  loading: boolean
  busy: boolean
  listContainerRef: RefObject<HTMLDivElement | null>
  onSelectClip: (id: string) => void
  onStatusFilter: (val: string) => void
  onEpisodeFilter: (val: string) => void
  onSortChange: (val: string) => void
  onSearchChange: (val: string) => void
  onToggleHighConf: () => void
  onToggleSweet: () => void
  onToggleWarnings: () => void
  onPurityFilter: (val: '' | 'clean' | 'bgm' | 'purified') => void
  onToggleOstOnly: () => void
  onToggleCheck: (id: string) => void
  onSelectAllPage: (checked: boolean) => void
  onBatchReview: (status: ReviewStatus) => void
  onBatchMerge: () => void
  onPrevPage: () => void
  onNextPage: () => void
  onRefresh: () => void
  notify: (msg: string) => void
}

const STATUS_DOT: Record<ReviewStatus, string> = {
  keep: 'var(--keep)',
  pending: 'var(--accent)',
  hold: 'var(--amber)',
  reject: 'var(--crimson)',
}

export default function ClipQueuePane({
  clips,
  total,
  episodes,
  selectedId,
  checkedIds,
  statusFilter,
  episodeFilter,
  sort,
  searchInput,
  highConfOnly,
  sweetDuration,
  onlyWarnings,
  purityFilter,
  ostOnly,
  offset,
  pageSize,
  loading,
  busy,
  listContainerRef,
  onSelectClip,
  onStatusFilter,
  onEpisodeFilter,
  onSortChange,
  onSearchChange,
  onToggleHighConf,
  onToggleSweet,
  onToggleWarnings,
  onPurityFilter,
  onToggleOstOnly,
  onToggleCheck,
  onSelectAllPage,
  onBatchReview,
  onBatchMerge,
  onPrevPage,
  onNextPage,
  onRefresh,
  notify,
}: Props) {
  const [cleanupOpen, setCleanupOpen] = useState(false)
  const [cleanupMaxScore, setCleanupMaxScore] = useState('0.55')
  const [cleanupOnlyStatus, setCleanupOnlyStatus] = useState<'pending' | 'hold'>('pending')
  const [cleanupPreviewCount, setCleanupPreviewCount] = useState<number | null>(null)
  const [cleanupBusy, setCleanupBusy] = useState(false)

  const pageAllChecked = clips.length > 0 && clips.every((c) => checkedIds.includes(c.id))
  const curPage = Math.floor(offset / pageSize) + 1
  const totalPages = Math.max(1, Math.ceil(total / pageSize))

  async function runLowScoreCleanup(dryRun: boolean) {
    const val = Number(cleanupMaxScore)
    if (!Number.isFinite(val) || val < -1 || val > 1) {
      notify('请输入 -1.0 到 1.0 之间的声纹分阈值')
      return
    }
    setCleanupBusy(true)
    try {
      const res = await post<{ matched: number; updated: number }>('/clips/batch-review-by-score', {
        max_score: val,
        status: 'reject',
        only_status: cleanupOnlyStatus,
        episode_id: episodeFilter || null,
        dry_run: dryRun,
      })
      if (dryRun) {
        setCleanupPreviewCount(res.matched)
        notify(`试算命中：${res.matched} 条声纹分 < ${val.toFixed(2)}`)
      } else {
        setCleanupPreviewCount(null)
        setCleanupOpen(false)
        onRefresh()
        notify(`已批量剔除 ${res.updated} 条低于 ${val.toFixed(2)} 的碎片`)
      }
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setCleanupBusy(false)
    }
  }

  return (
    <aside
      className="w-full lg:w-[320px] xl:w-[355px] shrink-0 border-b lg:border-b-0 lg:border-r flex flex-col min-h-0"
      style={{ background: 'var(--bg-panel)', borderColor: 'var(--border)' }}
    >
      {/* 顶部筛选与搜索 */}
      <div className="p-3 border-b flex flex-col gap-2" style={{ borderColor: 'var(--border)' }}>
        <div className="relative">
          <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2" style={{ color: 'var(--text-muted)' }} />
          <input
            value={searchInput}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="搜索台词、OST 曲名或片段 ID…"
            className="w-full pl-8 pr-2.5 py-1.5 text-xs"
          />
        </div>

        <div className="grid grid-cols-3 gap-1.5 text-xs">
          <select value={statusFilter} onChange={(e) => onStatusFilter(e.target.value)} className="py-1 px-2 text-xs">
            <option value="">全部状态</option>
            <option value="pending">待审</option>
            <option value="keep">保留</option>
            <option value="hold">暂存</option>
            <option value="reject">剔除</option>
          </select>
          <select value={episodeFilter} onChange={(e) => onEpisodeFilter(e.target.value)} className="py-1 px-2 text-xs">
            <option value="">全部集数</option>
            {episodes.map((ep) => (
              <option key={ep.id} value={ep.id}>
                {episodeLabel(ep.name)} ({ep.clip_count})
              </option>
            ))}
          </select>
          <select value={sort} onChange={(e) => onSortChange(e.target.value)} className="py-1 px-2 text-xs">
            <option value="similarity">相似度↓</option>
            <option value="timeline">时间轴↑</option>
            <option value="duration">时长↓</option>
          </select>
        </div>

        {/* 一键快筛胶囊 */}
        <div className="flex flex-wrap gap-1.5 text-[11px]">
          <button
            type="button"
            onClick={onToggleHighConf}
            className={`pill ${highConfOnly ? 'pill-accent' : ''}`}
          >
            分≥0.70
          </button>
          <button
            type="button"
            onClick={onToggleSweet}
            className={`pill ${sweetDuration ? 'pill-accent' : ''}`}
          >
            1.5–10s
          </button>
          <button
            type="button"
            onClick={onToggleOstOnly}
            className={`pill ${ostOnly ? 'pill-amber' : ''}`}
            title="一键筛出背景命中无损 OST/OP/ED 的片段"
          >
            <Music size={10} /> OST命中
          </button>
          <button
            type="button"
            onClick={() => onPurityFilter(purityFilter === 'bgm' ? '' : 'bgm')}
            className={`pill ${purityFilter === 'bgm' ? 'pill-amber' : ''}`}
          >
            带BGM
          </button>
          <button
            type="button"
            onClick={onToggleWarnings}
            className={`pill ${onlyWarnings ? 'pill-crimson' : ''}`}
          >
            异常核对
          </button>
        </div>

        {/* 统计 + 低分清理入口 */}
        <div className="flex items-center justify-between text-[11px] pt-0.5" style={{ color: 'var(--text-muted)' }}>
          <label className="flex items-center gap-1.5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={pageAllChecked}
              onChange={(e) => onSelectAllPage(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span className="tabular">本页 {clips.length} / 共 {total} 条</span>
          </label>
          <button
            type="button"
            onClick={() => {
              setCleanupOpen((v) => !v)
              setCleanupPreviewCount(null)
            }}
            className="s-btn s-btn-ghost s-btn-xs"
            style={{ color: cleanupOpen ? 'var(--crimson)' : 'var(--text-secondary)' }}
          >
            <Eraser size={11} /> 低分清理
          </button>
        </div>

        {cleanupOpen && (
          <div className="studio-subpanel p-2.5 flex flex-col gap-2 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span style={{ color: 'var(--text-secondary)' }}>范围:</span>
              <select
                value={cleanupOnlyStatus}
                onChange={(e) => {
                  setCleanupOnlyStatus(e.target.value as 'pending' | 'hold')
                  setCleanupPreviewCount(null)
                }}
                className="py-0.5 px-2 text-xs"
              >
                <option value="pending">仅待审</option>
                <option value="hold">仅暂存</option>
              </select>
              <span style={{ color: 'var(--text-secondary)' }}>低于:</span>
              <input
                type="number"
                step="0.05"
                min={-1}
                max={1}
                value={cleanupMaxScore}
                onChange={(e) => {
                  setCleanupMaxScore(e.target.value)
                  setCleanupPreviewCount(null)
                }}
                className="w-16 py-0.5 px-1.5 text-xs tabular"
              />
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                className="s-btn s-btn-xs flex-1"
                disabled={cleanupBusy}
                onClick={() => runLowScoreCleanup(true)}
              >
                {cleanupPreviewCount === null ? '先测算条数' : `命中 ${cleanupPreviewCount} 条`}
              </button>
              <button
                type="button"
                className="s-btn s-btn-crimson s-btn-xs flex-1"
                disabled={cleanupBusy}
                onClick={() => runLowScoreCleanup(false)}
              >
                一键标为剔除
              </button>
            </div>
          </div>
        )}
      </div>

      {/* 多选批量操作条 */}
      {checkedIds.length > 0 && (
        <div className="px-3 py-2 border-b flex flex-wrap items-center gap-1.5 text-xs" style={{ background: 'var(--accent-soft)' }}>
          <span className="font-semibold mr-auto" style={{ color: 'var(--accent-ink)' }}>
            已选 {checkedIds.length} 条
          </span>
          {checkedIds.length >= 2 && (
            <button className="s-btn s-btn-secondary s-btn-xs" disabled={busy} onClick={onBatchMerge}>
              合并
            </button>
          )}
          <button className="s-btn s-btn-keep s-btn-xs" disabled={busy} onClick={() => onBatchReview('keep')}>
            保留
          </button>
          <button className="s-btn s-btn-amber s-btn-xs" disabled={busy} onClick={() => onBatchReview('hold')}>
            暂存
          </button>
          <button className="s-btn s-btn-crimson s-btn-xs" disabled={busy} onClick={() => onBatchReview('reject')}>
            剔除
          </button>
        </div>
      )}

      {/* 片段滚动列表 */}
      <div ref={listContainerRef} className="flex-1 overflow-y-auto divide-y">
        {loading && clips.length === 0 ? (
          <div className="p-8 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
            加载时间轴候选池…
          </div>
        ) : clips.length === 0 ? (
          <div className="p-8 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
            当前筛选条件下暂无片段
          </div>
        ) : (
          clips.map((c, idx) => {
            const active = c.id === selectedId
            const checked = checkedIds.includes(c.id)
            const sc = c.score?.score
            return (
              <div
                key={c.id}
                onClick={() => onSelectClip(c.id)}
                className="px-3 py-2.5 cursor-pointer flex gap-2.5 transition-colors"
                style={{
                  background: active ? 'var(--accent-soft)' : idx % 2 === 1 ? 'var(--row-alt)' : 'transparent',
                  borderLeft: active ? '3px solid var(--accent)' : '3px solid transparent',
                }}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onClick={(e) => e.stopPropagation()}
                  onChange={() => onToggleCheck(c.id)}
                  className="mt-1 shrink-0 accent-[var(--accent)]"
                />
                <div className="min-w-0 flex-1 flex flex-col gap-1">
                  <div className="flex items-center justify-between gap-2 text-[11px] tabular">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span
                        className="inline-block w-2 h-2 rounded-full shrink-0"
                        style={{ background: STATUS_DOT[c.status] }}
                        title={STATUS_LABELS[c.status]}
                      />
                      <span className="font-semibold">{episodeLabel(c.episode_name)}</span>
                      <span style={{ color: 'var(--text-muted)' }}>{formatTime(c.start_sec)}</span>
                    </div>
                    <span
                      className="font-semibold"
                      style={{
                        color: sc == null ? 'var(--text-muted)' : sc >= 0.7 ? 'var(--keep)' : sc >= 0.55 ? 'var(--accent-ink)' : 'var(--text-secondary)',
                      }}
                    >
                      {sc != null ? sc.toFixed(3) : '--'}
                    </span>
                  </div>

                  <div className="font-ja text-[12.5px] leading-snug line-clamp-2" style={{ color: c.text?.content ? 'var(--text)' : 'var(--text-muted)' }}>
                    {c.text?.content || '（无台词草稿）'}
                  </div>

                  <div className="flex flex-wrap items-center gap-1 text-[10.5px]">
                    <span className="tabular" style={{ color: 'var(--text-muted)' }}>{c.duration.toFixed(2)}s</span>
                    <span className={`pill ${c.layer === 'ost_clean' ? 'pill-keep' : c.layer === 'vocal' ? 'pill-accent' : ''}`}>
                      {LAYER_LABELS[c.layer] || c.layer}
                    </span>
                    {c.spans.length > 1 && <span className="pill">{c.spans.length}段</span>}
                    {c.ost_hit_title && (
                      <span className="pill pill-amber truncate max-w-[130px]" title={c.ost_hit_title}>
                        🎵 {c.ost_hit_title}
                      </span>
                    )}
                  </div>
                </div>
              </div>
            )
          })
        )}
      </div>

      {/* 底部分页 */}
      <div className="px-3 py-2 border-t flex items-center justify-between text-xs tabular" style={{ borderColor: 'var(--border)' }}>
        <button className="s-btn s-btn-ghost s-btn-xs" disabled={offset === 0} onClick={onPrevPage}>
          <ChevronLeft size={13} /> 上页
        </button>
        <span style={{ color: 'var(--text-secondary)' }}>
          第 {curPage} / {totalPages} 页
        </span>
        <button className="s-btn s-btn-ghost s-btn-xs" disabled={offset + pageSize >= total} onClick={onNextPage}>
          下页 <ChevronRight size={13} />
        </button>
      </div>
    </aside>
  )
}
