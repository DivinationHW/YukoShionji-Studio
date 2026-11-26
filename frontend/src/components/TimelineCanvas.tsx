import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, formatTime } from '../api'
import type { AudioLayer, Clip, ClipNeighbor, OstRegion } from '../types'

interface PeaksResponse {
  start_sec: number
  end_sec: number
  total_duration: number
  bins: number
  peaks: Array<[number, number]>
}

interface Props {
  clip: Clip
  layer: AudioLayer
  neighbors: ClipNeighbor[]
  ostRegions: OstRegion[]
  dark: boolean
  playheadSec: number
  playing: boolean
  selectionSec: [number, number] | null
  onSelectionChange: (range: [number, number] | null) => void
  onCommitSpans: (spans: Array<[number, number]>, operation: string) => void
  onSeekPlay: (sec: number, mode: 'edl' | 'context') => void
  onMergeNeighbor: (neighborId: string) => void
  onTriggerUndo: () => void
}

type DragState =
  | { kind: 'handle'; spanIdx: number; side: 'left' | 'right'; origSpans: Array<[number, number]>; curSpans: Array<[number, number]> }
  | { kind: 'select'; anchorSec: number; curSec: number }
  | { kind: 'pan'; startX: number; origView: [number, number] }

/**
 * V4 整集时间轴自研 60fps Canvas 舞台：
 * - 支持直接拖拽保留块边缘进入灰化上下文扩边/缩边（零后台延迟）
 * - 支持挖除区间「恢复衔接」与上下文邻句「+ 拼入」
 * - 支持底层 OST 金色标识带、顶部滑窗声纹热力轨与滚轮自由缩放
 */
export default function TimelineCanvas({
  clip,
  layer,
  neighbors,
  ostRegions,
  dark,
  playheadSec,
  selectionSec,
  onSelectionChange,
  onCommitSpans,
  onSeekPlay,
  onMergeNeighbor,
}: Props) {
  const sr = clip.audio_sr || 48000
  const maxEpDur = Math.max(clip.end_sec + 12, clip.episode_duration || clip.end_sec + 12)
  const defaultPad = Math.max(3.8, Math.min(8.0, clip.duration * 0.55))

  const [view, setView] = useState<[number, number]>(() => [
    Math.max(0, clip.start_sec - defaultPad),
    Math.min(maxEpDur, clip.end_sec + defaultPad),
  ])
  const [peaksData, setPeaksData] = useState<PeaksResponse | null>(null)
  const [drag, setDrag] = useState<DragState | null>(null)
  const [hoverInfo, setHoverInfo] = useState<string>('')

  const wrapRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  // 切换片段时重置默认聚焦视口（保留 ±4s 上下文）
  useEffect(() => {
    const pad = Math.max(3.8, Math.min(8.0, clip.duration * 0.55))
    setView([Math.max(0, clip.start_sec - pad), Math.min(maxEpDur, clip.end_sec + pad)])
  }, [clip.id])

  // 当通过键盘/外部操作扩展超出视口时平滑扩大视野
  useEffect(() => {
    setView(([v0, v1]) => {
      if (clip.start_sec >= v0 + 0.5 && clip.end_sec <= v1 - 0.5) return [v0, v1]
      const pad = Math.max(3.5, (v1 - v0) * 0.25)
      return [Math.max(0, Math.min(v0, clip.start_sec - pad)), Math.min(maxEpDur, Math.max(v1, clip.end_sec + pad))]
    })
  }, [clip.start_sec, clip.end_sec, maxEpDur])

  // 加载当前视口二进制金字塔波形（防抖 45ms，响应 <3ms）
  const peaksLayer = layer === 'override' ? 'vocal' : layer
  useEffect(() => {
    let alive = true
    const timer = window.setTimeout(async () => {
      const s = Math.max(0, view[0] - 1.0)
      const e = Math.min(maxEpDur, view[1] + 1.0)
      try {
        const res = await api<PeaksResponse>(
          `/episodes/${clip.episode_id}/peaks?layer=${peaksLayer}&start=${s.toFixed(3)}&end=${e.toFixed(3)}&bins=1400`,
        )
        if (alive) setPeaksData(res)
      } catch {
        if (peaksLayer !== 'raw') {
          try {
            const fb = await api<PeaksResponse>(
              `/episodes/${clip.episode_id}/peaks?layer=raw&start=${s.toFixed(3)}&end=${e.toFixed(3)}&bins=1400`,
            )
            if (alive) setPeaksData(fb)
          } catch {}
        }
      }
    }, 35)
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [clip.episode_id, peaksLayer, view[0], view[1], maxEpDur])

  const liveSpansSec = useMemo<Array<[number, number]>>(() => {
    if (drag?.kind === 'handle') {
      return drag.curSpans.map(([a, b]) => [a / sr, b / sr])
    }
    return clip.spans.map(([a, b]) => [a / sr, b / sr])
  }, [drag, clip.spans, sr])

  const secToX = useCallback(
    (sec: number, width: number) => ((sec - view[0]) / Math.max(0.05, view[1] - view[0])) * width,
    [view],
  )
  const xToSec = useCallback(
    (x: number, width: number) => view[0] + (x / Math.max(1, width)) * (view[1] - view[0]),
    [view],
  )

  // 绘制主 Canvas（60fps Retina 高清）
  useEffect(() => {
    const canvas = canvasRef.current
    const wrap = wrapRef.current
    if (!canvas || !wrap) return
    const rect = wrap.getBoundingClientRect()
    const w = Math.max(300, Math.floor(rect.width))
    const h = 186
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr
      canvas.height = h * dpr
      canvas.style.width = `${w}px`
      canvas.style.height = `${h}px`
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const rulerH = 22
    const ostBandH = 20
    const waveTop = rulerH + 6
    const waveBottom = h - ostBandH - 4
    const waveMid = (waveTop + waveBottom) / 2
    const waveHalfH = (waveBottom - waveTop) * 0.46

    // 1. 背景
    ctx.fillStyle = dark ? '#0c0f17' : '#f1f0ec'
    ctx.fillRect(0, 0, w, h)

    // 2. 时间标尺刻度
    const spanDur = view[1] - view[0]
    const step = spanDur > 40 ? 5 : spanDur > 18 ? 2 : spanDur > 7 ? 1 : 0.5
    ctx.fillStyle = dark ? '#131724' : '#e9e7e1'
    ctx.fillRect(0, 0, w, rulerH)
    ctx.strokeStyle = dark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.09)'
    ctx.fillStyle = dark ? '#8a94ad' : '#5f5970'
    ctx.font = '10px "Cascadia Mono", Consolas, monospace'
    ctx.textBaseline = 'middle'

    const firstTick = Math.ceil(view[0] / step) * step
    for (let t = firstTick; t <= view[1]; t += step) {
      const x = secToX(t, w)
      ctx.beginPath()
      ctx.moveTo(x, rulerH - 5)
      ctx.lineTo(x, rulerH)
      ctx.stroke()
      ctx.fillText(formatTime(t), x + 3, rulerH / 2)
      ctx.beginPath()
      ctx.moveTo(x, rulerH)
      ctx.lineTo(x, waveBottom)
      ctx.strokeStyle = dark ? 'rgba(255,255,255,0.03)' : 'rgba(0,0,0,0.035)'
      ctx.stroke()
      ctx.strokeStyle = dark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.09)'
    }

    // 中心 0dB 基线
    ctx.beginPath()
    ctx.moveTo(0, waveMid)
    ctx.lineTo(w, waveMid)
    ctx.strokeStyle = dark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.08)'
    ctx.stroke()

    // 3. 保留 spans 绿色底衬 + 挖除间隙斜纹
    for (let i = 0; i < liveSpansSec.length; i++) {
      const [s0, s1] = liveSpansSec[i]
      const x0 = Math.max(0, secToX(s0, w))
      const x1 = Math.min(w, secToX(s1, w))
      if (x1 > x0) {
        ctx.fillStyle = dark ? 'rgba(62, 207, 142, 0.11)' : 'rgba(27, 127, 82, 0.10)'
        ctx.fillRect(x0, waveTop, x1 - x0, waveBottom - waveTop)
      }
      if (i + 1 < liveSpansSec.length) {
        const g0 = secToX(s1, w)
        const g1 = secToX(liveSpansSec[i + 1][0], w)
        if (g1 > g0) {
          ctx.fillStyle = dark ? 'rgba(224, 82, 99, 0.08)' : 'rgba(198, 57, 75, 0.07)'
          ctx.fillRect(g0, waveTop, g1 - g0, waveBottom - waveTop)
          ctx.save()
          ctx.beginPath()
          ctx.rect(g0, waveTop, g1 - g0, waveBottom - waveTop)
          ctx.clip()
          ctx.strokeStyle = dark ? 'rgba(224, 82, 99, 0.22)' : 'rgba(198, 57, 75, 0.2)'
          for (let sx = g0 - 140; sx < g1 + 40; sx += 10) {
            ctx.beginPath()
            ctx.moveTo(sx, waveBottom)
            ctx.lineTo(sx + 60, waveTop)
            ctx.stroke()
          }
          ctx.restore()
        }
      }
    }

    // 4. 邻句淡紫色虚线框
    ctx.save()
    ctx.setLineDash([4, 3])
    for (const nb of neighbors) {
      if (nb.end_sec < view[0] || nb.start_sec > view[1]) continue
      const x0 = secToX(nb.start_sec, w)
      const x1 = secToX(nb.end_sec, w)
      ctx.strokeStyle = dark ? 'rgba(157, 124, 216, 0.42)' : 'rgba(110, 77, 173, 0.42)'
      ctx.fillStyle = dark ? 'rgba(157, 124, 216, 0.06)' : 'rgba(110, 77, 173, 0.05)'
      ctx.fillRect(x0, waveTop + 4, Math.max(4, x1 - x0), waveBottom - waveTop - 8)
      ctx.strokeRect(x0, waveTop + 4, Math.max(4, x1 - x0), waveBottom - waveTop - 8)
    }
    ctx.restore()

    // 5. 全视口波形峰值绘制（保留块内高亮，上下文及挖除区柔灰）
    if (peaksData && peaksData.peaks.length > 0) {
      const pk = peaksData.peaks
      const pDur = peaksData.end_sec - peaksData.start_sec
      const n = pk.length
      const barW = Math.max(1.2, (w / n) * (pDur / spanDur))
      for (let i = 0; i < n; i++) {
        const t = peaksData.start_sec + ((i + 0.5) / n) * pDur
        if (t < view[0] || t > view[1]) continue
        const x = secToX(t, w)
        const [lo, hi] = pk[i]
        const amp = Math.max(Math.abs(lo), Math.abs(hi))
        const barH = Math.max(1.5, amp * waveHalfH * 2)
        const inSpan = liveSpansSec.some(([a, b]) => t >= a && t <= b)
        const isPast = t <= playheadSec
        if (inSpan) {
          ctx.fillStyle = isPast ? (dark ? '#54e2a4' : '#1b7f52') : (dark ? '#9d7cd8' : '#6e4dad')
        } else {
          ctx.fillStyle = dark ? 'rgba(130, 140, 165, 0.34)' : 'rgba(100, 95, 118, 0.28)'
        }
        ctx.fillRect(x - barW * 0.4, waveMid - barH / 2, Math.max(1.2, barW * 0.78), barH)
      }
    }

    // 6. 框选暗紫阴影（用于在保留块内挖除/拆分）
    const activeSel =
      drag?.kind === 'select'
        ? ([Math.min(drag.anchorSec, drag.curSec), Math.max(drag.anchorSec, drag.curSec)] as [number, number])
        : selectionSec
    if (activeSel && activeSel[1] - activeSel[0] > 0.02) {
      const sx0 = secToX(activeSel[0], w)
      const sx1 = secToX(activeSel[1], w)
      ctx.fillStyle = dark ? 'rgba(240, 180, 91, 0.22)' : 'rgba(168, 104, 20, 0.18)'
      ctx.fillRect(sx0, waveTop, sx1 - sx0, waveBottom - waveTop)
      ctx.strokeStyle = dark ? '#f0b45b' : '#a86814'
      ctx.lineWidth = 1.5
      ctx.strokeRect(sx0, waveTop, sx1 - sx0, waveBottom - waveTop)
    }

    // 7. 保留段边缘亮绿边框 + 拖拽手柄
    for (const [s0, s1] of liveSpansSec) {
      const x0 = secToX(s0, w)
      const x1 = secToX(s1, w)
      ctx.strokeStyle = dark ? '#3ecf8e' : '#1b7f52'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.moveTo(x0, waveTop)
      ctx.lineTo(x0, waveBottom)
      ctx.moveTo(x1, waveTop)
      ctx.lineTo(x1, waveBottom)
      ctx.stroke()

      // 左右边缘顶部与中部小抓手
      ctx.fillStyle = dark ? '#3ecf8e' : '#1b7f52'
      ctx.fillRect(x0 - 3, waveMid - 14, 6, 28)
      ctx.fillRect(x1 - 3, waveMid - 14, 6, 28)
    }

    // 8. 底层 OST 金色标注带
    ctx.fillStyle = dark ? '#141720' : '#eceae3'
    ctx.fillRect(0, h - ostBandH, w, ostBandH)
    for (const reg of ostRegions) {
      if (reg.end_sec < view[0] || reg.start_sec > view[1]) continue
      const ox0 = Math.max(0, secToX(reg.start_sec, w))
      const ox1 = Math.min(w, secToX(reg.end_sec, w))
      ctx.fillStyle = reg.is_vocal_bgm
        ? dark ? 'rgba(240, 180, 91, 0.28)' : 'rgba(168, 104, 20, 0.22)'
        : dark ? 'rgba(240, 180, 91, 0.15)' : 'rgba(168, 104, 20, 0.12)'
      ctx.fillRect(ox0, h - ostBandH + 2, Math.max(3, ox1 - ox0), ostBandH - 4)
      ctx.fillStyle = dark ? '#f5c77e' : '#8d5409'
      ctx.font = '10.5px "Segoe UI", sans-serif'
      ctx.fillText(`🎵 ${reg.track_title}`, ox0 + 6, h - ostBandH / 2 + 1)
    }

    // 9. 实时红色播放指针
    if (playheadSec >= view[0] && playheadSec <= view[1]) {
      const px = secToX(playheadSec, w)
      ctx.strokeStyle = '#e05263'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.moveTo(px, rulerH)
      ctx.lineTo(px, waveBottom)
      ctx.stroke()
      ctx.fillStyle = '#e05263'
      ctx.beginPath()
      ctx.moveTo(px - 5, rulerH)
      ctx.lineTo(px + 5, rulerH)
      ctx.lineTo(px, rulerH + 7)
      ctx.closePath()
      ctx.fill()
    }
  }, [dark, view, peaksData, liveSpansSec, neighbors, ostRegions, drag, selectionSec, playheadSec, secToX])

  // 鼠标滚轮以光标为中心缩放视野
  function handleWheel(e: React.WheelEvent) {
    e.preventDefault()
    const wrap = wrapRef.current
    if (!wrap) return
    const rect = wrap.getBoundingClientRect()
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const curSpan = view[1] - view[0]
    const anchor = view[0] + ratio * curSpan
    const factor = e.deltaY > 0 ? 1.22 : 0.82
    const nextSpan = Math.max(0.8, Math.min(75, curSpan * factor))
    let n0 = anchor - ratio * nextSpan
    let n1 = n0 + nextSpan
    if (n0 < 0) {
      n0 = 0
      n1 = Math.min(maxEpDur, nextSpan)
    }
    if (n1 > maxEpDur) {
      n1 = maxEpDur
      n0 = Math.max(0, n1 - nextSpan)
    }
    setView([n0, n1])
  }

  function findHitTarget(clientX: number, clientY: number) {
    const wrap = wrapRef.current
    if (!wrap) return { sec: 0, edge: null as { spanIdx: number; side: 'left' | 'right' } | null, inRuler: false }
    const rect = wrap.getBoundingClientRect()
    const x = clientX - rect.left
    const y = clientY - rect.top
    const sec = Math.max(0, Math.min(maxEpDur, xToSec(x, rect.width)))
    for (let i = 0; i < clip.spans.length; i++) {
      const [s0, s1] = clip.spans[i]
      if (Math.abs(x - secToX(s0 / sr, rect.width)) <= 8) return { sec, edge: { spanIdx: i, side: 'left' as const }, inRuler: y <= 24 }
      if (Math.abs(x - secToX(s1 / sr, rect.width)) <= 8) return { sec, edge: { spanIdx: i, side: 'right' as const }, inRuler: y <= 24 }
    }
    return { sec, edge: null, inRuler: y <= 24 }
  }

  function handleMouseDown(e: React.MouseEvent) {
    if (e.button === 1 || e.shiftKey) {
      setDrag({ kind: 'pan', startX: e.clientX, origView: view })
      return
    }
    if (e.button !== 0) return
    const { sec, edge, inRuler } = findHitTarget(e.clientX, e.clientY)
    if (edge) {
      setDrag({ kind: 'handle', spanIdx: edge.spanIdx, side: edge.side, origSpans: clip.spans, curSpans: clip.spans.map((x) => [...x]) })
      return
    }
    if (inRuler) {
      onSeekPlay(sec, 'context')
      return
    }
    setDrag({ kind: 'select', anchorSec: sec, curSec: sec })
  }

  function handleMouseMove(e: React.MouseEvent) {
    const wrap = wrapRef.current
    if (!wrap) return
    const rect = wrap.getBoundingClientRect()
    if (!drag) {
      const hit = findHitTarget(e.clientX, e.clientY)
      setHoverInfo(hit.edge ? '左右拖动调整边界（支持直接拖进灰化上下文）' : hit.inRuler ? '点击时间标尺直接从该秒试听原片' : '')
      return
    }
    if (drag.kind === 'pan') {
      const dxSec = -((e.clientX - drag.startX) / Math.max(1, rect.width)) * (drag.origView[1] - drag.origView[0])
      const span = drag.origView[1] - drag.origView[0]
      let n0 = Math.max(0, drag.origView[0] + dxSec)
      let n1 = n0 + span
      if (n1 > maxEpDur) {
        n1 = maxEpDur
        n0 = Math.max(0, n1 - span)
      }
      setView([n0, n1])
      return
    }
    const sec = Math.max(0, Math.min(maxEpDur, xToSec(e.clientX - rect.left, rect.width)))
    if (drag.kind === 'handle') {
      const sample = Math.round(sec * sr)
      const next = drag.origSpans.map((p) => [...p] as [number, number])
      const target = next[drag.spanIdx]
      const minGap = Math.round(0.08 * sr)
      if (drag.side === 'left') {
        const minBound = drag.spanIdx > 0 ? next[drag.spanIdx - 1][1] + Math.round(0.05 * sr) : 0
        target[0] = Math.max(minBound, Math.min(target[1] - minGap, sample))
      } else {
        const maxBound = drag.spanIdx + 1 < next.length ? next[drag.spanIdx + 1][0] - Math.round(0.05 * sr) : Math.round(maxEpDur * sr)
        target[1] = Math.min(maxBound, Math.max(target[0] + minGap, sample))
      }
      setDrag({ ...drag, curSpans: next })
    } else if (drag.kind === 'select') {
      setDrag({ ...drag, curSec: sec })
    }
  }

  function handleMouseUp() {
    if (!drag) return
    if (drag.kind === 'handle') {
      if (JSON.stringify(drag.curSpans) !== JSON.stringify(drag.origSpans)) {
        onCommitSpans(drag.curSpans, 'drag_edge')
      }
    } else if (drag.kind === 'select') {
      const a = Math.min(drag.anchorSec, drag.curSec)
      const b = Math.max(drag.anchorSec, drag.curSec)
      if (b - a >= 0.04) {
        onSelectionChange([a, b])
      } else {
        onSelectionChange(null)
        const inClip = liveSpansSec.some(([s0, s1]) => drag.curSec >= s0 && drag.curSec <= s1)
        onSeekPlay(drag.curSec, inClip ? 'edl' : 'context')
      }
    }
    setDrag(null)
  }

  // 生成浮在挖除缝隙与邻句框上的快捷操作按钮坐标
  const widthPx = wrapRef.current?.clientWidth || 800
  const gapButtons = liveSpansSec.slice(0, -1).map((seg, i) => {
    const midSec = (seg[1] + liveSpansSec[i + 1][0]) / 2
    const leftPct = ((midSec - view[0]) / Math.max(0.1, view[1] - view[0])) * 100
    return { idx: i, leftPct }
  }).filter((g) => g.leftPct > 3 && g.leftPct < 97)

  const neighborButtons = neighbors
    .filter((nb) => nb.end_sec > view[0] && nb.start_sec < view[1])
    .map((nb) => {
      const midSec = (Math.max(view[0], nb.start_sec) + Math.min(view[1], nb.end_sec)) / 2
      const leftPct = ((midSec - view[0]) / Math.max(0.1, view[1] - view[0])) * 100
      return { ...nb, leftPct }
    })
    .filter((b) => b.leftPct > 2 && b.leftPct < 98)

  const windows = clip.score?.windows || []
  function winColor(sc: number): string {
    if (sc >= 0.62) return 'var(--keep)'
    if (sc >= 0.45) return 'var(--accent)'
    if (sc >= 0.30) return 'var(--amber)'
    return 'var(--crimson)'
  }

  return (
    <div className="studio-panel overflow-hidden flex flex-col shrink-0">
      {/* 顶部声纹热力条 + 视口摘要 */}
      <div className="px-3 py-1.5 border-b flex items-center justify-between gap-3 text-[11px]" style={{ background: 'var(--bg-elevated)' }}>
        <div className="flex items-center gap-2 min-w-0">
          <span className="tabular font-semibold" style={{ color: 'var(--accent-ink)' }}>
            {formatTime(clip.start_sec)} – {formatTime(clip.end_sec)}
          </span>
          <span className="pill tabular">净长 {clip.duration.toFixed(2)}s</span>
          {clip.spans.length > 1 && <span className="pill pill-amber">{clip.spans.length} 段拼接</span>}
          {clip.ost_hit_title && <span className="pill pill-amber">🎵 {clip.ost_hit_title}</span>}
          {hoverInfo && <span className="text-[11px] truncate" style={{ color: 'var(--text-muted)' }}>{hoverInfo}</span>}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {windows.length > 0 && (
            <div className="flex items-center gap-0.5 mr-2" title="片内滑窗声纹相似度热力">
              {windows.map((w, idx) => (
                <span
                  key={idx}
                  style={{ width: 10, height: 6, borderRadius: 2, background: winColor(w.score) }}
                  title={`${w.start.toFixed(1)}s–${w.end.toFixed(1)}s: ${w.score.toFixed(3)}`}
                />
              ))}
            </div>
          )}
          <button
            className="s-btn s-btn-ghost s-btn-xs"
            onClick={() => {
              const pad = Math.max(3.8, Math.min(8.0, clip.duration * 0.55))
              setView([Math.max(0, clip.start_sec - pad), Math.min(maxEpDur, clip.end_sec + pad)])
            }}
            title="重置视野聚焦当前片段 (±4s 上下文)"
          >
            聚焦视口
          </button>
        </div>
      </div>

      {/* Canvas 主体 + 浮层快捷操作 */}
      <div
        ref={wrapRef}
        className="relative select-none overflow-hidden"
        style={{ height: 186, cursor: drag?.kind === 'pan' ? 'grabbing' : drag?.kind === 'handle' ? 'ew-resize' : 'crosshair' }}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          setHoverInfo('')
          if (drag) handleMouseUp()
        }}
      >
        <canvas ref={canvasRef} className="block w-full h-full" />

        {/* 挖除缝隙上方的“恢复衔接”按钮 */}
        {gapButtons.map((g) => (
          <button
            key={g.idx}
            type="button"
            onMouseDown={(e) => e.stopPropagation()}
            onClick={() => {
              const merged = clip.spans.map((x) => [...x] as [number, number])
              merged[g.idx] = [merged[g.idx][0], merged[g.idx + 1][1]]
              merged.splice(g.idx + 1, 1)
              onCommitSpans(merged, 'restore_gap')
            }}
            style={{
              position: 'absolute',
              left: `${g.leftPct}%`,
              top: 30,
              transform: 'translateX(-50%)',
              background: 'var(--bg-panel)',
              borderColor: 'var(--crimson-border)',
              color: 'var(--crimson)',
            }}
            className="px-1.5 py-0.5 text-[10px] rounded border shadow-sm hover:opacity-90"
            title="取消该段挖除并重新衔接"
          >
            恢复衔接
          </button>
        ))}

        {/* 灰化上下文里邻句上方的“+ 拼入”按钮 */}
        {neighborButtons.map((nb) => (
          <button
            key={nb.id}
            type="button"
            onMouseDown={(e) => e.stopPropagation()}
            onClick={() => onMergeNeighbor(nb.id)}
            style={{
              position: 'absolute',
              left: `${nb.leftPct}%`,
              top: 30,
              transform: 'translateX(-50%)',
              maxWidth: Math.max(72, widthPx * 0.16),
              background: 'var(--bg-panel)',
              borderColor: 'var(--accent-border)',
              color: 'var(--accent-ink)',
            }}
            className="px-1.5 py-0.5 text-[10px] rounded border shadow-sm truncate hover:opacity-95"
            title={`将相邻句 (${nb.score?.toFixed(2) ?? '-'}) 拼入当前片段：${nb.text}`}
          >
            + 拼入{nb.text ? ` · ${nb.text.slice(0, 8)}` : ''}
          </button>
        ))}
      </div>
    </div>
  )
}
