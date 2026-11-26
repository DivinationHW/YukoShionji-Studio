import { useCallback, useEffect, useRef, useState } from 'react'
import type { AudioLayer } from '../types'

interface CachedBuffer {
  key: string
  episodeId: string
  layer: string
  winStart: number
  winEnd: number
  buffer: AudioBuffer
  usedAt: number
}

export interface TimelineAudioState {
  playing: boolean
  mode: 'edl' | 'context'
  playheadSec: number
  loading: boolean
  error: string
}

interface SegmentPlan {
  bufStart: number
  bufEnd: number
  epStart: number
  epEnd: number
  ctxStart: number
  ctxDuration: number
}

const CACHE_MAX = 14

/**
 * WebAudio EDL 时间轴播放与多图层无缝热切引擎：
 * - 单一 AudioContext 硬件高精度时钟
 * - 支持 EDL 成片跳播（跨挖除段 5ms 等功率交叉淡化）与 C 键原片直通播放
 * - 播放中按下 1/2/3/4 实时热切换底盘层不中断连贯听感
 */
export function useTimelineAudio() {
  const ctxRef = useRef<AudioContext | null>(null)
  const cacheRef = useRef<CachedBuffer[]>([])
  const sourcesRef = useRef<AudioBufferSourceNode[]>([])
  const rafRef = useRef<number>(0)

  // 运行时播放调度状态
  const playMetaRef = useRef<{
    active: boolean
    mode: 'edl' | 'context'
    episodeId: string
    layer: AudioLayer
    sr: number
    spansSec: Array<[number, number]>
    ctxBaseTime: number
    plans: SegmentPlan[]
    totalDuration: number
    loop: boolean
    cursorSec: number
    lastUiEmit: number
  }>({
    active: false,
    mode: 'edl',
    episodeId: '',
    layer: 'vocal',
    sr: 48000,
    spansSec: [],
    ctxBaseTime: 0,
    plans: [],
    totalDuration: 0,
    loop: false,
    cursorSec: 0,
    lastUiEmit: 0,
  })

  const [state, setState] = useState<TimelineAudioState>({
    playing: false,
    mode: 'edl',
    playheadSec: 0,
    loading: false,
    error: '',
  })

  function ensureAudioCtx(): AudioContext {
    if (!ctxRef.current) {
      ctxRef.current = new AudioContext()
    }
    if (ctxRef.current.state === 'suspended') {
      ctxRef.current.resume().catch(() => {})
    }
    return ctxRef.current
  }

  function stopNodes() {
    for (const src of sourcesRef.current) {
      try {
        src.onended = null
        src.stop()
        src.disconnect()
      } catch {
        // 忽略已结束节点
      }
    }
    sourcesRef.current = []
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current)
      rafRef.current = 0
    }
  }

  const pause = useCallback((silent = false) => {
    const meta = playMetaRef.current
    if (meta.active && ctxRef.current) {
      const elapsed = ctxRef.current.currentTime - meta.ctxBaseTime
      meta.cursorSec = mapElapsedToEpSec(meta.plans, elapsed) ?? meta.cursorSec
    }
    meta.active = false
    stopNodes()
    if (!silent) {
      setState((prev) => ({ ...prev, playing: false, playheadSec: meta.cursorSec }))
    }
  }, [])

  const fetchWindowBuffer = useCallback(
    async (
      episodeId: string,
      layer: AudioLayer,
      reqStart: number,
      reqEnd: number,
      overrideClipId?: string,
    ): Promise<{ buffer: AudioBuffer; winStart: number; winEnd: number }> => {
      const ac = ensureAudioCtx()

      if (layer === 'override' && overrideClipId) {
        const key = `override:${overrideClipId}`
        const hit = cacheRef.current.find((c) => c.key === key)
        if (hit) {
          hit.usedAt = performance.now()
          return { buffer: hit.buffer, winStart: reqStart, winEnd: reqEnd }
        }
        const resp = await fetch(`/api/v1/clips/${overrideClipId}/override-pcm`)
        if (!resp.ok) throw new Error('加载单句特调音频失败')
        const arr = await resp.arrayBuffer()
        const decoded = await ac.decodeAudioData(arr)
        cacheRef.current.push({
          key,
          episodeId,
          layer,
          winStart: reqStart,
          winEnd: reqStart + decoded.duration,
          buffer: decoded,
          usedAt: performance.now(),
        })
        if (cacheRef.current.length > CACHE_MAX) {
          cacheRef.current.sort((a, b) => a.usedAt - b.usedAt)
          cacheRef.current.shift()
        }
        return { buffer: decoded, winStart: reqStart, winEnd: reqStart + decoded.duration }
      }

      // 优先复用包含目标范围的整集缓存窗口
      const hit = cacheRef.current.find(
        (c) =>
          c.episodeId === episodeId &&
          c.layer === layer &&
          c.winStart <= reqStart + 0.05 &&
          c.winEnd >= reqEnd - 0.05,
      )
      if (hit) {
        hit.usedAt = performance.now()
        return { buffer: hit.buffer, winStart: hit.winStart, winEnd: hit.winEnd }
      }

      // 预扩展窗口 ±12s，切换邻句或扩边时实现 0ms 缓存命中
      const winStart = Math.max(0, Math.floor((reqStart - 10) * 10) / 10)
      const winEnd = Math.min(winStart + 115, Math.ceil((reqEnd + 10) * 10) / 10)
      const url = `/api/v1/episodes/${episodeId}/pcm?layer=${layer}&start=${winStart.toFixed(3)}&end=${winEnd.toFixed(3)}`
      const resp = await fetch(url)
      if (!resp.ok) {
        let msg = `读取 ${layer} 音轨失败`
        try {
          const j = await resp.json()
          if (j?.detail) msg = j.detail
        } catch {}
        throw new Error(msg)
      }
      const arr = await resp.arrayBuffer()
      const decoded = await ac.decodeAudioData(arr)
      const key = `${episodeId}:${layer}:${winStart.toFixed(2)}-${winEnd.toFixed(2)}`
      cacheRef.current.push({
        key,
        episodeId,
        layer,
        winStart,
        winEnd: winStart + decoded.duration,
        buffer: decoded,
        usedAt: performance.now(),
      })
      if (cacheRef.current.length > CACHE_MAX) {
        cacheRef.current.sort((a, b) => a.usedAt - b.usedAt)
        cacheRef.current.shift()
      }
      return { buffer: decoded, winStart, winEnd: winStart + decoded.duration }
    },
    [],
  )

  const playSegments = useCallback(
    async (opts: {
      episodeId: string
      layer: AudioLayer
      sr: number
      spansSec: Array<[number, number]>
      mode: 'edl' | 'context'
      startAtSec?: number
      contextEndSec?: number
      loop?: boolean
      overrideClipId?: string
    }) => {
      stopNodes()
      const ac = ensureAudioCtx()
      const spans = opts.spansSec
      if (!spans.length) return

      const minEp = spans[0][0]
      const maxEp = spans[spans.length - 1][1]
      const reqStart = opts.mode === 'context' ? Math.max(0, opts.startAtSec ?? Math.max(0, minEp - 4)) : minEp
      const reqEnd = opts.mode === 'context' ? Math.max(reqStart + 2, opts.contextEndSec ?? maxEp + 6) : maxEp

      setState((prev) => ({ ...prev, loading: true, error: '', mode: opts.mode }))
      try {
        const { buffer, winStart } = await fetchWindowBuffer(
          opts.episodeId,
          opts.layer,
          reqStart,
          reqEnd,
          opts.overrideClipId,
        )

        const plans: SegmentPlan[] = []
        let cursorCtx = 0
        const startFrom = opts.startAtSec ?? (opts.mode === 'edl' ? minEp : reqStart)

        if (opts.layer === 'override' && opts.mode === 'edl') {
          const offsetInBuf = Math.max(0, Math.min(buffer.duration - 0.02, startFrom - minEp))
          const dur = Math.max(0.02, buffer.duration - offsetInBuf)
          plans.push({
            bufStart: offsetInBuf,
            bufEnd: buffer.duration,
            epStart: minEp + offsetInBuf,
            epEnd: maxEp,
            ctxStart: 0,
            ctxDuration: dur,
          })
          cursorCtx = dur
        } else if (opts.mode === 'context') {
          const bufS = Math.max(0, startFrom - winStart)
          const bufE = Math.min(buffer.duration, reqEnd - winStart)
          const dur = Math.max(0.02, bufE - bufS)
          plans.push({
            bufStart: bufS,
            bufEnd: bufS + dur,
            epStart: winStart + bufS,
            epEnd: winStart + bufS + dur,
            ctxStart: 0,
            ctxDuration: dur,
          })
          cursorCtx = dur
        } else {
          // EDL 多段接缝排程
          for (const [s0, s1] of spans) {
            if (s1 <= startFrom) continue
            const segS = Math.max(s0, startFrom)
            const dur = s1 - segS
            if (dur <= 0.005) continue
            const bufS = Math.max(0, segS - winStart)
            const bufE = Math.min(buffer.duration, s1 - winStart)
            if (bufE <= bufS + 0.002) continue
            const segDur = bufE - bufS
            plans.push({
              bufStart: bufS,
              bufEnd: bufE,
              epStart: segS,
              epEnd: segS + segDur,
              ctxStart: cursorCtx,
              ctxDuration: segDur,
            })
            cursorCtx += segDur
          }
        }

        if (!plans.length) {
          setState((prev) => ({ ...prev, loading: false, playing: false }))
          return
        }

        const now = ac.currentTime + 0.015
        const fade = 0.005
        const createdSources: AudioBufferSourceNode[] = []

        for (let i = 0; i < plans.length; i++) {
          const pl = plans[i]
          const src = ac.createBufferSource()
          src.buffer = buffer
          const gain = ac.createGain()
          const t0 = now + pl.ctxStart
          const t1 = t0 + pl.ctxDuration
          const f = Math.min(fade, pl.ctxDuration * 0.25)

          gain.gain.setValueAtTime(0.0001, t0)
          gain.gain.linearRampToValueAtTime(1.0, t0 + f)
          gain.gain.setValueAtTime(1.0, Math.max(t0 + f, t1 - f))
          gain.gain.linearRampToValueAtTime(0.0001, t1)

          src.connect(gain)
          gain.connect(ac.destination)
          src.start(t0, pl.bufStart, pl.ctxDuration)
          createdSources.push(src)
        }
        sourcesRef.current = createdSources

        const meta = playMetaRef.current
        meta.active = true
        meta.mode = opts.mode
        meta.episodeId = opts.episodeId
        meta.layer = opts.layer
        meta.sr = opts.sr
        meta.spansSec = spans
        meta.ctxBaseTime = now
        meta.plans = plans
        meta.totalDuration = cursorCtx
        meta.loop = Boolean(opts.loop)
        meta.cursorSec = plans[0].epStart

        setState({
          playing: true,
          mode: opts.mode,
          playheadSec: plans[0].epStart,
          loading: false,
          error: '',
        })

        const tickLoop = () => {
          if (!playMetaRef.current.active || !ctxRef.current) return
          const elapsed = ctxRef.current.currentTime - playMetaRef.current.ctxBaseTime
          if (elapsed >= playMetaRef.current.totalDuration) {
            if (playMetaRef.current.loop) {
              playSegments({ ...opts, startAtSec: undefined })
              return
            }
            playMetaRef.current.active = false
            stopNodes()
            const endEp = spans[0][0]
            playMetaRef.current.cursorSec = endEp
            setState((prev) => ({ ...prev, playing: false, playheadSec: endEp }))
            return
          }
          const curEp = mapElapsedToEpSec(playMetaRef.current.plans, elapsed) ?? playMetaRef.current.cursorSec
          playMetaRef.current.cursorSec = curEp
          setState((prev) => ({ ...prev, playheadSec: curEp }))
          rafRef.current = requestAnimationFrame(tickLoop)
        }
        rafRef.current = requestAnimationFrame(tickLoop)
      } catch (e) {
        setState((prev) => ({
          ...prev,
          loading: false,
          playing: false,
          error: (e as Error).message,
        }))
      }
    },
    [fetchWindowBuffer],
  )

  /** 播放中热切图层（1/2/3/4）保持当前毫秒位置不断播。 */
  const hotSwitchLayer = useCallback(
    (newLayer: AudioLayer, overrideClipId?: string) => {
      const meta = playMetaRef.current
      if (!meta.active || !ctxRef.current) return
      const curEp = mapElapsedToEpSec(meta.plans, ctxRef.current.currentTime - meta.ctxBaseTime) ?? meta.cursorSec
      playSegments({
        episodeId: meta.episodeId,
        layer: newLayer,
        sr: meta.sr,
        spansSec: meta.spansSec,
        mode: meta.mode,
        startAtSec: curEp,
        loop: meta.loop,
        overrideClipId,
      })
    },
    [playSegments],
  )

  const setPlayhead = useCallback((sec: number) => {
    playMetaRef.current.cursorSec = sec
    setState((prev) => ({ ...prev, playheadSec: sec }))
  }, [])

  const getCurrentEpTime = useCallback(() => {
    const meta = playMetaRef.current
    if (meta.active && ctxRef.current) {
      return mapElapsedToEpSec(meta.plans, ctxRef.current.currentTime - meta.ctxBaseTime) ?? meta.cursorSec
    }
    return meta.cursorSec
  }, [])

  useEffect(() => {
    return () => {
      stopNodes()
      ctxRef.current?.close().catch(() => {})
    }
  }, [])

  return {
    audioState: state,
    playSegments,
    hotSwitchLayer,
    pause,
    setPlayhead,
    getCurrentEpTime,
    prefetchWindow: fetchWindowBuffer,
  }
}

function mapElapsedToEpSec(plans: SegmentPlan[], elapsed: number): number | null {
  if (!plans.length) return null
  if (elapsed <= 0) return plans[0].epStart
  for (const pl of plans) {
    if (elapsed <= pl.ctxStart + pl.ctxDuration + 0.002) {
      const inSeg = Math.max(0, Math.min(pl.ctxDuration, elapsed - pl.ctxStart))
      return pl.epStart + inSeg
    }
  }
  return plans[plans.length - 1].epEnd
}
