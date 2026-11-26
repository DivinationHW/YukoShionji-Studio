import { useEffect, useRef } from 'react'

/**
 * 整集轻量代理视频静音锁相引擎：
 * - 单一 <video src="/api/v1/episodes/{id}/proxy.mp4">，同集切句 0ms 复用不重载
 * - 连续播放时自然推进，遇到 EDL 挖除跳段或大幅漂移（>90ms）才毫秒瞬跳
 */
export function useVideoSync(params: {
  videoRef: React.RefObject<HTMLVideoElement | null>
  episodeId: string | undefined
  avOffsetSec: number
  playing: boolean
  playheadSec: number
}) {
  const { videoRef, episodeId, avOffsetSec, playing, playheadSec } = params
  const lastTargetRef = useRef(-1)
  const playingRef = useRef(playing)
  playingRef.current = playing

  // 切片段暂停状态下，同步画面静止帧
  useEffect(() => {
    const el = videoRef.current
    if (!el || !episodeId) return
    const target = Math.max(0, playheadSec + avOffsetSec)

    if (playing) {
      if (el.paused) {
        if (Math.abs(el.currentTime - target) > 0.08) {
          el.currentTime = target
        }
        el.play().catch(() => {})
      } else if (Math.abs(el.currentTime - target) > 0.14) {
        // 遇到 EDL 挖除跳点或剧烈偏移 -> 瞬时 seek 纠偏
        el.currentTime = target
      }
    } else {
      if (!el.paused) el.pause()
      if (Math.abs(lastTargetRef.current - target) > 0.02 || Math.abs(el.currentTime - target) > 0.05) {
        el.currentTime = target
        lastTargetRef.current = target
      }
    }
  }, [videoRef, episodeId, avOffsetSec, playing, playheadSec])
}
