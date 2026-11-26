import type { RefObject } from 'react'
import { Film, Fingerprint, Sparkles } from 'lucide-react'
import { LAYER_LABELS } from '../api'
import { useVideoSync } from '../audio/useVideoSync'
import type { Clip, Episode } from '../types'

interface Props {
  episode: Episode | null
  clip: Clip | null
  playing: boolean
  playheadSec: number
  videoRef: RefObject<HTMLVideoElement | null>
  onTogglePlay: () => void
}

/**
 * 右栏纯净整集静音锁相监视窗 + 声纹/纯净度遥测卡：
 * - 单一 <video> 绑定整集 540p 代理 MP4，切句 0ms 复用不重载
 * - 音频由左/中栏 WebAudio 时钟唯一输出，画面严格静音从属
 */
export default function EpisodeVideoMonitor({
  episode,
  clip,
  playing,
  playheadSec,
  videoRef,
  onTogglePlay,
}: Props) {
  const avOffsetSec = episode ? episode.audio_start_sec - episode.video_start_sec : 0

  useVideoSync({
    videoRef,
    episodeId: episode?.assets.has_proxy ? episode.id : undefined,
    avOffsetSec,
    playing,
    playheadSec,
  })

  return (
    <aside
      className="w-full lg:w-[310px] xl:w-[350px] shrink-0 border-t lg:border-t-0 lg:border-l p-3.5 flex flex-col gap-3.5 overflow-y-auto"
      style={{ background: 'var(--bg-panel)', borderColor: 'var(--border)' }}
    >
      <div className="flex items-center justify-between">
        <h3 className="font-semibold text-xs uppercase tracking-wider flex items-center gap-1.5" style={{ color: 'var(--text-secondary)' }}>
          <Film size={14} style={{ color: 'var(--accent)' }} />
          整集锁相口型监视器
        </h3>
        {episode?.assets.has_proxy && <span className="pill pill-keep">540p 秒切就绪</span>}
      </div>

      {/* 整集代理视频播放器 */}
      <div className="studio-subpanel overflow-hidden flex flex-col">
        {episode?.assets.has_proxy ? (
          <>
            <video
              ref={videoRef}
              key={episode.id}
              muted
              playsInline
              preload="auto"
              src={`/api/v1/episodes/${episode.id}/proxy.mp4`}
              onClick={onTogglePlay}
              onDoubleClick={(e) => e.currentTarget.requestFullscreen?.()}
              onVolumeChange={(e) => {
                if (!e.currentTarget.muted) e.currentTarget.muted = true
              }}
              onLoadedData={(e) => {
                const target = Math.max(0, playheadSec + avOffsetSec)
                e.currentTarget.currentTime = target
              }}
              title="单击联动播停 · 双击全屏 · 音频由无损时间轴唯一输出"
              className="w-full aspect-video bg-black object-contain cursor-pointer"
            />
            <div
              className="px-2.5 py-1 text-[10.5px] flex items-center justify-between"
              style={{ background: 'var(--bg-elevated)', color: 'var(--text-muted)' }}
            >
              <span>整集代理视频已与无损波形锁相</span>
              <span>双击全屏</span>
            </div>
          </>
        ) : (
          <div className="aspect-video flex flex-col items-center justify-center gap-2 p-4 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
            <Film size={24} />
            <span>{episode?.has_video ? '该集尚未生成 540p 代理视频（可前往“整集与底盘”一键准备）' : '纯音频素材'}</span>
          </div>
        )}
      </div>

      {/* 当前声纹评分卡 */}
      {clip?.score && (
        <div className="studio-subpanel p-3 flex flex-col gap-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5" style={{ color: 'var(--text-secondary)' }}>
              <Fingerprint size={13} style={{ color: 'var(--accent)' }} />
              角色声纹相似度
            </span>
            <strong className="tabular text-sm" style={{ color: 'var(--accent-ink)' }}>
              {clip.score.score.toFixed(4)}
            </strong>
          </div>
          <div className="flex items-center justify-between text-[11px]" style={{ color: 'var(--text-muted)' }}>
            <span>参考集 v{clip.score.reference_revision}</span>
            {clip.score.stale ? (
              <span className="pill pill-amber">边界已变 · 重算排队中</span>
            ) : (
              <span>坐标与分值同步</span>
            )}
          </div>
        </div>
      )}

      {/* 声学纯净度 & 图层遥测卡 */}
      {clip && (
        <div className="studio-subpanel p-3 flex flex-col gap-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5" style={{ color: 'var(--text-secondary)' }}>
              <Sparkles size={13} style={{ color: 'var(--keep)' }} />
              当前激活音轨层
            </span>
            <span className="pill pill-accent">{LAYER_LABELS[clip.layer] || clip.layer}</span>
          </div>

          {clip.purity && (
            <div className="grid grid-cols-2 gap-1.5 pt-1 text-[11px] tabular">
              <div className="px-2 py-1 rounded border flex justify-between" style={{ borderColor: 'var(--border)' }}>
                <span style={{ color: 'var(--text-muted)' }}>信噪比</span>
                <span>{clip.purity.snr_db} dB</span>
              </div>
              <div className="px-2 py-1 rounded border flex justify-between" style={{ borderColor: 'var(--border)' }}>
                <span style={{ color: 'var(--text-muted)' }}>峰值电平</span>
                <span>{clip.purity.peak_dbfs ?? '-'} dBFS</span>
              </div>
              {clip.purity.sbr_db !== undefined && (
                <div className="px-2 py-1 rounded border flex justify-between col-span-2" style={{ borderColor: 'var(--border)' }}>
                  <span style={{ color: 'var(--text-muted)' }}>物理人声/BGM SBR</span>
                  <span>{clip.purity.sbr_db} dB ({clip.purity.raw_grade})</span>
                </div>
              )}
            </div>
          )}

          <p className="text-[11px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
            快捷键：按 <kbd className="kbd-cap">1</kbd> 原声 · <kbd className="kbd-cap">2</kbd> 干声 ·{' '}
            <kbd className="kbd-cap">3</kbd> OST净声，播放中可无缝盲听切换。
          </p>
        </div>
      )}
    </aside>
  )
}
