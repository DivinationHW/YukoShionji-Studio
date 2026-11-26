import { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Disc3,
  Film,
  FolderOpen,
  Headphones,
  LoaderCircle,
  Music,
  Play,
  Scissors,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react'
import { api, del, episodeLabel, formatTotalDuration, patch, pickLocalPath, post, put } from '../api'
import type { AppSettings, OstLibrary, ReferenceItem, StudioViewProps } from '../types'

export default function EpisodesView({
  episodes,
  settings,
  tick,
  refresh,
  notify,
  navigate,
  onSettingsSaved,
}: StudioViewProps) {
  const [refs, setRefs] = useState<ReferenceItem[]>([])
  const [ostLib, setOstLib] = useState<OstLibrary | null>(null)
  const [ostDirDraft, setOstDirDraft] = useState(settings?.ost_library_dir || '')
  const [epImportPath, setEpImportPath] = useState(settings?.default_sources_dir || '')
  const [refImportPath, setRefImportPath] = useState(settings?.default_references_dir || '')
  const [replaceRefs, setReplaceRefs] = useState(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    api<{ revision: number; items: ReferenceItem[] }>('/references')
      .then((res) => setRefs(res.items))
      .catch(() => {})
    api<OstLibrary>('/ost/library')
      .then(setOstLib)
      .catch(() => {})
  }, [tick])

  useEffect(() => {
    if (settings) {
      if (!epImportPath) setEpImportPath(settings.default_sources_dir)
      if (!refImportPath) setRefImportPath(settings.default_references_dir)
      if (!ostDirDraft) setOstDirDraft(settings.ost_library_dir)
    }
  }, [settings])

  async function runAction(fn: () => Promise<any>, okMsg?: string) {
    setBusy(true)
    try {
      await fn()
      refresh()
      if (okMsg) notify(okMsg)
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function saveOstDir(dir: string) {
    setOstDirDraft(dir)
    try {
      const next = await patch<AppSettings>('/settings', { ost_library_dir: dir })
      onSettingsSaved(next)
      const lib = await api<OstLibrary>(`/ost/library?path=${encodeURIComponent(dir)}`)
      setOstLib(lib)
      notify(`已切换 OST 无损曲库：发现 ${lib.album_count} 张专辑 / ${lib.track_count} 首曲目`)
    } catch (e) {
      notify((e as Error).message)
    }
  }

  const readyAll = {
    raw: episodes.filter((e) => e.assets.has_raw).length,
    proxy: episodes.filter((e) => e.assets.has_proxy).length,
    vocal: episodes.filter((e) => e.assets.has_vocal).length,
    ost: episodes.filter((e) => e.assets.has_ost_clean).length,
  }

  return (
    <div className="p-4 lg:p-6 max-w-[1520px] mx-auto flex flex-col gap-5">
      {/* 顶部三块核心工作流卡片 */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* 1. 角色声纹参考库 */}
        <section className="studio-panel p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-sm flex items-center gap-2">
              <Headphones size={16} style={{ color: 'var(--accent)' }} />
              角色声纹参考锚点 ({refs.filter((r) => r.enabled).length} 启用)
            </h2>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              value={refImportPath}
              onChange={(e) => setRefImportPath(e.target.value)}
              placeholder="选择角色参考干声目录或音频文件…"
              className="flex-1 text-xs min-w-0"
            />
            <button
              className="s-btn s-btn-sm"
              onClick={async () => {
                const picked = await pickLocalPath({ mode: 'folder', title: '选择参考干声目录', initial_dir: refImportPath })
                if (picked) setRefImportPath(picked)
              }}
            >
              <FolderOpen size={13} />
            </button>
            <button
              className="s-btn s-btn-primary s-btn-sm"
              disabled={busy || !refImportPath.trim()}
              onClick={() => runAction(() => post('/references/import', { path: refImportPath.trim(), replace: replaceRefs }), '参考音频已入库并重算声纹')}
            >
              <Upload size={13} /> 导入
            </button>
          </div>
          <label className="flex items-center gap-1.5 text-[11px] cursor-pointer" style={{ color: 'var(--text-secondary)' }}>
            <input type="checkbox" checked={replaceRefs} onChange={(e) => setReplaceRefs(e.target.checked)} className="accent-[var(--accent)]" />
            导入时原子替换当前全部参考锚点（切换新角色时勾选）
          </label>
          <div className="max-h-36 overflow-y-auto divide-y text-xs">
            {refs.slice(0, 20).map((r) => (
              <div key={r.id} className="py-1.5 flex items-center justify-between gap-2">
                <label className="flex items-center gap-2 min-w-0 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={r.enabled}
                    onChange={(e) => runAction(() => patch(`/references/${r.id}`, { enabled: e.target.checked }))}
                    className="accent-[var(--accent)]"
                  />
                  <span className="truncate">{r.name}</span>
                </label>
                <button className="s-btn s-btn-ghost s-btn-icon" style={{ width: 22, height: 22 }} onClick={() => runAction(() => del(`/references/${r.id}`))}>
                  <Trash2 size={12} />
                </button>
              </div>
            ))}
          </div>
        </section>

        {/* 2. 无损 OST / OP / ED 原声曲库 */}
        <section className="studio-panel p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-sm flex items-center gap-2">
              <Music size={16} style={{ color: 'var(--amber)' }} />
              无损 OST 物理抵消曲库
            </h2>
            {ostLib?.ready ? (
              <span className="pill pill-keep">{ostLib.album_count} 张专辑 · {ostLib.track_count} 曲</span>
            ) : (
              <span className="pill">未挂载曲库</span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <input
              value={ostDirDraft}
              onChange={(e) => setOstDirDraft(e.target.value)}
              placeholder="包含 .flac + .cue 或 .wav 的原声 CD 目录…"
              className="flex-1 text-xs min-w-0"
            />
            <button
              className="s-btn s-btn-sm"
              onClick={async () => {
                const picked = await pickLocalPath({ mode: 'folder', title: '选择无损 OST 目录', initial_dir: ostDirDraft })
                if (picked) await saveOstDir(picked)
              }}
            >
              <FolderOpen size={13} />
            </button>
            <button className="s-btn s-btn-sm" onClick={() => saveOstDir(ostDirDraft)}>扫描</button>
          </div>
          <div className="max-h-28 overflow-y-auto text-[11px] flex flex-col gap-1" style={{ color: 'var(--text-secondary)' }}>
            {ostLib?.albums.map((alb) => (
              <div key={alb.album} className="px-2 py-1 rounded border flex items-center justify-between" style={{ borderColor: 'var(--border)' }}>
                <span className="truncate font-medium">{alb.album}</span>
                <span className="shrink-0 tabular">{alb.track_count} 曲</span>
              </div>
            ))}
          </div>
          <button
            className="s-btn s-btn-amber s-btn-sm mt-auto"
            disabled={busy || !ostLib?.ready || episodes.length === 0}
            onClick={() => runAction(() => post('/episodes/batch-build-ost', { ost_dir: ostDirDraft, auto_switch_pending: true }), '已将全季缺省集排入 OST 无损净声底层构建队列')}
          >
            <Sparkles size={13} /> 一键生成全季第 3 层 OST净声底盘
          </button>
        </section>

        {/* 3. 导入番剧与全季批量切分 */}
        <section className="studio-panel p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-sm flex items-center gap-2">
              <Disc3 size={16} style={{ color: 'var(--keep)' }} />
              整季番剧与底盘总览 ({episodes.length} 集)
            </h2>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              value={epImportPath}
              onChange={(e) => setEpImportPath(e.target.value)}
              placeholder="选择 BDRip MKV/MP4/FLAC 目录…"
              className="flex-1 text-xs min-w-0"
            />
            <button
              className="s-btn s-btn-sm"
              onClick={async () => {
                const picked = await pickLocalPath({ mode: 'folder', title: '选择番剧目录', initial_dir: epImportPath })
                if (picked) setEpImportPath(picked)
              }}
            >
              <FolderOpen size={13} />
            </button>
            <button
              className="s-btn s-btn-primary s-btn-sm"
              disabled={busy || !epImportPath.trim()}
              onClick={() => runAction(() => post('/episodes/import', { path: epImportPath.trim() }), '已开始扫描导入并预备 540p 代理视频')}
            >
              导入
            </button>
          </div>
          <div className="grid grid-cols-4 gap-1.5 text-center text-[11px] tabular">
            <div className="studio-subpanel py-1.5">原声<br /><strong>{readyAll.raw}/{episodes.length}</strong></div>
            <div className="studio-subpanel py-1.5">540p代理<br /><strong>{readyAll.proxy}/{episodes.length}</strong></div>
            <div className="studio-subpanel py-1.5">干声<br /><strong>{readyAll.vocal}/{episodes.length}</strong></div>
            <div className="studio-subpanel py-1.5">OST净声<br /><strong style={{ color: 'var(--keep)' }}>{readyAll.ost}/{episodes.length}</strong></div>
          </div>
          <div className="flex gap-2 mt-auto">
            <button
              className="s-btn s-btn-primary s-btn-sm flex-1"
              disabled={busy || episodes.length === 0}
              onClick={() => runAction(() => post('/episodes/batch-detect', {}), '已排队整季未切分集数执行 VAD 整句聚合')}
            >
              <Scissors size={13} /> 批量切分新导入剧集
            </button>
            <button className="s-btn s-btn-keep s-btn-sm" onClick={() => navigate('audition')}>
              进入时间轴工作台 →
            </button>
          </div>
        </section>
      </div>

      {/* 整集底盘四灯状态清单 */}
      <section className="studio-panel overflow-hidden">
        <div className="px-4 py-3 border-b flex items-center justify-between" style={{ background: 'var(--bg-elevated)' }}>
          <h3 className="font-semibold text-sm">整集媒体底盘矩阵（告别碎片文件，每集最多 4 份共享底盘）</h3>
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>全季总时长 {formatTotalDuration(episodes.reduce((s, e) => s + e.duration, 0))}</span>
        </div>
        <div className="divide-y">
          {episodes.map((ep) => (
            <div key={ep.id} className="px-4 py-3 flex flex-wrap items-center justify-between gap-3 hover:bg-[var(--row-alt)]">
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="pill pill-accent font-semibold">{episodeLabel(ep.name)}</span>
                  <span className="font-medium truncate">{ep.name}</span>
                  <span className="text-xs tabular" style={{ color: 'var(--text-muted)' }}>
                    {formatTotalDuration(ep.duration)} · {ep.clip_count} 句
                    {ep.ost_region_count > 0 ? ` · 🎵 ${ep.ost_region_count} 段OST` : ''}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className={`pill ${ep.assets.has_raw ? 'pill-keep' : ''}`}>原声 {ep.assets.has_raw ? '✔' : '·'}</span>
                <span className={`pill ${ep.assets.has_proxy ? 'pill-keep' : ''}`}>540p代理 {ep.assets.has_proxy ? '✔' : '·'}</span>
                <span className={`pill ${ep.assets.has_vocal ? 'pill-keep' : ''}`}>干声 {ep.assets.has_vocal ? '✔' : '·'}</span>
                <span className={`pill ${ep.assets.has_ost_clean ? 'pill-keep' : ''}`}>OST净声 {ep.assets.has_ost_clean ? '✔' : '·'}</span>

                {!ep.assets.has_proxy && ep.has_video && (
                  <button className="s-btn s-btn-xs" disabled={busy} onClick={() => runAction(() => post(`/episodes/${ep.id}/prepare`))}>
                    <Film size={11} /> 生成代理
                  </button>
                )}
                {!ep.assets.has_vocal && (
                  <button className="s-btn s-btn-xs" disabled={busy} onClick={() => runAction(() => post(`/episodes/${ep.id}/build-vocal`))}>
                    分离干声
                  </button>
                )}
                {ostLib?.ready && (
                  <button
                    className="s-btn s-btn-amber s-btn-xs"
                    disabled={busy}
                    onClick={() => runAction(() => post(`/episodes/${ep.id}/build-ost`, { ost_dir: ostDirDraft, auto_switch_pending: true }), `已为 ${episodeLabel(ep.name)} 排队构建 OST净声底盘`)}
                  >
                    <Sparkles size={11} /> {ep.assets.has_ost_clean ? '重洗OST' : '构建OST净声'}
                  </button>
                )}
                {ep.clip_count === 0 && (
                  <button
                    className="s-btn s-btn-primary s-btn-xs"
                    disabled={busy}
                    onClick={async () => {
                      await put(`/episodes/${ep.id}/track`, { track_index: ep.audio_track })
                      await runAction(() => post(`/episodes/${ep.id}/analysis`, { track_index: ep.audio_track }), `已排队切分 ${episodeLabel(ep.name)}`)
                    }}
                  >
                    <Play size={11} /> 切分台词
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
