async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`/api/v1${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!resp.ok) {
    let msg = `${resp.status} ${resp.statusText}`
    try {
      const data = await resp.json()
      if (data?.detail) msg = String(data.detail)
    } catch {
      // 忽略非 JSON 错误体
    }
    throw new Error(msg)
  }
  return resp.json() as Promise<T>
}

export const api = <T>(path: string) => request<T>(path)
export const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) })
export const put = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PUT', body: body === undefined ? undefined : JSON.stringify(body) })
export const patch = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: 'PATCH', body: body === undefined ? undefined : JSON.stringify(body) })
export const del = <T>(path: string) => request<T>(path, { method: 'DELETE' })

export async function pickLocalPath(params: {
  mode: 'folder' | 'file'
  title?: string
  file_kind?: 'any' | 'media' | 'audio' | 'subtitle'
  initial_dir?: string
}): Promise<string | null> {
  const res = await post<{ cancelled: boolean; path: string | null }>('/system/pick-path', params)
  return res.cancelled ? null : res.path
}

export async function openLocalFolder(path: string): Promise<void> {
  await post('/system/open-folder', { path })
}

export function episodeLabel(name?: string | null): string {
  if (!name) return ''
  const bracket = name.match(/\[(\d{2,3}(?:v\d)?)\]/)
  if (bracket) return `EP.${bracket[1]}`
  const ep = name.match(/(?:EP?|#)\s*(\d{2,3})/i)
  if (ep) return `EP.${ep[1]}`
  return name.replace(/\.[^.]+$/, '')
}

export function formatTime(sec: number): string {
  const s = Math.max(0, sec)
  const min = Math.floor(s / 60)
  const rem = s - min * 60
  return `${String(min).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`
}

export function formatTotalDuration(sec: number): string {
  const s = Math.max(0, Math.round(sec))
  const m = Math.floor(s / 60)
  const r = s % 60
  return m > 0 ? `${m}m ${String(r).padStart(2, '0')}s` : `${r}s`
}

export const LAYER_LABELS: Record<string, string> = {
  raw: '原声',
  vocal: '干声',
  ost_clean: 'OST净声',
  override: '单句特调',
}

export const STATUS_LABELS: Record<string, string> = {
  pending: '待审',
  keep: '保留',
  hold: '暂存',
  reject: '剔除',
  queued: '排队中',
  running: '执行中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
  machine_draft: 'Whisper 识别草稿',
  subtitle_draft: '外挂字幕匹配',
  human_edited: '人工修改未确认',
  human_confirmed: '人工逐字确认',
}

export const KIND_LABELS: Record<string, string> = {
  import: '媒体扫描导入',
  prepare_episode: '整集母版与540p代理准备',
  build_vocal_layer: '整集人声干声分离',
  build_ost_layer: '整集OST无损抵消与提纯',
  detect: 'VAD与声纹整句切分',
  score: '角色声纹相似度评估',
  transcribe: 'Whisper 日语识别',
  export: '训练数据集快照导出',
}
