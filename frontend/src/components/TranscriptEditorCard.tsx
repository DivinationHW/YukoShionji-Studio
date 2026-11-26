import { AlertTriangle, Check, CheckCircle2, MicVocal, Save } from 'lucide-react'
import { STATUS_LABELS } from '../api'
import type { Clip } from '../types'

interface Props {
  clip: Clip | null
  textDraft: string
  textDirty: boolean
  busy: boolean
  onTextChange: (next: string) => void
  onSelectText: (textId: string) => void
  onSaveText: (confirm: boolean) => void
  onConfirmAndKeep: () => void
  onOpenTts: (text: string) => void
}

export default function TranscriptEditorCard({
  clip,
  textDraft,
  textDirty,
  busy,
  onTextChange,
  onSelectText,
  onSaveText,
  onConfirmAndKeep,
  onOpenTts,
}: Props) {
  const activeText = clip?.text || null
  const canConfirmKeep = Boolean(clip && textDraft.trim() && !busy)

  return (
    <div className="studio-panel p-3.5 flex flex-col gap-2.5 flex-1 min-h-0">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold">日语台词文本</span>
          {activeText ? (
            <span className={`pill ${activeText.status === 'human_confirmed' ? 'pill-keep' : 'pill-accent'}`}>
              {STATUS_LABELS[activeText.status] || activeText.status}
            </span>
          ) : (
            <span className="pill">待识别</span>
          )}
          {textDirty && <span className="pill pill-amber">未保存</span>}
        </div>

        <div className="flex items-center gap-1.5">
          {clip && clip.texts.length > 1 && (
            <select
              value={activeText?.id || ''}
              onChange={(e) => onSelectText(e.target.value)}
              className="py-1 px-2 text-xs max-w-[200px]"
              title="切换多源文本候选（Whisper / 字幕 / 人工修改）"
            >
              {clip.texts.map((t) => (
                <option key={t.id} value={t.id}>
                  {STATUS_LABELS[t.status] || t.status} · {t.content.slice(0, 14) || '(空)'}
                </option>
              ))}
            </select>
          )}
          <button
            className="s-btn s-btn-secondary s-btn-xs"
            disabled={!textDraft.trim()}
            onClick={() => onOpenTts(textDraft.trim())}
            title="携带当前台词跳转本机 Style-Bert-VITS2 试音台"
          >
            <MicVocal size={12} /> 试音台测试
          </button>
          <button className="s-btn s-btn-sm" disabled={!clip || !textDirty || busy} onClick={() => onSaveText(false)}>
            <Save size={12} /> 保存修改
          </button>
          <button
            className="s-btn s-btn-keep s-btn-sm"
            disabled={!canConfirmKeep}
            onClick={onConfirmAndKeep}
            title="原子确认台词文本并同时标记保留 (Enter)"
          >
            <CheckCircle2 size={13} /> 确认台词并保留 <kbd className="kbd-cap">Enter</kbd>
          </button>
        </div>
      </div>

      {activeText && activeText.checks.length > 0 && (
        <div className="px-2.5 py-1.5 rounded-lg text-[11px] flex flex-wrap gap-x-3 gap-y-1" style={{ background: 'var(--amber-soft)', color: 'var(--amber)' }}>
          {activeText.checks.map((ck, i) => (
            <span key={i} className="flex items-center gap-1">
              <AlertTriangle size={12} /> {ck}
            </span>
          ))}
        </div>
      )}

      <textarea
        value={textDraft}
        onChange={(e) => onTextChange(e.target.value)}
        placeholder={clip ? '在此输入或校对日语台词（确认后按 Enter 一键入库）…' : '请从左侧选择一条片段'}
        disabled={!clip}
        rows={3}
        className="w-full flex-1 font-ja text-base leading-relaxed resize-none"
      />

      {activeText?.status === 'human_confirmed' && !textDirty && (
        <div className="flex items-center gap-1 text-[11px]" style={{ color: 'var(--keep)' }}>
          <Check size={12} /> 已完成人工逐字确认（编辑波形边界不会丢失此台词）
        </div>
      )}
    </div>
  )
}
