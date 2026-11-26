export type StageId = 'episodes' | 'audition' | 'export' | 'tts' | 'engine'
export type ReviewStatus = 'pending' | 'keep' | 'reject' | 'hold'
export type AudioLayer = 'raw' | 'vocal' | 'ost_clean' | 'override'
export type ThemeMode = 'light' | 'dark' | 'system'
export type DeviceMode = 'auto' | 'cuda' | 'cpu'
export type PurityGrade = 'clean' | 'mild' | 'bgm'

export interface TrackInfo {
  stream_index: number
  codec: string
  language: string | null
  sample_rate: number
  channels: number
  duration: number
  start_time: number
}

export interface EpisodeAssets {
  has_raw: boolean
  has_vocal: boolean
  has_ost_clean: boolean
  has_proxy: boolean
  has_peaks_raw: boolean
  has_peaks_vocal: boolean
  has_peaks_ost_clean: boolean
}

export interface Episode {
  id: string
  path: string
  name: string
  fingerprint: string
  size: number
  duration: number
  has_video: boolean
  video_start_sec: number
  audio_track: number
  audio_sr: number
  audio_channels: number
  audio_start_sec: number
  tracks: TrackInfo[]
  track_confirmed: boolean
  available: boolean
  clip_count: number
  ost_region_count: number
  assets: EpisodeAssets
}

export interface OstRegion {
  id: string
  episode_id: string
  start_sample: number
  end_sample: number
  start_sec: number
  end_sec: number
  album_name: string
  track_title: string
  is_vocal_bgm: boolean
  snr_mad: number
  suppression_db: number | null
}

export interface OstTrackEntry {
  track: number
  title: string
  display_title: string
  start_sec: number
  is_vocal_bgm: boolean
}

export interface OstLibrary {
  ost_dir: string
  ready: boolean
  album_count: number
  track_count: number
  vocal_track_count: number
  albums: Array<{
    album: string
    path: string
    track_count: number
    tracks: OstTrackEntry[]
  }>
}

export interface PurityInfo {
  grade: PurityGrade
  side_mid_db: number
  floor_db: number
  snr_db: number
  sbr_db?: number
  raw_grade?: PurityGrade
  peak_dbfs?: number
  clipping?: boolean
  speech_ratio?: number
  is_purified?: boolean
  layer?: string
}

export interface TextItem {
  id: string
  clip_id: string
  content: string
  status: 'machine_draft' | 'subtitle_draft' | 'human_edited' | 'human_confirmed'
  source: 'whisper' | 'subtitle' | 'human'
  segments: Array<{ start: number; end: number; text: string }>
  checks: string[]
  created_at: string
}

export interface ScoreWindow {
  start: number
  end: number
  score: number
}

export interface ScoreInfo {
  score: number
  windows: ScoreWindow[]
  reference_revision: number
  stale: boolean
}

export interface Clip {
  id: string
  episode_id: string
  episode_name: string
  episode_fingerprint: string
  episode_duration: number
  has_video: boolean
  audio_sr: number
  audio_channels: number
  spans: Array<[number, number]>
  start_sample: number
  end_sample: number
  sample_count: number
  start_sec: number
  end_sec: number
  duration: number
  layer: AudioLayer
  override_path: string | null
  override_op: string | null
  spans_hash: string
  ost_hit_title: string | null
  boundary_warning: boolean
  purity: PurityInfo | null
  status: ReviewStatus
  overlap: boolean
  note: string
  reviewed_at: string | null
  text: TextItem | null
  texts: TextItem[]
  score: ScoreInfo | null
  speaker_drop: boolean
  edit_cursor: number
  can_undo: boolean
  can_redo: boolean
  archived: boolean
  created_at: string
  updated_at: string
}

export interface ClipNeighbor {
  id: string
  position: 'prev' | 'next'
  spans: Array<[number, number]>
  start_sample: number
  end_sample: number
  start_sec: number
  end_sec: number
  duration: number
  score: number | null
  status: ReviewStatus
  layer: AudioLayer
  text: string
}

export interface ReferenceItem {
  id: string
  path: string
  name: string
  fingerprint: string
  enabled: boolean
  available: boolean
  created_at: string
}

export interface Job {
  id: string
  kind: string
  resource_id: string
  clip_id: string | null
  queue: 'cpu' | 'gpu'
  priority: number
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number
  message: string
  error: string | null
  device: string | null
  payload: Record<string, any>
  result: Record<string, any> | null
  created_at: string
  finished_at: string | null
}

export interface VadParameters {
  threshold: number
  min_speech_ms: number
  min_silence_ms: number
  pad_ms: number
  max_speech_seconds: number
  merge_gap_ms?: number
  use_vocal_separation?: boolean
}

export interface AppSettings {
  theme: ThemeMode
  device_mode: DeviceMode
  speaker_batch_size: 1 | 4 | 8 | 16
  transcribe_min_score: number
  proxy_height: 540 | 720
  ost_library_dir: string
  vad: VadParameters
  source_root: string
  default_sources_dir: string
  default_sources_count: number
  default_references_dir: string
  default_references_count: number
  workspace_directory: string
  episodes_directory: string
  exports_directory: string
}

export interface CorpusAnalytics {
  kept: {
    count: number
    natural_count?: number
    purified_count?: number
    ost_clean_count?: number
    total_duration: number
    avg_duration: number
    overlap_count: number
    empty_text_count: number
    duration_buckets: Array<{
      key: string
      label: string
      min: number
      max: number
      count: number
      duration: number
    }>
    prosody: {
      questions: number
      exclamations: number
      statements: number
      avg_chars_per_sec: number
    }
    episode_splits: Array<{
      episode_id: string
      name: string
      count: number
      duration: number
      split: 'train' | 'validation'
    }>
    advisories: Array<{ level: 'info' | 'amber' | 'keep'; text: string }>
  }
  potential: {
    pending_total: number
    hold_total?: number
    high_conf_count: number
    high_conf_duration: number
    sweet_spot_count: number
    sweet_spot_duration: number
    unprocessed_episodes: number
  }
}

export interface ExportRecord {
  id: string
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  options: {
    sample_rate: 'original' | number
    channels: 'original' | number
    bit_depth: number
    audio_only: boolean
    include_purified?: boolean
    speaker_name?: string
  }
  directory: string
  report: {
    counts?: {
      snapshot: number
      exported: number
      natural?: number
      purified?: number
      excluded: number
      merged: number
      train: number
      validation: number
    }
    validation_available?: boolean
    validation_note?: string
    excluded?: Array<{ clip_id: string; reason: string; message: string }>
  } | null
  created_at: string
}

export interface HealthInfo {
  status: string
  app: string
  version: string
  counts: {
    episodes: number
    sources: number
    clips: number
    kept: number
    kept_duration: number
    confirmed_texts: number
    references: number
    ost_regions: number
  }
  jobs: Record<string, number>
  reference_revision: number
  reset_counter: number
}

export interface StudioViewProps {
  episodes: Episode[]
  settings: AppSettings | null
  health: HealthInfo | null
  tick: number
  dark: boolean
  refresh: () => void
  notify: (message: string) => void
  navigate: (stage: StageId) => void
  onSettingsSaved: (next: AppSettings) => void
}
