# YukoShionji Studio v4.0 架构与维护规范

## 1. 核心架构：整集时间轴 EDL（Timeline-First Architecture）

V4.0 彻底废除了 V1–V3“把每个片段实体化为独立碎 WAV/JSON/MP4”的重资产缓存模式，转向专业非编工作站 **EDL（剪辑决策表）**：

```text
app/
├── __init__.py                 # 版本声明 (__version__ = "4.0.0")
├── __main__.py                 # 单实例锁与 uvicorn 入口
├── config.py                   # 路径常量、目录保护、默认配置
├── api.py                      # FastAPI 装配工厂与回环/同源校验
├── core/
│   ├── db.py                   # V4 正交 Schema（episodes / ost_regions / clips / clip_edits / clip_texts / clip_scores）
│   ├── errors.py               # NotFoundError / ConflictError / ValidationError
│   └── migrate_v3_to_v4.py     # 带热备份、硬链接资产与严格对账断言的 V3->V4 迁移器
├── store/
│   ├── __init__.py             # Store 门面
│   ├── common.py               # 48kHz 绝对区间工具（normalize / excise / split / spans_hash）
│   ├── episodes.py             # 整集素材与 ost_regions 区间标注
│   ├── clips.py                # 纯 EDL 坐标、clip_edits 撤销栈（与台词/审核彻底正交）
│   ├── references.py           # 参考声纹库与 reference_revision 管理
│   └── jobs.py                 # 精简任务查询与自动滚动清理（保留最近 500 条）
├── media/
│   ├── ffmpeg.py               # FFprobe/FFmpeg 探测、安全写入保护、线程取消
│   ├── episode_assets.py       # 整集 raw/vocal/ost_clean + 540p 短 GOP proxy.mp4 + 二进制波形金字塔 (peaks_*.bin)
│   ├── edl_stream.py           # 零落盘内存 PCM 窗口流、EDL 5ms 交叉淡化拼接与 16kHz 模型直供
│   └── purity.py               # 物理 SBR 与实时声学纯净度计算
├── dsp/
│   └── ost_canceller.py        # 无损 OST 曲库扫描、8kHz 批量 GCC-PHAT + 两级 MIMO/Ducking 抵消 + RoFormer 对齐
├── engines/                    # 物理隔离推理沙箱接口（Silero / VoxBlink2 / Whisper / .venv-purify / .venv-sbv2）
├── services/
│   ├── runner.py               # 精简 8 类粗粒度持久任务调度器
│   ├── exporter.py             # 按 EDL 坐标一次性渲染导出包
│   └── subtitles.py            # SRT / ASS / VTT 解析与时间轴交集映射
└── routers/                    # 模块化 API（episodes / clips / references / exports / tts / system）
```

## 2. 关键设计原则

1. **原始资产绝对只读**：`data/sources/`、`data/references/`、`data/models/`、`data/exports/` 严禁任何业务写入；测试必须隔离在系统临时目录 `--basetemp` 中运行。
2. **整集三层 1:1 采样对齐母版**：每集目录 `data/workspace/episodes/<fp>/` 共享 `raw.wav`（原声）、`vocal.wav`（RoFormer 干声）与 `ost_clean.wav`（无损 OST 抵消+干声），配合 `peaks_<layer>.bin`（200 pts/s `int16 min/max`）与 540p 无音轨短 GOP（`-g 15 -bf 0`）`proxy.mp4`，彻底消灭 `audio/`、`peaks/`、`video/` 碎片文件。
3. **正交状态与撤销模型**：`clips.spans_json` 永久使用整集绝对采样点数组 `[[s0, s1], ...]`；`clip_edits` 仅记录坐标与图层面历史，`Ctrl+Z` 1ms 响应且绝不误伤 `audio_status` 与 `clip_texts`；当 `spans_hash` 变化时 `clip_scores` 自动标为 `stale` 并防抖重算。
4. **原生 OST 物理抵消**：`ost_canceller.py` 仅对命中 `ost_regions` 的片段前后 `±4s` 上下文做 48kHz 亚采样对齐 + 2×2 MIMO 复数 EQ + 4 频段 Ducking（边界 150ms 余弦交叉淡化接回原声），无 BGM 区间 100% 比特级透传。
