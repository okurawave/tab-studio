import { ARTICULATIONS, type TabGenerationMode } from '../types/domain';
import { articulationLabel, generationModeLabel, reviewStatusLabel } from '../utils/labels';
import { findEvent } from '../store/edits';
import { midiToNoteName, relativeFret, TUNING_PRESETS, tuningLabel } from '../utils/music';
import { useStudioStore } from '../store/useStudioStore';

export function InspectorPane() {
  const project = useStudioStore((state) => state.project);
  const selectedTrackId = useStudioStore((state) => state.selectedTrackId);
  const selectedEventId = useStudioStore((state) => state.selectedEventId);
  const setNotes = useStudioStore((state) => state.setNotes);
  const setArtist = useStudioStore((state) => state.setArtist);
  const renameTrack = useStudioStore((state) => state.renameTrack);
  const updateInstrument = useStudioStore((state) => state.updateInstrument);
  const setGenerationMode = useStudioStore((state) => state.setGenerationMode);
  const applyCandidate = useStudioStore((state) => state.applyCandidate);
  const toggleArticulation = useStudioStore((state) => state.toggleArticulation);
  const adjustBeatGrid = useStudioStore((state) => state.adjustBeatGrid);
  const copySelectionToTrack = useStudioStore((state) => state.copySelectionToTrack);
  const moveSelectionToTrack = useStudioStore((state) => state.moveSelectionToTrack);
  const addTrack = useStudioStore((state) => state.addTrack);
  const duplicateTrack = useStudioStore((state) => state.duplicateTrack);
  const deleteTrack = useStudioStore((state) => state.deleteTrack);

  if (!project) {
    return null;
  }
  const track = project.tracks.find((item) => item.trackId === selectedTrackId) ?? project.tracks[0];
  const located = selectedEventId ? findEvent(project, selectedEventId) : null;
  const assignment = track && located ? track.fingeringLayers[track.activeGenerationMode]?.assignments[located.event.eventId] : undefined;
  const hypotheses = project.hypotheses.filter((hypothesis) => located && hypothesis.targetId === located.event.eventId);
  const bpm = project.timelineSync.tempoMap[0]?.bpm ?? 120;

  return (
    <aside className="flex min-h-0 flex-col gap-3 overflow-auto border-l border-studio-line bg-studio-panel p-3 text-sm">
      <section>
        <h2 className="text-xs tracking-wide text-studio-muted uppercase">選択音符</h2>
        {located && track ? (
          <div className="mt-2 space-y-1">
            <p>
              {located.event.pitchMidi === null ? '休符' : midiToNoteName(located.event.pitchMidi)} · 信頼度 {Math.round(located.event.confidence * 100)}%
            </p>
            <p className="text-xs text-studio-muted">{reviewStatusLabel(located.event.reviewStatus)}</p>
            {assignment ? (
              <p className="tab-num text-xs">
                {assignment.stringIndex}弦 実フレット {assignment.fret} / 表示 {relativeFret(assignment.fret, track.instrumentProfile.capoFret)}
              </p>
            ) : (
              <p className="text-xs text-studio-muted">運指は未確定です</p>
            )}
            <div className="flex flex-wrap gap-1">
              {ARTICULATIONS.map((articulation) => {
                const active = located.event.articulations.includes(articulation);
                return (
                  <button key={articulation} type="button" aria-pressed={active} className={`rounded px-1.5 py-0.5 text-[11px] ${active ? 'bg-studio-accent text-studio-bg' : 'bg-studio-panel-2'}`} onClick={() => toggleArticulation(articulation)}>
                    {articulationLabel(articulation)}
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          <p className="mt-2 text-xs text-studio-muted">音符を選ぶと候補と詳細が出ます。</p>
        )}
        <div className="mt-2 space-y-1">
          {hypotheses.map((hypothesis) => (
            <div key={hypothesis.hypothesisId}>
              {hypothesis.candidates
                .slice()
                .sort((a, b) => b.confidence - a.confidence)
                .map((candidate) => (
                  <button key={candidate.candidateId} type="button" className="mb-1 block w-full rounded border border-studio-line px-2 py-1 text-left text-xs" onClick={() => void applyCandidate(hypothesis.hypothesisId, candidate.candidateId)}>
                    {candidate.label}
                    <span className="float-right text-studio-muted">{Math.round(candidate.confidence * 100)}%</span>
                  </button>
                ))}
            </div>
          ))}
        </div>
      </section>

      {track ? (
        <section className="space-y-2 border-t border-studio-line pt-3">
          <h2 className="text-xs tracking-wide text-studio-muted uppercase">トラック</h2>
          <input aria-label="トラック名" className="w-full rounded border border-studio-line bg-studio-bg px-2 py-1" value={track.name} onChange={(event) => renameTrack(track.trackId, event.target.value)} />
          <label className="block text-xs text-studio-muted">
            運指モード
            <select
              aria-label="運指モード"
              className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-2 py-1 text-sm text-studio-text"
              value={track.activeGenerationMode}
              onChange={(event) => setGenerationMode(track.trackId, event.target.value as TabGenerationMode)}
            >
              {(['OriginalReproduction', 'OptimizedFingering', 'Simplified'] as const).map((mode) => (
                <option key={mode} value={mode}>
                  {generationModeLabel(mode)}
                </option>
              ))}
            </select>
          </label>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <label>
              弦数
              <select className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-1 py-1" value={track.instrumentProfile.stringCount} onChange={(event) => void updateInstrument(track.trackId, { stringCount: Number(event.target.value) })}>
                {[4, 5, 6, 7, 8].map((count) => (
                  <option key={count} value={count}>
                    {count}
                  </option>
                ))}
              </select>
            </label>
            <label>
              フレット
              <input className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-1 py-1" type="number" min={12} max={24} value={track.instrumentProfile.fretCount} onChange={(event) => void updateInstrument(track.trackId, { fretCount: Number(event.target.value) })} />
            </label>
          </div>
          <label className="block text-xs text-studio-muted">
            チューニング · {tuningLabel(track.instrumentProfile.tuningPitches)}
            <select
              aria-label="チューニングプリセット"
              className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-2 py-1 text-sm text-studio-text"
              value={TUNING_PRESETS.find((preset) => preset.tuningPitches.join() === track.instrumentProfile.tuningPitches.join())?.id ?? ''}
              onChange={(event) => {
                const preset = TUNING_PRESETS.find((item) => item.id === event.target.value);
                if (!preset) {
                  return;
                }
                void updateInstrument(track.trackId, {
                  instrumentKind: preset.instrumentKind,
                  stringCount: preset.tuningPitches.length,
                  tuningPitches: preset.tuningPitches,
                });
              }}
            >
              <option value="">カスタム</option>
              {TUNING_PRESETS.filter((preset) => preset.instrumentKind === track.instrumentProfile.instrumentKind).map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {preset.label}
                </option>
              ))}
            </select>
          </label>
          <label className="block text-xs text-studio-muted">
            カポ
            <input className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-2 py-1 text-sm" type="number" min={0} max={track.instrumentProfile.fretCount} value={track.instrumentProfile.capoFret} onChange={(event) => void updateInstrument(track.trackId, { capoFret: Number(event.target.value) })} />
          </label>
          <div className="flex flex-wrap gap-1 text-xs">
            <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => addTrack(track.instrumentProfile.instrumentKind)}>
              トラック追加
            </button>
            <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => duplicateTrack(track.trackId)}>
              複製
            </button>
            <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => deleteTrack(track.trackId)}>
              削除
            </button>
          </div>
          {project.tracks.length > 1 ? (
            <label className="block text-xs text-studio-muted">
              選択範囲を別トラックへ
              <select
                aria-label="コピー先トラック"
                className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-2 py-1 text-sm"
                defaultValue=""
                onChange={(event) => {
                  const target = event.currentTarget.value;
                  if (!target) {
                    return;
                  }
                  copySelectionToTrack(target);
                  event.currentTarget.value = '';
                }}
              >
                <option value="">コピー…</option>
                {project.tracks
                  .filter((item) => item.trackId !== track.trackId)
                  .map((item) => (
                    <option key={item.trackId} value={item.trackId}>
                      {item.name}
                    </option>
                  ))}
              </select>
            </label>
          ) : null}
          {project.tracks.length > 1 ? (
            <label className="block text-xs text-studio-muted">
              移動
              <select
                aria-label="移動先トラック"
                className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-2 py-1 text-sm"
                defaultValue=""
                onChange={(event) => {
                  const target = event.currentTarget.value;
                  if (target) {
                    moveSelectionToTrack(target);
                    event.currentTarget.value = '';
                  }
                }}
              >
                <option value="">移動…</option>
                {project.tracks
                  .filter((item) => item.trackId !== track.trackId)
                  .map((item) => (
                    <option key={item.trackId} value={item.trackId}>
                      {item.name}
                    </option>
                  ))}
              </select>
            </label>
          ) : null}
        </section>
      ) : null}

      <section className="space-y-2 border-t border-studio-line pt-3">
        <h2 className="text-xs tracking-wide text-studio-muted uppercase">拍グリッド · {Math.round(bpm)} BPM</h2>
        <div className="flex flex-wrap gap-1 text-xs">
          <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => void adjustBeatGrid({ tempoMultiplier: 2 })}>
            テンポ ×2
          </button>
          <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => void adjustBeatGrid({ tempoMultiplier: 0.5 })}>
            テンポ ÷2
          </button>
          <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => void adjustBeatGrid({ firstBeatOffsetMs: -20 })}>
            1拍目 −20ms
          </button>
          <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => void adjustBeatGrid({ firstBeatOffsetMs: 20 })}>
            1拍目 +20ms
          </button>
        </div>
      </section>

      <section className="space-y-2 border-t border-studio-line pt-3">
        <label className="block text-xs text-studio-muted">
          アーティスト
          <input className="mt-1 w-full rounded border border-studio-line bg-studio-bg px-2 py-1 text-sm text-studio-text" value={project.artist} onChange={(event) => setArtist(event.target.value)} />
        </label>
        <label className="block text-xs text-studio-muted">
          メモ
          <textarea className="mt-1 h-16 w-full rounded border border-studio-line bg-studio-bg px-2 py-1 text-sm text-studio-text" value={project.notes} onChange={(event) => setNotes(event.target.value)} />
        </label>
        <p className="text-[11px] text-studio-muted">学習データ提供はオフです。修正はこの端末のプロジェクトにだけ残ります。</p>
      </section>
    </aside>
  );
}
