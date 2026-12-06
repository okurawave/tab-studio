import { useStudioStore } from '../store/useStudioStore';

export function MixerBar() {
  const project = useStudioStore((state) => state.project);
  const selectedTrackId = useStudioStore((state) => state.selectedTrackId);
  const selectTrack = useStudioStore((state) => state.selectTrack);
  const setStemMix = useStudioStore((state) => state.setStemMix);
  const toggleStemMute = useStudioStore((state) => state.toggleStemMute);
  const toggleStemSolo = useStudioStore((state) => state.toggleStemSolo);
  const setTabSynth = useStudioStore((state) => state.setTabSynth);
  const applyBackingNoGuitar = useStudioStore((state) => state.applyBackingNoGuitar);
  const addTrack = useStudioStore((state) => state.addTrack);
  const deleteTrack = useStudioStore((state) => state.deleteTrack);
  if (!project) {
    return null;
  }
  const practice = project.practiceState;
  return (
    <section className="flex gap-2 overflow-x-auto border-t border-studio-line bg-studio-panel px-2 py-2" aria-label="ミキサー">
      <button type="button" className="shrink-0 rounded-md bg-studio-accent px-2 py-1 text-xs text-studio-bg" onClick={applyBackingNoGuitar}>
        ギター抜きバッキング
      </button>
      {project.stems.map((stem) => {
        const mix = practice.stemMix[stem.stemId] ?? { gain: 0.8, muted: false, solo: false };
        return (
          <div key={stem.stemId} className="flex w-28 shrink-0 flex-col gap-1 rounded-md bg-studio-panel-2 px-2 py-1 text-xs">
            <span className="truncate">{stem.label}</span>
            <input aria-label={`${stem.label} 音量`} type="range" min={0} max={1} step={0.01} value={mix.gain} onChange={(event) => setStemMix(stem.stemId, { gain: Number(event.target.value) })} />
            <div className="flex gap-1">
              <button type="button" aria-label={`${stem.label} ミュート`} aria-pressed={mix.muted} className={`rounded px-1.5 ${mix.muted ? 'bg-studio-danger text-studio-bg' : 'bg-studio-bg'}`} onClick={() => toggleStemMute(stem.stemId)}>
                M
              </button>
              <button type="button" aria-label={`${stem.label} ソロ`} aria-pressed={mix.solo} className={`rounded px-1.5 ${mix.solo ? 'bg-studio-warn text-studio-bg' : 'bg-studio-bg'}`} onClick={() => toggleStemSolo(stem.stemId)}>
                S
              </button>
            </div>
          </div>
        );
      })}
      <div className="flex w-28 shrink-0 flex-col gap-1 rounded-md bg-studio-panel-2 px-2 py-1 text-xs">
        <span>TAB合成</span>
        <input aria-label="TAB合成 音量" type="range" min={0} max={1} step={0.01} value={practice.tabSynthGain} onChange={(event) => setTabSynth({ tabSynthGain: Number(event.target.value) })} />
        <button type="button" aria-label="TAB合成 ミュート" aria-pressed={practice.tabSynthMuted} className={`rounded px-1.5 ${practice.tabSynthMuted ? 'bg-studio-danger text-studio-bg' : 'bg-studio-bg'}`} onClick={() => setTabSynth({ tabSynthMuted: !practice.tabSynthMuted })}>
          M
        </button>
      </div>
      <div className="flex shrink-0 flex-col gap-1 text-xs">
        {project.tracks.map((track) => (
          <button key={track.trackId} type="button" aria-pressed={track.trackId === selectedTrackId} className={`rounded px-2 py-1 text-left ${track.trackId === selectedTrackId ? 'bg-studio-accent text-studio-bg' : 'bg-studio-panel-2'}`} onClick={() => selectTrack(track.trackId)}>
            {track.name}
          </button>
        ))}
        <div className="flex gap-1">
          <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => addTrack('Guitar')}>
            +ギター
          </button>
          <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => addTrack('Bass')}>
            +ベース
          </button>
          {selectedTrackId ? (
            <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => deleteTrack(selectedTrackId)}>
              削除
            </button>
          ) : null}
        </div>
      </div>
    </section>
  );
}
