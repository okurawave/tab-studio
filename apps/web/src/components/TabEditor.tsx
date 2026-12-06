import { useEffect, useRef } from 'react';
import { useStudioStore } from '../store/useStudioStore';
import { articulationSymbol, confidenceTone, confidenceToneClass } from '../utils/labels';
import { layoutMeasures, msToTick, resolveDisplayPosition, stringLabel } from '../utils/music';

const MEASURE_WIDTH = 300;
const STRING_HEIGHT = 28;
const LABEL_WIDTH = 54;
const HEADER = 24;

export function TabEditor() {
  const project = useStudioStore((state) => state.project);
  const selectedTrackId = useStudioStore((state) => state.selectedTrackId);
  const selectedEventId = useStudioStore((state) => state.selectedEventId);
  const playheadMs = useStudioStore((state) => state.playheadMs);
  const highlight = useStudioStore((state) => state.confidenceHighlight);
  const threshold = useStudioStore((state) => state.confidenceThreshold);
  const setConfidenceHighlight = useStudioStore((state) => state.setConfidenceHighlight);
  const jumpToNextLowConfidence = useStudioStore((state) => state.jumpToNextLowConfidence);
  const selectEvent = useStudioStore((state) => state.selectEvent);
  const requestSeek = useStudioStore((state) => state.requestSeek);
  const fretBuffer = useStudioStore((state) => state.fretBuffer);
  const cursorTick = useStudioStore((state) => state.cursorTick);
  const cursorStringIndex = useStudioStore((state) => state.cursorStringIndex);
  const scrollRef = useRef<HTMLDivElement>(null);

  const track = project?.tracks.find((item) => item.trackId === selectedTrackId) ?? project?.tracks[0];
  const measures = project && track ? layoutMeasures(project.timelineSync, project.mediaAsset.durationMs) : [];
  const playTick = project ? msToTick(playheadMs, project.timelineSync) : 0;

  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller || !project) {
      return;
    }
    const left = scroller.scrollLeft;
    const right = left + scroller.clientWidth;
    const targets = [xForTick(playTick, measures), xForTick(cursorTick, measures)];
    for (const x of targets) {
      if (x < left + 40 || x > right - 80) {
        scroller.scrollLeft = Math.max(0, x - scroller.clientWidth * 0.35);
      }
    }
  }, [playTick, cursorTick, project, measures]);

  if (!project || !track) {
    return <section className="flex flex-1 items-center justify-center text-sm text-studio-muted">TAB は解析後、またはトラック追加後に編集できます</section>;
  }
  const profile = track.instrumentProfile;
  const assignments = track.fingeringLayers[track.activeGenerationMode]?.assignments;
  const transpose = project.practiceState.transposeSemitones;
  const width = LABEL_WIDTH + measures.length * MEASURE_WIDTH;
  const height = HEADER + profile.stringCount * STRING_HEIGHT + 8;
  const editingLocked = transpose !== 0;

  return (
    <section className="flex min-h-0 flex-1 flex-col bg-[#10141b]">
      <div className="flex flex-wrap items-center gap-2 px-2 py-1 text-xs">
        <span className="font-medium">{track.name}</span>
        <span className="text-studio-muted">カポ {profile.capoFret || 'なし'}</span>
        {fretBuffer ? <span className="tab-num text-studio-accent">入力 {fretBuffer}</span> : null}
        {editingLocked ? <span className="text-studio-warn">移調表示中はフレット編集をロックしています</span> : null}
        <button type="button" aria-pressed={highlight} className={`rounded px-2 py-0.5 ${highlight ? 'bg-studio-warn text-studio-bg' : 'bg-studio-panel'}`} onClick={() => setConfidenceHighlight(!highlight)}>
          低信頼度ハイライト
        </button>
        <button type="button" className="rounded bg-studio-panel px-2 py-0.5" onClick={jumpToNextLowConfidence}>
          次の低信頼度へ
        </button>
        <CandidateStrip />
      </div>
      <div ref={scrollRef} data-testid="tab-editor" role="application" aria-label="TAB譜エディタ" tabIndex={0} className="min-h-0 flex-1 overflow-auto outline-none">
        <svg width={width} height={height} className="block">
          {measures.map((measure, index) => {
            const x = LABEL_WIDTH + index * MEASURE_WIDTH;
            return (
              <g key={measure.measureIndex}>
                <text x={x + 6} y="14" fill="#93a0b3" fontSize="11">
                  {measure.measureIndex + 1}
                </text>
                <line x1={x} x2={x} y1={HEADER} y2={height - 4} stroke="#343e4e" />
                {Array.from({ length: measure.numerator - 1 }, (_, beat) => {
                  const beatX = x + ((beat + 1) / measure.numerator) * MEASURE_WIDTH;
                  return <line key={beat} x1={beatX} x2={beatX} y1={HEADER} y2={height - 4} stroke="#2a3341" />;
                })}
              </g>
            );
          })}
          {Array.from({ length: profile.stringCount }, (_, index) => {
            const stringIndex = index + 1;
            const y = HEADER + index * STRING_HEIGHT + STRING_HEIGHT / 2;
            return (
              <g key={stringIndex}>
                <text x="8" y={y + 4} fill="#93a0b3" fontSize="12">
                  {stringLabel(profile, stringIndex)}
                </text>
                <line x1={LABEL_WIDTH} x2={width} y1={y} y2={y} stroke="#5c6b80" strokeWidth={1 + (profile.stringCount - stringIndex) * 0.15} />
              </g>
            );
          })}
          {track.events.map((event) => {
            const position = resolveDisplayPosition(event.pitchMidi, assignments?.[event.eventId], profile, transpose);
            if (!position) {
              return null;
            }
            const x = xForTick(event.onsetTick, measures);
            const y = HEADER + (position.stringIndex - 1) * STRING_HEIGHT + STRING_HEIGHT / 2;
            const tone = confidenceTone(event.reviewStatus, event.confidence, threshold);
            const selected = event.eventId === selectedEventId;
            const label = event.pitchMidi === null ? 'R' : event.articulations.includes('DeadNote') ? 'x' : String(position.relativeFret);
            return (
              <g
                key={event.eventId}
                data-testid={`tab-note-${event.eventId}`}
                data-fret={position.relativeFret}
                data-string={position.stringIndex}
                data-tone={highlight ? tone : 'confirmed'}
                data-status={event.reviewStatus}
                role="button"
                tabIndex={-1}
                onClick={(click) => {
                  selectEvent(event.eventId, click.shiftKey ? 'range' : 'replace');
                  requestSeek(event.onsetMs);
                }}
              >
                <rect x={x - 12} y={y - 11} width="24" height="20" fill={selected ? '#2c2418' : '#10141b'} />
                <text x={x} y={y + 4} textAnchor="middle" fontSize="14" fontFamily="ui-monospace, monospace" className={confidenceToneClass(tone, highlight)}>
                  {label}
                </text>
                {event.articulations[0] ? (
                  <text x={x + 10} y={y - 8} fontSize="9" fill="#79b8ff">
                    {articulationSymbol(event.articulations[0])}
                  </text>
                ) : null}
              </g>
            );
          })}
          {selectedEventId ? null : (
            <rect
              data-testid="tab-cursor"
              x={xForTick(cursorTick, measures) - 8}
              y={HEADER + (Math.max(1, cursorStringIndex) - 1) * STRING_HEIGHT + 6}
              width="16"
              height="16"
              fill="none"
              stroke="#e0a15a"
            />
          )}
          <line x1={xForTick(playTick, measures)} x2={xForTick(playTick, measures)} y1={HEADER - 4} y2={height} stroke="#f4efe6" strokeWidth="1.5" />
        </svg>
      </div>
    </section>
  );
}

function CandidateStrip() {
  const project = useStudioStore((state) => state.project);
  const selectedEventId = useStudioStore((state) => state.selectedEventId);
  const applyCandidate = useStudioStore((state) => state.applyCandidate);
  if (!project || !selectedEventId) {
    return null;
  }
  const hypotheses = project.hypotheses.filter(
    (hypothesis) =>
      hypothesis.targetId === selectedEventId && (hypothesis.targetType === 'MusicalEvent' || hypothesis.targetType === 'Fingering'),
  );
  if (hypotheses.length === 0) {
    return null;
  }
  return (
    <div className="flex flex-wrap items-center gap-1">
      {hypotheses.flatMap((hypothesis) =>
        hypothesis.candidates
          .slice()
          .sort((a, b) => b.confidence - a.confidence)
          .slice(0, 3)
          .map((candidate) => (
            <button
              key={candidate.candidateId}
              type="button"
              className={`rounded-full border px-2 py-0.5 ${hypothesis.selectedCandidateId === candidate.candidateId ? 'border-studio-accent text-studio-accent' : 'border-studio-line'}`}
              onClick={() => void applyCandidate(hypothesis.hypothesisId, candidate.candidateId)}
            >
              {candidate.label} {Math.round(candidate.confidence * 100)}%
            </button>
          )),
      )}
    </div>
  );
}

function xForTick(tick: number, measures: ReturnType<typeof layoutMeasures>): number {
  const measure = [...measures].reverse().find((item) => tick >= item.startTick) ?? measures[0];
  if (!measure) {
    return LABEL_WIDTH;
  }
  const fraction = (tick - measure.startTick) / Math.max(1, measure.endTick - measure.startTick);
  return LABEL_WIDTH + measure.measureIndex * MEASURE_WIDTH + fraction * MEASURE_WIDTH;
}
