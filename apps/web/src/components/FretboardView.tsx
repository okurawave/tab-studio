import { useStudioStore } from '../store/useStudioStore';
import { resolveDisplayPosition, stringLabel } from '../utils/music';

const INLAYS = new Set([3, 5, 7, 9, 12, 15, 17, 19, 21, 24]);
const NUT_X = 48;
const BOARD_W = 760;
const TOP = 26;

function fretCenter(fret: number, fretCount: number): number {
  const span = BOARD_W - NUT_X - 18;
  if (fret <= 0) {
    return NUT_X - 16;
  }
  return NUT_X + ((fret - 0.5) / fretCount) * span;
}

function stringY(stringIndex: number, stringCount: number): number {
  const bottom = 168;
  if (stringCount <= 1) {
    return (TOP + bottom) / 2;
  }
  return TOP + ((stringIndex - 1) * (bottom - TOP)) / (stringCount - 1);
}

export function FretboardView() {
  const project = useStudioStore((state) => state.project);
  const playheadMs = useStudioStore((state) => state.playheadMs);
  const selectedTrackId = useStudioStore((state) => state.selectedTrackId);
  const track = project?.tracks.find((item) => item.trackId === selectedTrackId) ?? project?.tracks[0];
  if (!project || !track) {
    return <section className="flex flex-1 items-center justify-center text-sm text-studio-muted">指板はトラック作成後に表示されます</section>;
  }
  const profile = track.instrumentProfile;
  const assignments = track.fingeringLayers[track.activeGenerationMode]?.assignments;
  const transpose = project.practiceState.transposeSemitones;
  const height = 196;
  const sounding = track.events.filter((event) => playheadMs >= event.onsetMs && playheadMs < event.onsetMs + event.durationMs);
  const upcoming = track.events
    .filter((event) => event.onsetMs > playheadMs && event.onsetMs < playheadMs + 700)
    .sort((a, b) => a.onsetMs - b.onsetMs)
    .slice(0, 4);

  return (
    <section className="min-w-0 flex-1 overflow-x-auto bg-[#141920] px-3 py-2" aria-label="指板">
      <div className="mb-1 flex items-center justify-between text-xs text-studio-muted">
        <span>
          {track.name} · {profile.stringCount}弦 · カポ {profile.capoFret || 'なし'}
          {transpose !== 0 ? ` · 表示 ${transpose > 0 ? `+${transpose}` : transpose}` : ''}
        </span>
        <span>先読みは枠線</span>
      </div>
      <svg data-testid="fretboard" viewBox={`0 0 ${BOARD_W} ${height}`} className="h-40 w-full min-w-[640px]">
        <rect x="0" y="16" width={BOARD_W} height="176" rx="8" fill="#5a3b24" />
        <rect x="8" y="22" width={BOARD_W - 16} height="164" fill="#c7a36a" />
        <rect x={NUT_X - 4} y="22" width="6" height="164" fill="#f4efe6" />
        {Array.from({ length: profile.fretCount }, (_, index) => {
          const fret = index + 1;
          const x = NUT_X + (fret / profile.fretCount) * (BOARD_W - NUT_X - 12);
          return <line key={fret} x1={x} x2={x} y1="22" y2="186" stroke="#8d6a3f" strokeWidth={fret === 12 ? 3 : 1.4} />;
        })}
        {Array.from({ length: profile.stringCount }, (_, index) => {
          const stringIndex = index + 1;
          const y = stringY(stringIndex, profile.stringCount);
          const thickness = 1 + ((profile.stringCount - stringIndex) / profile.stringCount) * 2.4;
          return (
            <g key={stringIndex} data-testid={`string-${stringIndex}`}>
              <line x1="18" x2={BOARD_W - 10} y1={y} y2={y} stroke="#24180f" strokeWidth={thickness} />
              <text x="8" y={y + 4} fill="#f4efe6" fontSize="11">
                {stringLabel(profile, stringIndex)}
              </text>
            </g>
          );
        })}
        {Array.from(INLAYS)
          .filter((fret) => fret <= profile.fretCount)
          .map((fret) => {
            const x = fretCenter(fret, profile.fretCount);
            const mid = (stringY(1, profile.stringCount) + stringY(profile.stringCount, profile.stringCount)) / 2;
            if (fret === 12 || fret === 24) {
              return (
                <g key={fret}>
                  <circle cx={x} cy={mid - 18} r="5" fill="#f3e2c2" opacity="0.85" />
                  <circle cx={x} cy={mid + 18} r="5" fill="#f3e2c2" opacity="0.85" />
                </g>
              );
            }
            return <circle key={fret} cx={x} cy={mid} r="5" fill="#f3e2c2" opacity="0.8" />;
          })}
        {profile.capoFret > 0 ? (
          <rect
            x={fretCenter(profile.capoFret, profile.fretCount) - 8}
            y="20"
            width="10"
            height="168"
            rx="2"
            fill="#d4554a"
            opacity="0.9"
          />
        ) : null}
        {upcoming.map((event) => {
          const position = resolveDisplayPosition(event.pitchMidi, assignments?.[event.eventId], profile, transpose);
          if (!position) {
            return null;
          }
          return (
            <circle
              key={`next-${event.eventId}`}
              data-testid={`fret-next-${event.eventId}`}
              cx={fretCenter(position.fret, profile.fretCount)}
              cy={stringY(position.stringIndex, profile.stringCount)}
              r="8"
              fill="none"
              stroke="#79b8ff"
              strokeWidth="2"
            />
          );
        })}
        {sounding.map((event) => {
          const position = resolveDisplayPosition(event.pitchMidi, assignments?.[event.eventId], profile, transpose);
          if (!position) {
            return null;
          }
          const y = stringY(position.stringIndex, profile.stringCount);
          return (
            <g key={event.eventId} data-testid={`fret-dot-${event.eventId}`}>
              <circle cx={fretCenter(position.fret, profile.fretCount)} cy={y} r="9" fill="#e0a15a" />
              <text x={fretCenter(position.fret, profile.fretCount)} y={y + 3} textAnchor="middle" fontSize="10" fill="#1a120c">
                {position.relativeFret}
              </text>
            </g>
          );
        })}
      </svg>
    </section>
  );
}
