import { useEffect } from 'react';
import { getAudioEngine } from '../audio/AudioEngine';
import { useStudioStore, type TransportCommand } from '../store/useStudioStore';

function runTransport(command: TransportCommand): void {
  const engine = getAudioEngine();
  switch (command) {
    case 'play':
      engine.play();
      return;
    case 'pause':
      engine.pause();
      return;
    case 'stop':
      engine.stop();
      return;
    default: {
      const _exhaustive: never = command;
      void _exhaustive;
    }
  }
}

export function AudioBridge(): null {
  const seekSerial = useStudioStore((state) => state.seekSerial);
  const transportSerial = useStudioStore((state) => state.transportSerial);

  useEffect(() => {
    const engine = getAudioEngine();
    engine.bind({
      getProject: () => useStudioStore.getState().project,
      getPlayhead: () => useStudioStore.getState().playheadMs,
      onTime: (ms) => useStudioStore.getState().setPlayheadFromEngine(ms),
      onPlaying: (playing) => useStudioStore.getState().setPlaying(playing),
    });
    return () => engine.dispose();
  }, []);

  useEffect(() => {
    getAudioEngine().seek(useStudioStore.getState().playheadMs);
  }, [seekSerial]);

  useEffect(() => {
    runTransport(useStudioStore.getState().transportCommand);
  }, [transportSerial]);

  return null;
}
