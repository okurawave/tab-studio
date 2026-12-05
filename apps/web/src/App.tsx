import { Component, useEffect, type ErrorInfo, type ReactNode } from 'react';
import { AudioBridge } from './components/AudioBridge';
import { LaunchScreen } from './components/LaunchScreen';
import { Workspace } from './components/Workspace';
import { useStudioHotkeys } from './hooks/useStudioHotkeys';
import { useStudioStore } from './store/useStudioStore';

interface BoundaryProps {
  children: ReactNode;
}

interface BoundaryState {
  message: string | null;
}

class ErrorBoundary extends Component<BoundaryProps, BoundaryState> {
  state: BoundaryState = { message: null };

  static getDerivedStateFromError(error: Error): BoundaryState {
    return { message: error.message || '画面の描画で問題が起きました' };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(error, info.componentStack);
  }

  render(): ReactNode {
    if (this.state.message) {
      return (
        <div className="m-6 rounded-xl border border-studio-danger/50 bg-studio-panel p-4">
          <p className="font-medium">作業を続けられます</p>
          <p className="mt-2 text-sm text-studio-muted">{this.state.message}</p>
          <button type="button" className="mt-3 rounded bg-studio-accent px-3 py-1 text-sm text-studio-bg" onClick={() => this.setState({ message: null })}>
            戻る
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function Shell() {
  const project = useStudioStore((state) => state.project);
  const bootstrap = useStudioStore((state) => state.bootstrap);
  useStudioHotkeys();
  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);
  return (
    <>
      <AudioBridge />
      {project ? <Workspace /> : <LaunchScreen />}
    </>
  );
}

export function App() {
  return (
    <ErrorBoundary>
      <Shell />
    </ErrorBoundary>
  );
}
