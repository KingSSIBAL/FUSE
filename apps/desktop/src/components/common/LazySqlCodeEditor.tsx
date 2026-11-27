import React, { Suspense } from 'react';
import { ErrorBoundary } from 'react-error-boundary';
import type { SqlCodeEditorProps } from './SqlCodeEditorInner';

const SqlCodeEditorInner = React.lazy(() => import('./SqlCodeEditorInner'));

export function LazySqlCodeEditor(props: SqlCodeEditorProps): React.JSX.Element {
  const fallback = (
    <textarea
      rows={2}
      value={props.value}
      onChange={(e) => props.onChange(e.target.value)}
      onKeyDown={(e) => {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
          e.preventDefault();
          props.onSubmit?.();
        }
      }}
      aria-label={props.ariaLabel}
      placeholder={props.placeholder}
      className="flex-1 font-mono text-xs text-primary bg-background border border-border focus-visible:border-ring focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded px-2.5 py-1.5 resize-y"
    />
  );
  return (
    <ErrorBoundary fallback={fallback}>
      <Suspense fallback={fallback}>
        <SqlCodeEditorInner {...props} />
      </Suspense>
    </ErrorBoundary>
  );
}
