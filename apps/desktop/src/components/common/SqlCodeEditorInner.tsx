import React, { useMemo, useRef } from 'react';
import CodeMirror, { EditorView, keymap, oneDark, oneDarkHighlightStyle } from '@uiw/react-codemirror';
import { sql } from '@codemirror/lang-sql';
import { useUIStore } from '@/state/useUIStore';

export interface SqlCodeEditorProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit?: (() => void) |
  undefined;
  ariaLabel: string;
  placeholder?: string |
  undefined;
}

const wcagDarkTheme = (() => {
  const rules = oneDarkHighlightStyle.module?.getRules() ?? '';
  const spec: Record<string, Record<string, string>> = {
    '.cm-gutters, .cm-placeholder': { color: '#909aab' },
  };
  for (const line of rules.split('\n')) {
    const match = /^(\.[^\s{]+)\s*\{([^}]*)\}/.exec(line.trim());
    if (!match?.[1] || !match[2]) continue;
    const body = match[2].toLowerCase();
    if (body.includes('#e06c75')) spec[`& ${match[1]}`] = { color: '#f08088' };
    else if (body.includes('#7d8799')) spec[`& ${match[1]}`] = { color: '#909aab' };
  }
  return [oneDark, EditorView.theme(spec, { dark: true })];
})();

export default function SqlCodeEditorInner({
  value,
  onChange,
  onSubmit,
  ariaLabel,
  placeholder
}: SqlCodeEditorProps): React.JSX.Element {
  const theme = useUIStore((s) => s.theme);
  const submitRef = useRef(onSubmit);
  submitRef.current = onSubmit;
  const extensions = useMemo(
    () => [
      sql(),
      EditorView.contentAttributes.of({ 'aria-label': ariaLabel }),
      keymap.of([{
        key: 'Mod-Enter',
        run: () => {
          submitRef.current?.();
          return true;
        }
      }])
    ],
    [ariaLabel]
  );

  return (
    <CodeMirror
      value={value}
      height="56px"
      theme={theme === 'light'
        ? 'light'
        : wcagDarkTheme}
      extensions={extensions}
      {...(placeholder !== undefined
        ? { placeholder }
        : {})}
      basicSetup={{
        lineNumbers: false,
        foldGutter: false,
        highlightActiveLine: false
      }}
      onChange={onChange}
      className="flex-1 font-mono text-xs bg-background border border-border focus-within:border-ring rounded overflow-hidden"
    />
  );
}
