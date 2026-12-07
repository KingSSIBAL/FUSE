import js from '@eslint/js';
import globals from 'globals';
import vitest from '@vitest/eslint-plugin';
import boundaries from 'eslint-plugin-boundaries';
import jsxA11y from 'eslint-plugin-jsx-a11y';
import reactHooks from 'eslint-plugin-react-hooks';
import reactRefresh from 'eslint-plugin-react-refresh';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  {
    ignores: [
      'dist', 'coverage', 'reports', '.stryker-tmp', 'stryker.config.mjs',
      'playwright-report', 'test-results', 'src-tauri',
      'src/api/generated/**', 'src/bindings.ts',
    ],
  },
  {
    extends: [js.configs.recommended, ...tseslint.configs.strictTypeChecked],
    files: ['e2e/**/*.ts', 'e2e-tauri/**/*.ts', '*.config.ts'],
    languageOptions: {
      ecmaVersion: 2022,
      globals: { ...globals.node, ...globals.browser },
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    rules: {
      '@typescript-eslint/restrict-template-expressions': [
        'error',
        { allowNumber: true, allowBoolean: true, allowNullish: true, allowAny: false },
      ],
      '@typescript-eslint/no-confusing-void-expression': [
        'error',
        { ignoreArrowShorthand: true, ignoreVoidOperator: true },
      ],
      '@typescript-eslint/no-unnecessary-condition': 'off',
    },
  },
  {
    extends: [js.configs.recommended, ...tseslint.configs.strictTypeChecked, jsxA11y.flatConfigs.recommended],
    files: ['src/**/*.{ts,tsx}'],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    plugins: { boundaries, 'react-hooks': reactHooks, 'react-refresh': reactRefresh },
    settings: {
      'import/resolver': {
        alias: { map: [['@', './src']], extensions: ['.ts', '.tsx', '.js', '.jsx'] },
        node: { extensions: ['.ts', '.tsx', '.js', '.jsx'] },
      },
      'boundaries/legacy-warnings': false,
      'boundaries/include': ['src/**/*'],
      'boundaries/elements': [
        { type: 'app', pattern: 'src/{App.tsx,main.tsx}', mode: 'full' },
        { type: 'stages', pattern: 'src/stages/**', mode: 'full' },
        { type: 'features', pattern: 'src/features/*/**', capture: ['feature'], mode: 'full' },
        { type: 'components', pattern: 'src/{components,charts}/**', mode: 'full' },
        { type: 'state', pattern: 'src/{state,hooks,context}/**', mode: 'full' },
        { type: 'core', pattern: 'src/{api,schemas,lib,test}/**', mode: 'full' },
        { type: 'core', pattern: 'src/bindings.ts', mode: 'full' },
      ],
    },
    rules: {
      ...reactHooks.configs.recommended.rules,
      'max-lines': ['error', { max: 600, skipBlankLines: true, skipComments: true }],
      'max-len': [
        'error',
        {
          code: 120,
          ignoreStrings: true,
          ignoreTemplateLiterals: true,
          ignoreRegExpLiterals: true,
          ignoreUrls: true,
          ignoreComments: true,
        },
      ],
      'no-restricted-imports': [
        'error',
        {
          paths: [
            { name: 'recharts', message: 'Banned by GEMINI.md §2; use VegaChart / vega-embed.' },
            { name: 'plotly', message: 'Banned by GEMINI.md §2; use VegaChart / vega-embed.' },
            { name: 'plotly.js', message: 'Banned by GEMINI.md §2; use VegaChart / vega-embed.' },
            { name: '@xyflow/react', message: 'Banned by GEMINI.md §2; use Mantine + @dnd-kit.' },
            { name: 'reactflow', message: 'Banned by GEMINI.md §2; use Mantine + @dnd-kit.' },
            { name: 'react-flow-renderer', message: 'Banned by GEMINI.md §2; use Mantine + @dnd-kit.' },
            { name: 'framer-motion', message: 'Banned by GEMINI.md §2; use CSS transitions (120-200ms ease-out).' },
          ],
        },
      ],
      'react-refresh/only-export-components': ['warn', { allowConstantExport: true }],
      'boundaries/dependencies': [
        'error',
        {
          default: 'disallow',
          rules: [
            { from: 'app', allow: ['app', 'stages', 'features', 'components', 'state', 'core'] },
            { from: 'stages', allow: ['stages', 'features', 'components', 'state', 'core'] },
            {
              from: 'features',
              allow: [
                { element: { type: 'features', captured: { feature: '{{from.captured.feature}}' } } },
                'components', 'state', 'core',
              ],
            },
            { from: 'components', allow: ['components', 'state', 'core'] },
            { from: 'state', allow: ['state', 'core'] },
            { from: 'core', allow: ['core'] },
          ],
        },
      ],
      '@typescript-eslint/restrict-template-expressions': [
        'error',
        { allowNumber: true, allowBoolean: true, allowNullish: true, allowAny: false },
      ],
      '@typescript-eslint/no-misused-promises': ['error', { checksVoidReturn: { attributes: false } }],
      '@typescript-eslint/no-confusing-void-expression': [
        'error',
        { ignoreArrowShorthand: true, ignoreVoidOperator: true },
      ],
      '@typescript-eslint/no-duplicate-type-constituents': 'off',
      '@typescript-eslint/no-unnecessary-condition': 'off',
      '@typescript-eslint/no-dynamic-delete': 'off',
      '@typescript-eslint/no-deprecated': 'off',
      'no-restricted-globals': [
        'error',
        {
          name: 'fetch',
          message: 'Use Orval-generated functions from @/api/generated/endpoints instead of raw fetch.',
        },
      ],
      'no-restricted-properties': [
        'error',
        {
          object: 'globalThis',
          property: 'fetch',
          message: 'Use Orval-generated functions from @/api/generated/endpoints instead of globalThis.fetch.',
        },
        {
          object: 'window',
          property: 'fetch',
          message: 'Use Orval-generated functions from @/api/generated/endpoints instead of window.fetch.',
        },
      ],
    },
  },
  {
    files: ['src/api/client.ts', 'src/api/sse.ts'],
    rules: {
      'no-restricted-globals': 'off',
      'no-restricted-properties': 'off',
    },
  },
  {
    files: ['src/**/*.test.{ts,tsx}', 'src/test/**/*.{ts,tsx}'],
    rules: {
      'no-restricted-globals': 'off',
      'no-restricted-properties': 'off',
      'max-lines': 'off',
      'boundaries/dependencies': 'off',
      '@typescript-eslint/no-non-null-assertion': 'off',
      '@typescript-eslint/no-empty-function': 'off',
      '@typescript-eslint/unbound-method': 'off',
      '@typescript-eslint/require-await': 'off',
      '@typescript-eslint/no-extraneous-class': 'off',
      '@typescript-eslint/no-unnecessary-type-assertion': 'off',
      '@typescript-eslint/no-unnecessary-type-arguments': 'off',
      '@typescript-eslint/no-invalid-void-type': 'off',
      '@typescript-eslint/no-confusing-void-expression': 'off',
      '@typescript-eslint/use-unknown-in-catch-callback-variable': 'off',
      '@typescript-eslint/no-unnecessary-type-conversion': 'off',
    },
  },
  {
    files: ['src/**/*.test.{ts,tsx}'],
    plugins: { '@vitest': vitest },
    rules: {
      'max-lines-per-function': ['error', { max: 120, skipBlankLines: true, skipComments: true }],
      '@typescript-eslint/no-unsafe-assignment': 'error',
      '@typescript-eslint/no-unsafe-member-access': 'error',
      '@typescript-eslint/no-unsafe-call': 'error',
      '@typescript-eslint/no-unsafe-return': 'error',
      '@typescript-eslint/no-unsafe-argument': 'error',
      'no-restricted-properties': [
        'error',
        {
          object: 'ApiClient',
          property: 'prototype',
          message: 'Do not spy on ApiClient.prototype; use typed MSW handlers instead.',
        },
      ],
      '@vitest/no-restricted-matchers': [
        'error',
        {
          toBeTruthy: 'Avoid toBeTruthy(); assert explicit DOM presence, visibility, text, or value instead.',
        },
      ],
    },
  },
);
