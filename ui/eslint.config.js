import js from '@eslint/js'
import globals from 'globals'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import tseslint from 'typescript-eslint'
import { defineConfig, globalIgnores } from 'eslint/config'

// fetchQuery is deprecated in TanStack Query v5 (removed next major);
// queryClient.query() has identical semantics. Keep the P1 sweep permanent.
const noFetchQuery = {
  selector: "CallExpression[callee.property.name='fetchQuery']",
  message: 'queryClient.fetchQuery is deprecated — use queryClient.query() (docs/dev/tanstack-query.md).',
}

// P8.4: a component observes server state through a factory; it does not read
// the cache imperatively. The list below is audited: each file holds one of
// three deliberate patterns — a command path (read what the server just
// created, or the revision a write must match), a mount-time one-shot that
// seeds form state (convention 9 in docs/dev/tanstack-query.md), or the
// provider snapshot's owner. Shrink this list as sites move to useQuery; add a
// file only with an entry in the P8 appendix.
const componentQueryExemptions = [
  'src/components/song-builder/SongBuilder.tsx',
  // getCachedProviders reads the snapshot imperatively on purpose: it is the
  // cache entry's owner, and callers must agree on which list is current.
  'src/components/lyric-studio/write/providerSelectorModel.ts',
  'src/components/stem-studio/StemStudio.tsx',
  'src/components/training-studio/cards/aitk/useAitkJobs.ts',
  'src/components/training-studio/cards/aitk/useAitkPrepare.ts',
  'src/components/training-studio/cards/aitk/useAitkRun.ts',
  'src/components/training-studio/datasets/BatchImportWizard.tsx',
  'src/components/training-studio/panels/useRefinePipeline.ts',
  'src/components/training-studio/panels/Yue2OptimisePanel.tsx',
  'src/components/training-studio/runs/ReviewPanel.tsx',
  'src/components/training-studio/runs/Yue2LadderReview.tsx',
]
const noDirectInvalidate = {
  selector: "CallExpression[callee.property.name='invalidateQueries']",
  message: 'invalidateQueries has one owner — call a queryManager group in src/queries/invalidation.ts (docs/dev/tanstack-query.md).',
}

const noComponentQuery = {
  selector: "CallExpression[callee.property.name='query']",
  message: 'Imperative cache read in a component — observe the factory with useQuery, or keep the read in the owning service/store (docs/dev/tanstack-query.md#appendix-p8-reactive-read-migration).',
}

// 400-line budget. The allowlist only shrinks: delete an
// entry when its file drops under 400, never add one.
const oversizedFiles = [];

export default defineConfig([
  globalIgnores(['dist', 'scripts/skin-fixtures-shells/**']),
  // A suppression that no longer suppresses anything is dead weight: the site it
  // described was fixed or moved. Fail on it so it gets deleted.
  {
    linterOptions: { reportUnusedDisableDirectives: 'error' },
  },
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      js.configs.recommended,
      tseslint.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
    },
    rules: {
      'no-restricted-syntax': ['error', noFetchQuery, noDirectInvalidate],
      // `_`-prefixed names are the project's "deliberately unused" marker: the
      // omitted half of a destructure (`const { [id]: _, ...rest }`), a legacy
      // parameter kept for API compatibility, or an arg an interface demands.
      // Flagging those would push callers to delete signatures they must keep.
      // eslint-plugin-react-hooks 7 ships the compiler rule set as errors. The
      // 96 sites that arrived with the upgrade were each decided; the last four
      // (Cover Studio's score mirror and the auto-transcription trigger) went on
      // 2026-12-09, so this is back to an error and a new site fails `npm run lint`.
      'react-hooks/set-state-in-effect': 'error',
      '@typescript-eslint/no-unused-vars': ['error', {
        argsIgnorePattern: '^_',
        varsIgnorePattern: '^_',
        caughtErrorsIgnorePattern: '^_',
        destructuredArrayIgnorePattern: '^_',
        ignoreRestSiblings: true,
      }],
    },
  },
  // Browser-run fixture scripts (opened by scripts/check-pwa.mjs) are never part
  // of the Vite HMR graph, so fast refresh cannot apply to them.
  {
    files: ['scripts/**/*.{ts,tsx}'],
    rules: { 'react-refresh/only-export-components': 'off' },
  },
  // App code shares contracts only; tests may exercise server implementations.
  {
    files: ['**/*.{ts,tsx}'],
    ignores: ['**/*.test.{ts,tsx}'],
    rules: {
      'no-restricted-imports': ['error', {
        patterns: [{
          regex: '(^|/)server/src/(?!contracts/)',
          message: 'Import shared contracts from server/src/contracts/ instead of server implementation code.',
        }],
      }],
    },
  },
  // Shell skins (docs/dev/skins.md#shell-skins) import their own folder, skin-api, react,
  // lucide-react and the kit, and nothing else from src/. This block replaces the one above
  // for these files. It catches the common reaches;
  // scripts/check-skins.mjs resolves every import path exactly.
  {
    files: ['src/shells/**/*.{ts,tsx}'],
    ignores: ['**/*.test.{ts,tsx}'],
    rules: {
      'no-restricted-imports': ['error', {
        patterns: [
          {
            regex: '(^|/)server/src/',
            message: 'A shell may not import from server/src. Types it needs come through skin-api.',
          },
          {
            regex: '^(?![./])(?!react$)(?!react/jsx-runtime$)(?!react-dom$)(?!react-dom/client$)(?!zustand$)(?!i18next$)(?!react-i18next$)(?!lucide-react$)',
            message: 'A shell may import only approved packages, its own folder, skin-api and the kit.',
          },
          {
            regex: '(^|/)components/(?!shared/kit/)',
            message: 'A shell may import only components/shared/kit/. Classic components stay in classic.',
          },
        ],
      }],
    },
  },
  // Components read through an options factory. See P8.4 in the TanStack doc.
  {
    files: ['src/components/**/*.{ts,tsx}'],
    ignores: [...componentQueryExemptions, 'src/components/**/*.test.*'],
    rules: {
      'no-restricted-syntax': ['error', noFetchQuery, noComponentQuery, noDirectInvalidate],
    },
  },
  // The one invalidation owner may call the primitive by design; everything
  // else in it (the fetchQuery ban) stays. Later blocks win in flat config.
  {
    files: ['src/queries/invalidation.ts'],
    rules: { 'no-restricted-syntax': ['error', noFetchQuery] },
  },
  // Logging has one entry point: a
  // shipped file logs through utils/log.ts, so the level and the scope prefix
  // are filterable together. A bare console.* is a second sink with no level and
  // no scope. The sink itself and the tests are exempt.
  {
    files: ['src/**/*.{ts,tsx}'],
    ignores: ['src/utils/log.ts', 'src/**/*.test.{ts,tsx}'],
    rules: { 'no-console': 'error' },
  },
  // Tests may drive the cache and print to the console directly.
  {
    files: ['src/**/*.test.{ts,tsx}'],
    rules: { 'no-restricted-syntax': ['error', noFetchQuery] },
  },
  {
    files: ['src/**/*.{ts,tsx}'],
    ignores: ['src/services/**', 'src/queries/**', '**/*.test.{ts,tsx}', 'src/stores/audioQueue/fakes.ts'],
    rules: {
      'no-restricted-globals': ['error', { name: 'fetch', message: 'Use a service in src/services/ for HTTP transport.' }],
      'no-restricted-properties': ['error', ...['window', 'globalThis', 'self'].map(object => ({
        object, property: 'fetch', message: 'Use a service in src/services/ for HTTP transport.',
      }))],
    },
  },
  // Files above the 400-line budget are listed in oversizedFiles; new and
  // shrinking files are held to it.
  {
    files: ['src/**/*.{ts,tsx}'],
    ignores: ['**/*.test.{ts,tsx}', ...oversizedFiles],
    rules: {
      'max-lines': ['error', { max: 400, skipBlankLines: true, skipComments: true }],
    },
  },
])
