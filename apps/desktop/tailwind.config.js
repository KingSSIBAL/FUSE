const c = (v) => `rgb(var(--${v}) / <alpha-value>)`;
const pair = (v) => ({ DEFAULT: c(v), foreground: c(`${v}-foreground`) });
const status = (v) => ({ DEFAULT: c(v), tint: c(`${v}-tint`) });

/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        background: c('background'),
        foreground: c('foreground'),
        card: pair('card'),
        popover: pair('popover'),
        primary: { ...pair('primary'), hover: c('primary-hover'), tint: c('accent-tint') },
        secondary: pair('secondary'),
        muted: pair('muted'),
        subtle: c('subtle-foreground'),
        accent: { DEFAULT: c('accent-tint'), foreground: c('accent-foreground') },
        destructive: { ...pair('destructive'), tint: c('destructive-tint') },
        border: c('border'),
        input: c('input'),
        ring: c('ring'),
        match: status('match'),
        nonmatch: status('non-match'),
        unsure: status('unsure'),
        done: status('done'),
        stale: status('stale'),
        benchmark: status('benchmark'),
      },
    },
  },
  plugins: [],
};
