// timings.json has every timed run. h() makes an element: h(tag, attributes, ...children).
import { Fragment, h, render } from 'preact'
import { useState } from 'preact/hooks'
const { presets, ...report } = await fetch('./timings.json').then((r) => r.json())
const samples = {
  ...Object.fromEntries(presets.rows.map((r) => [r.pixels, './' + r.mode + '.png'])),
  ...Object.fromEntries(report.results.map((r) => [r.pixels, './' + r.mode + '.png'])),
}

function qwenComparison(q) {
  const baseline = q.results.find((r) => /^baseline$/i.test(r.mode || r.name))
  const optimized = q.results.find((r) => /^optimized$/i.test(r.mode || r.name))
  const paired = !!(
    baseline &&
    optimized &&
    ['width', 'height', 'steps', 'seed'].every((k) => baseline[k] != null && baseline[k] === optimized[k])
  )
  const verified = presets.exact
  const exact =
    matchesQwenRun(baseline, presets) &&
    baseline.seconds === (baseline.warm1 + baseline.warm2) / 2 &&
    verified?.steps === baseline.steps &&
    verified.pixels === baseline.pixels
      ? { ...verified, seed: baseline.seed, width: baseline.width, height: baseline.height }
      : null
  return { baseline, optimized: paired ? optimized : null, exact, paired: paired || !!exact }
}

function matchesQwenRun(baseline, pinned) {
  return (
    baseline?.steps === 8 &&
    baseline.seed === 42 &&
    baseline.width === 1024 &&
    baseline.height === 1024 &&
    baseline.pixels === pinned.baselinePixels &&
    baseline.warm1 === pinned.baselineWarm1 &&
    baseline.warm2 === pinned.baselineWarm2
  )
}

function qwenPresets(baseline, pinned) {
  if (!matchesQwenRun(baseline, pinned)) return []
  return pinned.rows.map((r) => ({
    ...r,
    seed: baseline.seed,
    width: baseline.width,
    height: baseline.height,
  }))
}

const decimals = (n) =>
  n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: n < 1 ? 4 : 2 })

const elapsed = (n, unit) =>
  unit === 's' ? decimals(n) : (n * 1000).toLocaleString('en-US', { maximumFractionDigits: 2 })

const size = (r) => (r.width && r.height ? r.width + ' × ' + r.height : '')

const settings = (r) =>
  [size(r), r.steps && r.steps + ' steps', r.seed != null && 'Seed ' + r.seed].filter(Boolean).join(' · ')
const subjects = {
  'still-life': 'Still life',
  bird: 'Kingfisher',
  poster: 'Alps poster',
  rain: 'Rainy street',
  studio: 'Glass prisms',
  landscape: 'Rice fields',
}
const time = new Intl.DateTimeFormat('en-US', {
  month: 'short',
  day: 'numeric',
  hour: 'numeric',
  minute: '2-digit',
})

function Pairs({ pairs, mode, name, unit, note }) {
  const mean = (mode) => pairs.reduce((sum, pair) => sum + pair[mode], 0) / pairs.length
  return h(
    'details',
    { class: 'qwenNotes' },
    h(
      'summary',
      null,
      'Check across ',
      pairs.length,
      ' prompts · ',
      decimals(mean('baseline') / mean(mode)),
      '×',
    ),
    h(
      'p',
      null,
      'We ran each prompt once per version, alternating which went first. ' + note,
    ),
    h(
      'table',
      { class: 'qwenPairs' },
      h(
        'thead',
        null,
        h(
          'tr',
          null,
          h('th', null, 'Subject'),
          h('th', null, 'Original (', unit, ')'),
          h('th', null, name, ' (', unit, ')'),
        ),
      ),
      h(
        'tbody',
        null,
        pairs.map((pair) =>
          h(
            'tr',
            { key: pair.label },
            h('th', { scope: 'row' }, subjects[pair.label]),
            h('td', null, elapsed(pair.baseline, unit)),
            h('td', null, elapsed(pair[mode], unit)),
          ),
        ),
      ),
      h(
        'tfoot',
        null,
        h(
          'tr',
          null,
          h('th', { scope: 'row' }, 'Mean'),
          h('td', null, elapsed(mean('baseline'), unit)),
          h('td', null, elapsed(mean(mode), unit)),
        ),
      ),
    ),
  )
}

function Timings({ q, compact }) {
  const [unit, set] = useState('s')
  const [selected, choose] = useState(null)
  const { baseline, optimized, exact, paired } = qwenComparison(q)
  const short = paired ? qwenPresets(baseline, presets) : []
  const fast = short.find((r) => r.mode === 'fast')
  const rows = paired
    ? compact
      ? [baseline, exact || optimized, fast].filter(Boolean)
      : [baseline, exact, optimized, ...short].filter(Boolean)
    : q.results
  const row = rows.find((r) => r.name === selected) || fast || exact || (paired && optimized) || rows.at(-1)
  const shortened = paired && row.steps !== baseline.steps
  const improved = paired && row.seconds < baseline.seconds
  // A shorter schedule changes the picture, so always show it beside the original.
  const images = shortened || (!compact && paired && row !== baseline && row !== exact) ? [baseline, row] : [row]
  const max = Math.max(...rows.map((r) => r.seconds))
  const change = paired ? 100 * Math.abs(1 - row.seconds / baseline.seconds) : 0
  const difference =
    change.toLocaleString('en-US', { maximumFractionDigits: 1 }) +
    '% ' +
    (improved ? 'less time' : 'more time')
  const label = paired ? row.name + ' · per image' : 'Time per image'
  return h(
    Fragment,
    null,
    Object.hasOwn(samples, row.pixels) &&
      h(
        'div',
        { class: 'qwenSamples' },
        images
          .filter((r) => Object.hasOwn(samples, r.pixels))
          .map((r) =>
            h(
              'a',
              {
                class: 'qwenSample',
                key: r.name,
                href: samples[r.pixels],
                target: '_blank',
                rel: 'noreferrer',
                title: 'Open full-size output',
              },
              h('img', {
                loading: 'lazy',
                alt: r.name + ' benchmark image of a red mug and lemon in sunlight',
                src: samples[r.pixels],
              }),
              h(
                'span',
                null,
                r === exact ? 'Exact · Identical pixels' : r.name + ' · ' + r.steps + ' steps',
              ),
            ),
          ),
      ),
    h(
      'div',
      { class: 'qwenHeadline', 'data-unit': unit },
      h(
        'div',
        null,
        h('span', null, label),
        h('strong', null, elapsed(row.seconds, unit), ' ', h('small', null, unit)),
      ),
      paired &&
        row !== baseline &&
        h(
          'div',
          { class: 'qwenChange' + (change > 0 && !improved ? ' slower' : '') },
          h('b', null, decimals(baseline.seconds / row.seconds), '×'),
          h(
            'span',
            null,
            shortened
              ? row.steps + ' vs 8 steps'
              : change === 0
                ? 'Same time'
                : change < 0.05
                  ? 'Within 0.05%'
                  : difference,
          ),
        ),
      h(
        'div',
        { class: 'qwenUnits', role: 'group', 'aria-label': 'Time unit' },
        ['s', 'ms'].map((u) =>
          h(
            'button',
            {
              key: u,
              title: u === 's' ? 'Seconds' : 'Milliseconds',
              'aria-pressed': unit === u,
              onClick: () => set(u),
            },
            u,
          ),
        ),
      ),
    ),
    h(
      'div',
      { class: 'qwenBars' },
      rows.map((r, k) =>
        h(
          'button',
          {
            key: r.name + '-' + k,
            class: r === row ? 'turbo' : '',
            'aria-pressed': r === row,
            onClick: () => choose(r.name),
            title: settings(r),
          },
          h('span', null, r.name, !compact && short.length > 0 ? ' · ' + r.steps + ' steps' : ''),
          h('b', null, elapsed(r.seconds, unit), ' ', unit),
          h('div', null, h('i', { style: { width: (100 * r.seconds) / max + '%' } })),
        ),
      ),
    ),
    h(
      'div',
      { class: 'qwenSetting' },
      settings(row),
      row.at ? ' · ' + time.format(row.at) : '',
      shortened && h('div', null, 'Fewer steps change the image and can lose detail.'),
      row === exact && h('div', null, 'Every pixel matched the original in all three runs.'),
    ),
    !compact &&
      h(
        'div',
        { class: 'qwenReview' },
        h('b', null, row.name),
        h(
          'dl',
          null,
          [
            ['First image', row.cold],
            ['Warm run 1', row.warm1],
            ['Warm run 2', row.warm2],
            ['Time per image', row.seconds],
            ['Image decoding in run 1', row.decode],
          ]
            .filter(([, n]) => Number.isFinite(n))
            .map(([key, n]) =>
              h('div', { key }, h('dt', null, key), h('dd', null, elapsed(n, unit), ' ', unit)),
            ),
          row.peakMemoryBytes > 0 &&
            h(
              'div',
              null,
              h('dt', null, 'Peak memory'),
              h('dd', null, decimals(row.peakMemoryBytes / 2 ** 30), ' GiB'),
            ),
        ),
        paired &&
          h(
            'p',
            null,
            'Each time averages two runs after warm-up with the same prompt, seed and image size.',
            ' ',
            row === exact
              ? 'Exact keeps all eight steps and full decoder precision.'
              : shortened
                ? row.mode === 'stock4'
                  ? 'Standard uses the built-in four-step schedule.'
                  : 'This mode keeps the final detail pass from the eight-step schedule. The speedup includes the steps saved.'
                : row === optimized
                  ? 'The optimized decoder uses lower precision and keeps all eight steps.'
                  : 'The baseline uses the original eight-step settings.',
          ),
        row === exact &&
          exact?.pairs?.length > 0 &&
          h(Pairs, {
            pairs: exact.pairs,
            mode: 'exact',
            name: 'Exact',
            unit,
            note: 'The results matched at every step and in every saved pixel.',
          }),
        row === fast &&
          fast?.pairs?.length > 0 &&
          h(Pairs, {
            pairs: fast.pairs,
            mode: 'fast',
            name: 'Fast',
            unit,
            note: 'Retested ' + time.format(fast.pairsAt) + ' on a warm Mac, so both took longer than the runs above.',
          }),
        !shortened &&
          row === optimized &&
          typeof optimized?.pixelMatch === 'boolean' &&
          h(
            'p',
            null,
            optimized.pixelMatch
              ? 'Pixels in the first warm run match the baseline.'
              : 'Pixels in the first warm run differ from the baseline.',
          ),
      ),
  )
}

function Qwen() {
  return h(
    'section',
    { class: 'auditBox qwenBox', 'aria-label': 'Qwen image benchmark' },
    h(Timings, { q: report }),
    h(
      'div',
      { class: 'qwenReview' },
      h('b', null, 'Run settings'),
      h(
        'dl',
        null,
        [
          ['Model', report.model],
          ['Hardware', report.hardware],
          ['Format', report.format],
        ].map(([label, v]) => h('div', { key: label }, h('dt', null, label), h('dd', null, v))),
      ),
      h('p', null, h('b', null, 'Prompt'), ' ', report.prompt),
    ),
  )
}
render(h(Qwen, null), document.querySelector('main'))
