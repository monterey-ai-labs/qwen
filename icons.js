// Icons from Lucide (lucide.dev), ISC licence.
import { h } from 'preact'

const icon =
  (paths) =>
  ({ size = 24 }) =>
    h(
      'svg',
      {
        width: size,
        height: size,
        viewBox: '0 0 24 24',
        fill: 'none',
        stroke: 'currentColor',
        'stroke-width': 2,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
        'aria-hidden': 'true',
      },
      paths.map((d) => h('path', { d })),
    )

export const ArrowUpRight = icon(['M7 7h10v10', 'M7 17 17 7'])
