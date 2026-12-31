import type { Rate, Zone } from './types.ts';
export const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;
export const mb = (b: number) => (b / 1e6).toFixed(1);
export const range = (r: Rate) => (r.ci95 ? `${pct(r.ci95[0])}–${pct(r.ci95[1])}` : '–');
export const ZONE: Record<Zone, string> = { review: 'Review first', uncertain: 'Uncertain', clear: 'Not flagged', withheld: "Can't assess" };
export const ACCEPT = 'image/jpeg,image/png,image/webp';
export const REPO = 'https://github.com/ArnavGarg7/medimg';
export const SITE = 'https://medimg.duckdns.org';
