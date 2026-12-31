<script lang="ts">
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import Icon from '#lib/components/Icon.svelte';
	let { children } = $props();
	const nav = [
		{ href: resolve('/(app)/analyse'), icon: 'analyse', name: 'Analyse' }, { href: resolve('/(app)/queue'), icon: 'queue', name: 'Queue' },
		{ href: resolve('/(app)/where-it-fails'), icon: 'fails', name: 'Where it fails' }, { href: resolve('/(app)/about'), icon: 'about', name: 'About the model', short: 'About' }
	] as const;
	const here = (h: string) => page.url.pathname.replace(/\/$/, '').endsWith(h.replace(/\/$/, '').replace(/^\.+/, ''));
</script>

<a class="skip" href="#main">Skip to content</a>
<div class="shell">
	<aside class="noprint">
		<a class="brand" href={resolve('/')}>Medimg</a>
		<nav aria-label="Main"><ul>{#each nav as n (n.name)}<li><a href={n.href} aria-current={here(n.href) ? 'page' : undefined}><Icon name={n.icon} /><span class={{ long: 'short' in n }}>{n.name}</span>{#if 'short' in n}<span class="brief">{n.short}</span>{/if}</a></li>{/each}</ul></nav>
		<div class="foot small"><p><strong>On-device. Nothing is uploaded.</strong></p><p class="muted">Research prototype. Not a medical device.</p></div>
	</aside>
	<main id="main">{@render children()}<p class="legal small muted">Research prototype. Not a medical device. Images stay on this device.</p></main>
</div>

<style>
	.skip { position: absolute; left: -999px; } .skip:focus { left: 8px; top: 8px; z-index: 9; padding: 8px 16px; background: #fff; }
	.shell { display: grid; grid-template-columns: 208px minmax(0, 1fr); min-height: 100vh; }
	aside { position: sticky; top: 0; display: flex; flex-direction: column; height: 100vh; background: var(--surface); border-right: 1px solid var(--line); }
	.brand { display: flex; align-items: center; height: 72px; padding: 0 16px; border-bottom: 1px solid var(--line); font-size: 20px; font-weight: 600; color: var(--ink); text-decoration: none; }
	nav { flex: 1; padding: 8px 0; }
	li a { display: flex; align-items: center; gap: 10px; min-height: 40px; padding: 0 16px 0 14px; border-left: 2px solid transparent; color: var(--ink-2); font-weight: 500; text-decoration: none; }
	li a:hover { background: var(--ground); color: var(--ink); } li a[aria-current] { background: var(--teal-tint); border-color: var(--teal); color: var(--ink); }
	.foot { display: grid; gap: 8px; padding: 16px; border-top: 1px solid var(--line); } strong { font-weight: 500; }
	main { display: flex; flex-direction: column; min-width: 0; background: var(--surface); } .legal, .brief { display: none; }
	@media (max-width: 899px) {
		.shell { display: block; } main { min-height: 100vh; padding-bottom: 64px; } .brand, .foot, .long { display: none; } .brief { display: inline; } .legal { display: block; padding: 16px; background: var(--ground); border-top: 1px solid var(--line); }
		aside { position: fixed; inset: auto 0 0; z-index: 5; height: 64px; border: 0; border-top: 1px solid var(--line); } nav { padding: 0; } ul { display: grid; grid-template-columns: repeat(4, 1fr); }
		li a { flex-direction: column; justify-content: center; gap: 4px; height: 63px; padding: 0 2px; border-left: 0; border-top: 2px solid transparent; font-size: 12px; line-height: 14px; text-align: center; }
	}
	@media print { .shell { display: block; min-height: 0; } main { padding: 0; } .legal { display: block; padding: 8px 16px; } }
</style>
