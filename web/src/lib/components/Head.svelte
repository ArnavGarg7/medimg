<script lang="ts">
	import { page } from '$app/state';
	import { SITE } from '#lib/format.ts';
	// The title, and what LinkedIn, WhatsApp and search engines show for a link to this page.
	let { title, text }: { title: string; text: string } = $props();
	const url = $derived(SITE + page.url.pathname);
</script>

<svelte:head>
	<title>{title}</title>
	<meta name="description" content={text} />
	<link rel="canonical" href={url} />
	<meta property="og:type" content="website" />
	<meta property="og:site_name" content="Medimg" />
	<meta property="og:title" content={title} />
	<meta property="og:description" content={text} />
	<meta property="og:url" content={url} />
	<meta property="og:image" content="{SITE}/preview.jpg" />
	<meta property="og:image:width" content="1200" />
	<meta property="og:image:height" content="630" />
	<meta property="og:image:alt" content="Medimg: a lesion model that knows when not to trust itself" />
	<meta name="twitter:card" content="summary_large_image" />
</svelte:head>
