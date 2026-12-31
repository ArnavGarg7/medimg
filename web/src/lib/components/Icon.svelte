<script lang="ts">
	const D = {
		analyse: 'M3 3h14v14H3zM10 6.500a3.500 3.500 0 1 0 0 7 3.500 3.500 0 0 0 0-7zM10 3v3.500M10 13.500V17M3 10h3.500M13.500 10H17', queue: 'M3 5h14M3 10h10M3 15h6', fails: 'M10 3l7.500 13.500h-15zM10 8.500v3.500M10 14.200v.3', about: 'M10 2.500a7.500 7.500 0 1 0 0 15 7.500 7.500 0 0 0 0-15zM10 9v5M10 6v.3',
		in: 'M8.500 3a5.500 5.500 0 1 0 0 11 5.500 5.500 0 0 0 0-11zM12.500 12.500L17 17M8.500 6v5M6 8.500h5', out: 'M8.500 3a5.500 5.500 0 1 0 0 11 5.500 5.500 0 0 0 0-11zM12.500 12.500L17 17M6 8.500h5', reset: 'M4 4v4.500h4.500M4.300 8.300A6.500 6.500 0 1 1 3.500 11', compare: 'M3 4h14v12H3zM10 2v16', print: 'M10 3v9M6.500 8.500L10 12l3.500-3.500M4 16.500h12', add: 'M10 4v12M4 10h12'
	};
	let { name, size = 18 }: { name: keyof typeof D; size?: number } = $props();
</script>

<svg width={size} height={size} viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.500" aria-hidden="true"><path d={D[name]} /></svg>
