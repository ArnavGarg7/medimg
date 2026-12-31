import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { defaultClientConditions } from 'vite';
import { defineConfig } from 'vitest/config';

// These two headers let the model use several processor cores. The production server must send them too.
const headers = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

export default defineConfig({
	plugins: [
		sveltekit({
			adapter: adapter({ precompress: true }),
			// The browser itself blocks any request to another site, so an image cannot be sent anywhere.
			csp: {
				mode: 'hash',
				directives: {
					'default-src': ['self'], 'script-src': ['self', 'wasm-unsafe-eval'], 'worker-src': ['self', 'blob:'], 'connect-src': ['self'],
					'img-src': ['self', 'blob:', 'data:'], 'style-src': ['self', 'unsafe-inline'], 'font-src': ['self'], 'object-src': ['none'], 'base-uri': ['self'], 'form-action': ['none']
				}
			}
		})
	],
	// Keep the model runtime in its own file. Bundled into our worker, it would restart that worker for every extra core and hang.
	resolve: { conditions: [...defaultClientConditions, 'onnxruntime-web-use-extern-wasm'] },
	worker: { format: 'es' },
	optimizeDeps: { exclude: ['onnxruntime-web'] },
	build: { assetsInlineLimit: 0 },
	server: { headers },
	preview: { headers },
	test: { include: ['tests/**/*.test.ts'] }
});
