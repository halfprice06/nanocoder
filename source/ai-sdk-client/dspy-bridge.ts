import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import type {StreamCallbacks} from '@/types/index';
import {getLogger} from '@/utils/logging';
import type {DspyChatRequest, DspyChatResponse} from './dspy-types.js';

interface DSPyEvent {
	type: 'token' | 'final' | 'error';
	data?: unknown;
	error?: {
		message?: string;
		type?: string;
	};
}

function resolveDspyServicePath(): string {
	const override = process.env.NANOCODER_DSPY_PATH;
	if (override) {
		return override;
	}

	const __filename = fileURLToPath(import.meta.url);
	const __dirname = dirname(__filename);
	const candidate = resolve(
		__dirname,
		'..',
		'..',
		'dspy-runtime',
		'service.py',
	);

	if (!existsSync(candidate)) {
		throw new Error(
			'DSPy service not found. Expected at ' +
				candidate +
				'. Set NANOCODER_DSPY_PATH to override.',
		);
	}

	return candidate;
}

function getPythonCommand(): string {
	return (
		process.env.NANOCODER_PYTHON ||
		process.env.PYTHON ||
		(process.platform === 'win32' ? 'python' : 'python3')
	);
}

export async function runDspyChat(
	request: DspyChatRequest,
	callbacks: StreamCallbacks,
	signal?: AbortSignal,
): Promise<DspyChatResponse> {
	const logger = getLogger();
	const pythonCommand = getPythonCommand();
	const servicePath = resolveDspyServicePath();

	return await new Promise((resolvePromise, rejectPromise) => {
		const child = spawn(pythonCommand, [servicePath], {
			stdio: ['pipe', 'pipe', 'pipe'],
			env: {
				...process.env,
				PYTHONUNBUFFERED: '1',
			},
		});

		let settled = false;
		let stderrBuffer = '';

		const finalize = (err?: Error, result?: DspyChatResponse) => {
			if (settled) return;
			settled = true;

			if (signal) {
				signal.removeEventListener('abort', onAbort);
			}

			if (err) {
				rejectPromise(err);
				return;
			}

			if (result) {
				resolvePromise(result);
			}
		};

		const onAbort = () => {
			logger.debug('DSPy request aborted by user');
			child.kill('SIGTERM');
			finalize(new Error('Operation was cancelled'));
		};

		if (signal) {
			if (signal.aborted) {
				onAbort();
				return;
			}
			signal.addEventListener('abort', onAbort, {once: true});
		}

		child.stderr.on('data', chunk => {
			stderrBuffer += chunk.toString();
		});

		const lineReader = createInterface({input: child.stdout});
		lineReader.on('line', line => {
			const trimmed = line.trim();
			if (!trimmed) return;

			let event: DSPyEvent;
			try {
				event = JSON.parse(trimmed) as DSPyEvent;
			} catch (error) {
				logger.warn('Failed to parse DSPy output', {
					line: trimmed,
					error: error instanceof Error ? error.message : error,
				});
				return;
			}

			if (event.type === 'token') {
				const token = typeof event.data === 'string' ? event.data : '';
				if (token) {
					callbacks.onToken?.(token);
				}
				return;
			}

			if (event.type === 'error') {
				const message = event.error?.message || 'DSPy request failed.';
				const error = new Error(message);
				if (event.error?.type) {
					error.name = event.error.type;
				}
				finalize(error);
				child.kill('SIGTERM');
				return;
			}

			if (event.type === 'final') {
				const result = event.data as DspyChatResponse | undefined;
				if (!result) {
					finalize(new Error('DSPy response missing payload.'));
					return;
				}
				finalize(undefined, result);
			}
		});

		child.on('error', error => {
			finalize(
				error instanceof Error ? error : new Error('DSPy process error'),
			);
		});

		child.on('close', code => {
			if (settled) return;
			if (code && code !== 0) {
				const message =
					stderrBuffer.trim() || 'DSPy process exited with error.';
				finalize(new Error(message));
				return;
			}
			finalize(new Error('DSPy process closed without a response.'));
		});

		child.stdin.write(JSON.stringify(request));
		child.stdin.end();
	});
}
