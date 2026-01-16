#!/usr/bin/env node
import {mkdtempSync, writeFileSync} from 'fs';
import {render} from 'ink';
import {createRequire} from 'module';
import {tmpdir} from 'os';
import {join} from 'path';
import App from '@/app';

const require = createRequire(import.meta.url);
const {version} = require('../package.json');

// Parse CLI arguments
const args = process.argv.slice(2);

function normalizeOpenAIModel(model: string): string {
	return model.includes('/') ? model : `openai/${model}`;
}

function configureDspyRuntime(modelOverride?: string): void {
	const apiKey = process.env.OPENAI_API_KEY;
	if (!apiKey) {
		console.error('OPENAI_API_KEY is required when using --dspy.');
		process.exit(1);
	}

	const model = normalizeOpenAIModel(modelOverride ?? 'gpt-5.2');
	const configDir = mkdtempSync(join(tmpdir(), 'nanocoder-dspy-'));
	process.env.NANOCODER_CONFIG_DIR = configDir;

	const config = {
		nanocoder: {
			providers: [
				{
					name: 'OpenAI',
					baseUrl: 'https://api.openai.com/v1',
					apiKey: '${OPENAI_API_KEY}',
					models: [model],
				},
			],
		},
	};

	writeFileSync(
		join(configDir, 'agents.config.json'),
		JSON.stringify(config, null, 2),
	);
}

// Handle --version/-v flag
if (args.includes('--version') || args.includes('-v')) {
	console.log(version);
	process.exit(0);
}

// Handle --help/-h flag
if (args.includes('--help') || args.includes('-h')) {
	console.log(`
Usage: nanocoder [options]

Options:
  -v, --version    Show version number
  -h, --help       Show help
  --dspy           Use ephemeral OpenAI config with GPT-5.2 (requires OPENAI_API_KEY)
  --dspy-model     Override DSPy OpenAI model (default: gpt-5.2)
  --vscode         Run in VS Code mode
  --vscode-port    Specify VS Code port
  run              Run in non-interactive mode
  `);
	process.exit(0);
}

const dspyModelIndex = args.findIndex(arg => arg === '--dspy-model');
if (dspyModelIndex !== -1) {
	const nextArg = args[dspyModelIndex + 1];
	if (!nextArg || nextArg.startsWith('--')) {
		console.error('Missing value for --dspy-model.');
		process.exit(1);
	}
}
const dspyModelArg =
	dspyModelIndex !== -1 ? args[dspyModelIndex + 1] : undefined;
const dspyMode = args.includes('--dspy') || dspyModelIndex !== -1;

if (dspyMode) {
	configureDspyRuntime(dspyModelArg);
}

const vscodeMode = args.includes('--vscode');

// Extract VS Code port if specified
let vscodePort: number | undefined;
const portArgIndex = args.findIndex(arg => arg === '--vscode-port');
if (portArgIndex !== -1 && args[portArgIndex + 1]) {
	const port = parseInt(args[portArgIndex + 1], 10);
	if (!isNaN(port) && port > 0 && port < 65536) {
		vscodePort = port;
	}
}

// Check for non-interactive mode (run command)
let nonInteractivePrompt: string | undefined;
const runCommandIndex = args.findIndex(arg => arg === 'run');
const afterRunArgs =
	runCommandIndex !== -1 ? args.slice(runCommandIndex + 1) : [];
if (runCommandIndex !== -1 && args[runCommandIndex + 1]) {
	// Filter out known flags after 'run' when constructing the prompt
	const promptArgs: string[] = [];
	for (let i = 0; i < afterRunArgs.length; i++) {
		const arg = afterRunArgs[i];
		if (arg === '--vscode') {
			continue; // skip this flag
		} else if (arg === '--vscode-port') {
			i++; // skip this flag and its value
			continue;
		} else if (arg === '--dspy') {
			continue;
		} else if (arg === '--dspy-model') {
			i++;
			continue;
		} else {
			promptArgs.push(arg);
		}
	}
	nonInteractivePrompt = promptArgs.join(' ');
}

const nonInteractiveMode = runCommandIndex !== -1;

render(
	<App
		vscodeMode={vscodeMode}
		vscodePort={vscodePort}
		nonInteractivePrompt={nonInteractivePrompt}
		nonInteractiveMode={nonInteractiveMode}
	/>,
);
