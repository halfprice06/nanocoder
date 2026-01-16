import type {LanguageModel} from 'ai';
import {TIMEOUT_SOCKET_DEFAULT_MS} from '@/constants';
import {getModelContextLimit} from '@/models/index.js';
import type {
	AIProviderConfig,
	AISDKCoreTool,
	LLMChatResponse,
	LLMClient,
	Message,
	StreamCallbacks,
} from '@/types/index';
import {getLogger} from '@/utils/logging';
import {handleChat} from './chat/chat-handler.js';

export class AISDKClient implements LLMClient {
	private currentModel: string;
	private availableModels: string[];
	private providerConfig: AIProviderConfig;
	private cachedContextSize: number;
	private maxRetries: number;

	constructor(providerConfig: AIProviderConfig) {
		const logger = getLogger();

		this.providerConfig = providerConfig;
		this.availableModels = providerConfig.models;
		this.currentModel = providerConfig.models[0] || '';
		this.cachedContextSize = 0;
		this.maxRetries = providerConfig.maxRetries ?? 2;

		logger.info('DSPy client initializing', {
			models: this.availableModels,
			defaultModel: this.currentModel,
			provider: providerConfig.name || 'unknown',
			baseUrl: providerConfig.config.baseURL ? '[REDACTED]' : undefined,
			maxRetries: this.maxRetries,
		});

		const {requestTimeout, socketTimeout} = this.providerConfig;
		const effectiveSocketTimeout = socketTimeout ?? requestTimeout;
		const resolvedSocketTimeout =
			effectiveSocketTimeout === -1
				? 0
				: (effectiveSocketTimeout ?? TIMEOUT_SOCKET_DEFAULT_MS);

		if (resolvedSocketTimeout === 0) {
			logger.debug('DSPy client configured with no socket timeout');
		}

		void this.updateContextSize();
	}

	private async updateContextSize(): Promise<void> {
		const logger = getLogger();
		try {
			const contextSize = await getModelContextLimit(this.currentModel);
			this.cachedContextSize = contextSize || 0;
		} catch (error) {
			logger.debug('Failed to get model context size', {
				model: this.currentModel,
				error,
			});
			this.cachedContextSize = 0;
		}
	}

	static create(providerConfig: AIProviderConfig): Promise<AISDKClient> {
		const client = new AISDKClient(providerConfig);
		return Promise.resolve(client);
	}

	setModel(model: string): void {
		const logger = getLogger();
		const previousModel = this.currentModel;

		this.currentModel = model;

		logger.info('Model changed', {
			previousModel,
			newModel: model,
			provider: this.providerConfig.name,
		});

		void this.updateContextSize();
	}

	getCurrentModel(): string {
		return this.currentModel;
	}

	getContextSize(): number {
		return this.cachedContextSize;
	}

	getMaxRetries(): number {
		return this.maxRetries;
	}

	getAvailableModels(): Promise<string[]> {
		return Promise.resolve(this.availableModels);
	}

	async chat(
		messages: Message[],
		tools: Record<string, AISDKCoreTool>,
		callbacks: StreamCallbacks,
		signal?: AbortSignal,
	): Promise<LLMChatResponse> {
		const model = {} as LanguageModel;

		return await handleChat({
			model,
			currentModel: this.currentModel,
			providerConfig: this.providerConfig,
			messages,
			tools,
			callbacks,
			signal,
			maxRetries: this.maxRetries,
		});
	}

	clearContext(): Promise<void> {
		const logger = getLogger();

		logger.debug('DSPy client context cleared', {
			model: this.currentModel,
			provider: this.providerConfig.name,
		});

		return Promise.resolve();
	}
}
