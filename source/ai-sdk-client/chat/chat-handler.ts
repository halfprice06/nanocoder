import type {LanguageModel} from 'ai';
import type {
	AIProviderConfig,
	AISDKCoreTool,
	LLMChatResponse,
	Message,
	StreamCallbacks,
	ToolCall,
} from '@/types/index';
import {
	endMetrics,
	formatMemoryUsage,
	generateCorrelationId,
	getCorrelationId,
	getLogger,
	startMetrics,
	withNewCorrelationContext,
} from '@/utils/logging';
import {generateToolCallId} from '../converters/tool-converter.js';
import {runDspyChat} from '../dspy-bridge.js';
import {parseAPIError} from '../error-handling/error-parser.js';
import {buildToolSpecs} from '../tool-specs.js';
import {formatToolsForPrompt} from '../tools/tool-prompt-formatter.js';

export interface ChatHandlerParams {
	model: LanguageModel;
	currentModel: string;
	providerConfig: AIProviderConfig;
	messages: Message[];
	tools: Record<string, AISDKCoreTool>;
	callbacks: StreamCallbacks;
	signal?: AbortSignal;
	maxRetries: number;
	skipTools?: boolean; // Track if we're retrying without tools
}

/**
 * Main chat handler - orchestrates the entire chat flow
 */
export async function handleChat(
	params: ChatHandlerParams,
): Promise<LLMChatResponse> {
	const {
		currentModel,
		providerConfig,
		messages,
		tools,
		callbacks,
		signal,
		maxRetries,
		skipTools = false,
	} = params;
	const logger = getLogger();

	if (signal?.aborted) {
		logger.debug('Chat request already aborted');
		throw new Error('Operation was cancelled');
	}

	const shouldDisableTools =
		skipTools ||
		providerConfig.disableTools ||
		(providerConfig.disableToolModels &&
			providerConfig.disableToolModels.includes(currentModel));

	const metrics = startMetrics();
	const correlationId = getCorrelationId() || generateCorrelationId();

	if (shouldDisableTools) {
		logger.info('Tools disabled for request', {
			model: currentModel,
			reason: skipTools
				? 'retry without tools'
				: providerConfig.disableTools
					? 'provider configuration'
					: 'model configuration',
			correlationId,
		});
	}

	logger.info('Chat request starting', {
		model: currentModel,
		messageCount: messages.length,
		toolCount: shouldDisableTools ? 0 : Object.keys(tools).length,
		correlationId,
		provider: providerConfig.name,
	});

	return await withNewCorrelationContext(async _context => {
		try {
			let messagesWithToolPrompt = messages;
			if (shouldDisableTools && Object.keys(tools).length > 0) {
				const toolPrompt = formatToolsForPrompt(tools);
				if (toolPrompt) {
					messagesWithToolPrompt = messages.map((msg, index) => {
						if (msg.role === 'system' && index === 0) {
							return {
								...msg,
								content: msg.content + toolPrompt,
							};
						}
						return msg;
					});
				}
			}

			const toolSpecs = shouldDisableTools ? [] : buildToolSpecs(tools);

			const result = await runDspyChat(
				{
					model: currentModel,
					apiKey: providerConfig.config.apiKey,
					apiBase: providerConfig.config.baseURL,
					messages: messagesWithToolPrompt,
					tools: toolSpecs,
					maxRetries,
					stream: Boolean(callbacks.onToken),
				},
				callbacks,
				signal,
			);

			const toolCalls: ToolCall[] = (result.tool_calls || []).map(toolCall => {
				const normalized: ToolCall = {
					id: toolCall.id || generateToolCallId(),
					function: {
						name: toolCall.name,
						arguments: toolCall.arguments || {},
					},
				};

				callbacks.onToolCall?.(normalized);
				return normalized;
			});

			const finalMetrics = endMetrics(metrics);

			logger.info('Chat request completed successfully', {
				model: currentModel,
				duration: `${finalMetrics.duration.toFixed(2)}ms`,
				responseLength: result.content?.length || 0,
				toolCallsFound: toolCalls.length,
				memoryDelta: formatMemoryUsage(
					finalMetrics.memoryUsage || process.memoryUsage(),
				),
				correlationId,
				provider: providerConfig.name,
			});

			callbacks.onFinish?.();

			return {
				choices: [
					{
						message: {
							role: 'assistant',
							content: result.content || '',
							tool_calls: toolCalls.length > 0 ? toolCalls : undefined,
						},
					},
				],
			};
		} catch (error) {
			const finalMetrics = endMetrics(metrics);

			if (
				error instanceof Error &&
				error.message === 'Operation was cancelled'
			) {
				logger.info('Chat request cancelled by user', {
					model: currentModel,
					duration: `${finalMetrics.duration.toFixed(2)}ms`,
					correlationId,
					provider: providerConfig.name,
				});
				throw error;
			}

			logger.error('Chat request failed', {
				model: currentModel,
				duration: `${finalMetrics.duration.toFixed(2)}ms`,
				error: error instanceof Error ? error.message : error,
				errorName: error instanceof Error ? error.name : 'Unknown',
				errorType: error?.constructor?.name || 'Unknown',
				correlationId,
				provider: providerConfig.name,
				memoryDelta: formatMemoryUsage(
					finalMetrics.memoryUsage || process.memoryUsage(),
				),
			});

			const userMessage = parseAPIError(error);
			throw new Error(userMessage);
		}
	}, correlationId);
}
