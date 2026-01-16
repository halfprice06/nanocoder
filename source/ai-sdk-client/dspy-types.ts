import type {Message} from '@/types/index';

export interface DspyToolSpec {
	name: string;
	description?: string;
	parameters?: Record<string, unknown>;
}

export interface DspyToolCall {
	id?: string;
	name: string;
	arguments: Record<string, unknown>;
}

export interface DspyChatRequest {
	model: string;
	apiKey?: string;
	apiBase?: string;
	messages: Message[];
	tools: DspyToolSpec[];
	maxRetries: number;
	stream: boolean;
}

export interface DspyChatResponse {
	content: string;
	tool_calls?: DspyToolCall[];
}
