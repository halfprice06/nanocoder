import type {AISDKCoreTool} from '@/types/index';

export interface ToolInputSchema {
	type?: string;
	properties?: Record<string, unknown>;
	required?: string[];
}

export function extractToolDescription(
	tool: AISDKCoreTool,
): string | undefined {
	if ('description' in tool && typeof tool.description === 'string') {
		return tool.description;
	}
	return undefined;
}

export function extractToolInputSchema(
	tool: AISDKCoreTool,
): ToolInputSchema | undefined {
	if ('inputSchema' in tool && tool.inputSchema) {
		const schema = tool.inputSchema as {jsonSchema?: ToolInputSchema};
		if (schema.jsonSchema) {
			return schema.jsonSchema;
		}
		return schema as ToolInputSchema;
	}

	if ('parameters' in tool && tool.parameters) {
		const params = tool.parameters as {jsonSchema?: ToolInputSchema};
		if (params.jsonSchema) {
			return params.jsonSchema;
		}
		return params as ToolInputSchema;
	}

	return undefined;
}
