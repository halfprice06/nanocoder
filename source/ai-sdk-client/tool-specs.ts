import type {AISDKCoreTool} from '@/types/index';
import {
	extractToolDescription,
	extractToolInputSchema,
} from '@/utils/tool-schema';
import type {DspyToolSpec} from './dspy-types.js';

export function buildToolSpecs(
	tools: Record<string, AISDKCoreTool>,
): DspyToolSpec[] {
	return Object.entries(tools).map(([name, tool]) => {
		const schema = extractToolInputSchema(tool);
		return {
			name,
			description: extractToolDescription(tool),
			parameters: schema ? {type: 'object', ...schema} : undefined,
		};
	});
}
