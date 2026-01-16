from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Dict, List, Optional, Literal

import dspy
from pydantic import BaseModel, Field
from dspy.streaming import StreamListener, StreamResponse


class ToolCall(BaseModel):
    id: Optional[str] = None
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class Message(BaseModel):
    role: Literal['user', 'assistant', 'system', 'tool']
    content: str = ''
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatRequest(BaseModel):
    model: str
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    messages: List[Message]
    tools: List[ToolSpec] = Field(default_factory=list)
    max_retries: int = 2
    stream: bool = False


class ChatResponse(BaseModel):
    content: str
    tool_calls: List[ToolCall] = Field(default_factory=list)


class ChatSignature(dspy.Signature):
    """You are Nanocoder. Use tools when they are necessary and safe.

    Return tool calls only in the structured tool_calls field. Do not include
    tool call JSON in the response text. If no tool is needed, return an empty
    list for tool_calls.
    """

    system_prompt: str = dspy.InputField(desc='System instructions for the assistant.')
    conversation: str = dspy.InputField(desc='Conversation transcript with roles.')
    tools: List[ToolSpec] = dspy.InputField(desc='Available tools and schemas.')
    response: str = dspy.OutputField(desc='Assistant response to the user.')
    tool_calls: List[ToolCall] = dspy.OutputField(desc='Tool calls to execute.')


class ChatModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.Predict(ChatSignature)

    def forward(
        self,
        system_prompt: str,
        conversation: str,
        tools: List[ToolSpec],
    ) -> dspy.Prediction:
        return self.predict(
            system_prompt=system_prompt,
            conversation=conversation,
            tools=tools,
        )


def format_conversation(messages: List[Message]) -> tuple[str, str]:
    system_prompt = ''
    lines: List[str] = []

    for msg in messages:
        if msg.role == 'system':
            if not system_prompt:
                system_prompt = msg.content
            else:
                lines.append(f"[SYSTEM] {msg.content}")
            continue

        if msg.role == 'user':
            lines.append(f"[USER] {msg.content}")
            continue

        if msg.role == 'assistant':
            lines.append(f"[ASSISTANT] {msg.content}")
            if msg.tool_calls:
                tool_calls_payload = [
                    {'name': tc.name, 'arguments': tc.arguments}
                    for tc in msg.tool_calls
                ]
                lines.append(
                    '[ASSISTANT_TOOL_CALLS] '
                    + json.dumps(tool_calls_payload, ensure_ascii=True)
                )
            continue

        if msg.role == 'tool':
            label = msg.name or msg.tool_call_id or 'tool'
            lines.append(f"[TOOL:{label}] {msg.content}")

    conversation = '\n'.join(line for line in lines if line.strip())
    return system_prompt, conversation


def configure_dspy(request: ChatRequest) -> None:
    model = request.model
    model_id = model if '/' in model else f"openai/{model}"

    lm_kwargs: Dict[str, Any] = {
        'num_retries': request.max_retries,
        'cache': False,
    }
    if request.api_key:
        lm_kwargs['api_key'] = request.api_key
    if request.api_base:
        lm_kwargs['api_base'] = request.api_base

    lm = dspy.LM(model_id, **lm_kwargs)
    adapter = dspy.JSONAdapter()
    dspy.settings.configure(lm=lm, adapter=adapter)


def emit(event: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=True) + '\n')
    sys.stdout.flush()


def normalize_tool_calls(raw_tool_calls: Any) -> List[ToolCall]:
    if not raw_tool_calls:
        return []
    if isinstance(raw_tool_calls, list):
        normalized: List[ToolCall] = []
        for item in raw_tool_calls:
            if isinstance(item, ToolCall):
                normalized.append(item)
            elif isinstance(item, dict):
                normalized.append(ToolCall(**item))
        return normalized
    if isinstance(raw_tool_calls, dict):
        return [ToolCall(**raw_tool_calls)]
    return []


def prediction_to_response(prediction: dspy.Prediction) -> ChatResponse:
    response_text = getattr(prediction, 'response', '')
    tool_calls = getattr(prediction, 'tool_calls', [])
    normalized = normalize_tool_calls(tool_calls)
    return ChatResponse(content=response_text or '', tool_calls=normalized)


async def run_streaming(module: ChatModule, inputs: Dict[str, Any]) -> ChatResponse:
    stream_listener = StreamListener(signature_field_name='response')
    stream_program = dspy.streamify(
        module,
        stream_listeners=[stream_listener],
    )

    final_prediction: Optional[dspy.Prediction] = None

    async for chunk in stream_program(**inputs):
        if isinstance(chunk, StreamResponse):
            text = getattr(chunk, 'chunk', None)
            if text:
                emit({'type': 'token', 'data': text})
            continue

        if isinstance(chunk, dspy.Prediction):
            final_prediction = chunk

    if final_prediction is None:
        raise RuntimeError('Streaming finished without a final prediction.')

    return prediction_to_response(final_prediction)


def run_once(request: ChatRequest) -> ChatResponse:
    configure_dspy(request)

    system_prompt, conversation = format_conversation(request.messages)
    module = ChatModule()
    inputs = {
        'system_prompt': system_prompt,
        'conversation': conversation,
        'tools': request.tools,
    }

    if request.stream:
        return asyncio.run(run_streaming(module, inputs))

    prediction = module(**inputs)
    return prediction_to_response(prediction)


def main() -> None:
    try:
        payload = sys.stdin.read()
        if not payload.strip():
            raise ValueError('No request payload provided to DSPy service.')

        request = ChatRequest.model_validate_json(payload)
        response = run_once(request)
        emit({'type': 'final', 'data': response.model_dump()})
    except Exception as exc:  # pragma: no cover - keep errors user-friendly
        emit(
            {
                'type': 'error',
                'error': {
                    'message': str(exc),
                    'type': exc.__class__.__name__,
                },
            }
        )
        sys.exit(1)


if __name__ == '__main__':
    main()
