# Models

Call a model to generate a reply or make a structured decision. For tool execution or conversation history, see [Agents](./agent.md).

## Chat Models {#chat-models}

### Getting the Chat Model ID for the Current Session

```py
umo = event.unified_msg_origin
provider_id = await self.context.get_current_chat_provider_id(umo=umo)
```

### Generate a reply

```py
llm_resp = await self.context.llm_generate(
    chat_provider_id=provider_id,  # Chat model ID
    prompt="Hello, world!",
)
# print(llm_resp.completion_text) # Get the returned text
```

## Decision Models {#decision-models}

Use a decision provider to decide whether to reply or which action to take. Configure one under **Providers → Decision** in the WebUI, then call `self.context.decision`.

```py
should_reply = await self.context.decision.yes_no(
    question="Should the assistant reply to this message?",
    state="I cannot log in; every request returns 500.",
    threshold=0.7,
)

strategy = await self.context.decision.choose(
    question="Which reply strategy should be used?",
    criteria={"short": "A brief reply", "detailed": "A detailed reply"},
    state="The user asks for step-by-step troubleshooting.",
)
print(strategy.choice)
```

`yes_no()` returns a `bool`: `True` when the affirmative probability meets `threshold`. `choose()` returns a `DecisionChoiceAnswer`; read `.choice` for the selected value.

`state` supplies context as text, a list, or a dict. Calls use the current decision provider unless you pass `provider_id`.

To answer multiple questions in one request, call `ask({name: question}, state=...)`. Answers use the same keys. Import these types from `astrbot.api.provider`:

| Question type | Configuration | Answer type and main field |
| --- | --- | --- |
| `DecisionBooleanQuestion` | `instructions`: a statement to evaluate. | `DecisionBooleanAnswer.probability`: probability that the statement is true. |
| `DecisionChoiceQuestion` | `instructions` and `criteria`: option IDs mapped to descriptions. | `DecisionChoiceAnswer.choice`: the selected option ID. |
| `DecisionScoreQuestion` | `instructions` and `criteria`: 2–10 level descriptions, lowest to highest. | `DecisionScoreAnswer.score`: a possibly fractional rating from 0 to the number of levels minus 1. |

An unavailable provider, failed request, or invalid response raises `DecisionError`. Pass `default=False` to `yes_no()` to return a fallback value for these errors.


## Local multimodal services (local-multimodal-infra) {#local-infra}

The local multimodal service is a first-class AstrBot service provider. Its address, token and the model used by each service are configured in the WebUI under **Providers → Local multimodal services**. Plugins no longer keep their own address and token; get the client and call it:

```py
infra = self.context.get_local_infra()  # or: from astrbot.api.local_infra import get_local_infra
if infra is None:
    return  # not enabled

wav_path = await infra.synthesize("Hello", reference_audio="ref.wav", reference_text="Transcript of the reference audio")
result = await infra.transcribe("voice.mp3", params={"timestamps": True})  # result["text"], result["segments"]
vectors = await infra.embed(["text A", "text B"], input_type="passage")
ranked = await infra.rerank("question", ["doc 1", "doc 2"], top_n=1)
verdict = await infra.moderate("some text")
lines = await infra.ocr_lines("page.png")

# Any task kind listed by the server's list_models; files are uploaded by role, produced files are saved with download
output = await infra.run_task("object.detect", model="yolo11n.onnx", files={"image": "photo.jpg"})
```

- Without `model`, the model selected (or auto-selected) for that service in the WebUI is used; `astrbot.api.local_infra.service_model("tts")` returns the model a service currently resolves to and whether it is available.
- Speech-to-text, text-to-speech, embedding and rerank also appear as the providers `local_infra/stt`, `local_infra/tts`, `local_infra/embedding` and `local_infra/rerank`, and can be fetched with `get_provider_by_id` like any other provider.
- Failed requests raise `LocalInfraError`.
