"""Offline judge double: a DeepEvalBaseLLM that never calls an API.

deepeval metrics build their default OpenAI judge eagerly when
``model=None``, so constructing any metric without an API key raises.
Passing this stub as ``model`` lets tests exercise metric construction
completely offline — this is "mocking at the boundary": we fake the LLM
(the external dependency), never the metric internals.
"""

from deepeval.models.base_model import DeepEvalBaseLLM


class StubJudge(DeepEvalBaseLLM):
    """Returns a fixed response for every prompt and records what it saw.

    Attributes:
        response: the canned string returned by every generate() call.
        prompts: every prompt the metric asked the "judge" about, in order.
    """

    def __init__(self, response: str = "{}"):
        self.response = response
        self.prompts = []
        # DeepEvalBaseLLM.__init__ calls self.load_model() to set self.model.
        super().__init__()

    def load_model(self):
        """Return self — there is no real model to load."""
        return self

    def generate(self, *args, **kwargs) -> str:
        """Return the canned response; record the prompt for assertions."""
        self.prompts.append(args[0] if args else kwargs.get("prompt", ""))
        return self.response

    async def a_generate(self, *args, **kwargs) -> str:
        """Async twin of generate() — deepeval may call either one."""
        return self.generate(*args, **kwargs)

    def get_model_name(self) -> str:
        """Name shown in deepeval logs/reports for this judge."""
        return "stub-judge"
