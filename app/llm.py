"""Model calls: Azure OpenAI first if it is set up, then Groq models as backup."""
import os
import time

AZURE = "azure/"
MAX_WAIT = 20  # seconds


class LLM:
    def __init__(self, client=None):
        self.azure = None if client else self._azure()
        self.client = client or self._groq(required=not self.azure)
        first = os.getenv("GROQ_AGENT_MODEL") or "openai/gpt-oss-120b"
        backup = os.getenv("GROQ_BACKUP_MODEL") or "qwen/qwen3.8-27b"
        last = os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b"
        # Each Groq model has its own free quota (100 requests a day), so move on when one runs out.
        self.resting = {}  # model -> time its daily quota frees up
        self.models = list(dict.fromkeys([first, backup, last])) if self.client else []
        if self.azure:
            self.models.insert(0, AZURE + os.environ["AZURE_OPENAI_DEPLOYMENT"])

    @staticmethod
    def _azure():
        if not all(os.getenv("AZURE_OPENAI_" + k) for k in ("ENDPOINT", "API_KEY", "DEPLOYMENT")):
            return None
        from openai import AzureOpenAI
        return AzureOpenAI(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"], api_key=os.environ["AZURE_OPENAI_API_KEY"],
                           api_version=os.getenv("AZURE_OPENAI_API_VERSION") or "2024-10-21", timeout=20, max_retries=0)

    @staticmethod
    def _groq(required=True):
        key = os.getenv("GROQ_API_KEY")
        if not key:
            if required:
                raise SystemExit("Missing GROQ_API_KEY. Copy .env.example to .env and add your key.")
            return None
        from groq import Groq
        return Groq(api_key=key, timeout=float(os.getenv("GROQ_REQUEST_TIMEOUT") or 30), max_retries=0)

    @property
    def name(self):
        if self.azure:
            return (os.getenv("AZURE_OPENAI_MODEL_NAME") or os.environ["AZURE_OPENAI_DEPLOYMENT"]) + " on Azure"
        return self.models[0] + " on Groq"

    def complete(self, messages, tools=None, as_json=False):
        """Return one model message, trying each model in turn."""
        extra = {"tools": tools, "tool_choice": "auto"} if tools else {}
        if as_json:
            extra["response_format"] = {"type": "json_object"}
        error = None
        for last_round in (False, False, True):
            waits = []
            for model in self.models:
                if self.resting.get(model, 0) > time.time():  # daily quota used up, don't ask again yet
                    continue
                for _ in range(2):  # a malformed tool call is worth one retry
                    try:
                        client = self.azure if model.startswith(AZURE) else self.client
                        return client.chat.completions.create(
                            model=model.removeprefix(AZURE), messages=messages, temperature=0, max_completion_tokens=900,
                            **extra, **({"reasoning_effort": "low"} if "gpt-oss" in model else {})).choices[0].message
                    except Exception as e:
                        error = e
                        status = getattr(e, "status_code", None)
                        if status == 429:
                            wait = float(e.response.headers.get("retry-after") or 5)
                            if wait > MAX_WAIT:
                                self.resting[model] = time.time() + wait
                            else:
                                waits.append(wait)
                        if status != 400:
                            break
            if last_round or not waits:
                break
            time.sleep(min(waits) + 0.5)  # per-minute limit: wait for whichever model is free first
        raise error or RuntimeError("All models have used their daily quota")

    def embed(self, texts):
        """Turn texts into vectors, or None if no embedding model is set up."""
        model = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        if not (self.azure and model):
            return None
        return [d.embedding for d in self.azure.embeddings.create(model=model, input=texts).data]
