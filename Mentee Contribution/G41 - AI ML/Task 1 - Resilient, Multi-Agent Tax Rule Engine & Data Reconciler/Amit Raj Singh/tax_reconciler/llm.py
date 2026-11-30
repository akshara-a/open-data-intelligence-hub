import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class LLMReply:
    text: Optional[str]
    path: str
    failures: Tuple[str, ...] = ()


class LLMRouter:
    """Optional cloud-to-Ollama text generation with a dependency-free fallback."""

    def __init__(
        self,
        cloud_endpoint: Optional[str] = None,
        cloud_model: str = "gpt-4o-mini",
        cloud_api_key: Optional[str] = None,
        ollama_endpoint: str = "http://localhost:11434",
        ollama_model: Optional[str] = None,
        timeout: float = 10.0,
    ) -> None:
        self.cloud_endpoint = cloud_endpoint
        self.cloud_model = cloud_model
        self.cloud_api_key = cloud_api_key
        self.ollama_endpoint = ollama_endpoint
        self.ollama_model = ollama_model
        self.timeout = timeout

    @classmethod
    def from_environment(cls, timeout: float = 10.0) -> "LLMRouter":
        return cls(
            cloud_endpoint=os.environ.get("TAX_CLOUD_BASE_URL"),
            cloud_model=os.environ.get("TAX_CLOUD_MODEL", "gpt-4o-mini"),
            cloud_api_key=os.environ.get("TAX_CLOUD_API_KEY"),
            ollama_endpoint=os.environ.get("TAX_OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.environ.get("TAX_OLLAMA_MODEL"),
            timeout=timeout,
        )

    def fingerprint(self) -> str:
        return json.dumps(
            {
                "cloud_endpoint": self.cloud_endpoint,
                "cloud_model": self.cloud_model,
                "ollama_endpoint": self.ollama_endpoint,
                "ollama_model": self.ollama_model,
            },
            sort_keys=True,
        )

    @staticmethod
    def _read_json(request: Request, timeout: float) -> dict:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("LLM endpoint returned a non-object JSON response")
        return payload

    def _cloud_generate(self, prompt: str, system_prompt: str) -> str:
        if not self.cloud_endpoint:
            raise ValueError("cloud endpoint is not configured")
        body = {
            "model": self.cloud_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.cloud_api_key:
            headers["Authorization"] = "Bearer " + self.cloud_api_key
        request = Request(
            self.cloud_endpoint.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        content = self._read_json(request, self.timeout)["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("cloud endpoint returned empty content")
        return content.strip()

    def _ollama_generate(self, prompt: str, system_prompt: str) -> str:
        if not self.ollama_model:
            raise ValueError("Ollama model is not configured")
        body = {
            "model": self.ollama_model,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
        }
        request = Request(
            self.ollama_endpoint.rstrip("/") + "/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        content = self._read_json(request, self.timeout)["response"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama endpoint returned empty content")
        return content.strip()

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        chaos: bool = False,
        cloud_only: bool = False,
        local_only: bool = False,
    ) -> LLMReply:
        failures = []
        if self.cloud_endpoint and not local_only:
            if chaos:
                failures.append("cloud request intentionally skipped by chaos mode")
            else:
                try:
                    return LLMReply(self._cloud_generate(prompt, system_prompt), "Cloud LLM")
                except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, IndexError) as error:
                    failures.append("cloud unavailable: {}".format(error))
        if not cloud_only and self.ollama_model:
            try:
                return LLMReply(self._ollama_generate(prompt, system_prompt), "Ollama", tuple(failures))
            except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, IndexError) as error:
                failures.append("Ollama unavailable: {}".format(error))
        return LLMReply(None, "Deterministic regex", tuple(failures))
