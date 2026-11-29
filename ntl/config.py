"""Labels, environment detection and artifact paths."""
import os
import sys
from pathlib import Path

LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
# Sibling clusters where most errors live (measured confusions, project doc curve_source_confusions).
CLUSTERS = {
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt_5.6": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "glm_fable": ["glm-5.3", "glm-5.3-flash", "claude-fable-5"],
    "claude": ["claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
}
COMP = "name-that-llm"
# Kaggle dataset slugs: VERIFY on first download (the notebook prints the result).
POOL_SLUG = "crtproduction/name-that-llm-open-pool"


def env() -> str:
    if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    if Path("/kaggle/input").exists():
        return "kaggle"
    return "local"


def root() -> Path:
    """Artifact root (data, splits, runs). On Colab this must live on Drive to survive disconnects."""
    if os.environ.get("NTL_ROOT"):
        return Path(os.environ["NTL_ROOT"])
    return {"colab": Path("/content/drive/MyDrive/Name that LLM"),
            "kaggle": Path("/kaggle/working/ntl"),
            "local": Path("artifacts")}[env()]


def path(*parts: str, make: bool = True) -> Path:
    p = root().joinpath(*parts)
    if make:
        (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
    return p
